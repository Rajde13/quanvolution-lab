"""The five front-ends compared in every experiment.

All of them read non-overlapping 2x2 patches (stride 2) and produce ``[N, 4F, 14, 14]`` for a 28x28 image, so the
only thing that differs is what happens to each patch:

=============  =========  =====================================================================================
name           trained?   per patch
=============  =========  =====================================================================================
``raw``        no         the 4 pixels themselves (space-to-depth): no transformation at all
``c_random``   no         ``cos(W x + b)`` with random W, b: random nonlinear features, the key fair control
``c_learned``  yes        ``ReLU(W x + b)``: a learned 2x2 stride-2 convolution
``q_random``   no         a random 4-qubit circuit, read out as <Z_w> (the original quanvolution)
``q_trainable``yes        the same circuits with their angles learned end to end
=============  =========  =====================================================================================

``F`` (``n_filters``) circuits or filter banks are stacked; ``raw`` always has 4 channels. Random parts are drawn
from the run seed, so different seeds also mean different random circuits and filters.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from . import sim_torch as st
from .circuits import N_QUBITS, CircuitSpec, Entangler, random_spec
from .quanv import Quanvolution, patchify

FRONTENDS = ("raw", "c_random", "c_learned", "q_random", "q_trainable")
FIXED = frozenset({"raw", "c_random", "q_random"})
QUANTUM = frozenset({"q_random", "q_trainable"})


def circuit_specs(seed: int, n_filters: int, depth: int, entangler: Entangler) -> list[CircuitSpec]:
    """The circuits used by a run: one per filter, seeds derived from the run seed."""
    return [random_spec(seed * 1000 + f, depth, entangler) for f in range(n_filters)]


class Raw(nn.Module):
    out_channels = 4

    def forward(self, images: Tensor) -> Tensor:
        return patchify(images).permute(0, 3, 1, 2).contiguous()


class CRandom(nn.Module):
    """Fixed random features ``cos(W x + b)`` per patch, W ~ U(-pi, pi), b ~ U(0, 2 pi).

    Quantum <Z> features of RY-encoded pixels are trigonometric polynomials of ``pi x``; random cosines are the
    closest classical counterpart, so this control asks whether a quantum gain is just random nonlinearity.
    """

    def __init__(self, n_filters: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        c = N_QUBITS * n_filters
        self.register_buffer("w", (torch.rand(c, 4, generator=g) * 2 - 1) * math.pi)
        self.register_buffer("b", torch.rand(c, generator=g) * 2 * math.pi)
        self.out_channels = c

    def forward(self, images: Tensor) -> Tensor:
        p = patchify(images)  # [N, 14, 14, 4]
        return torch.cos(p @ self.w.T + self.b).permute(0, 3, 1, 2).contiguous()


class CLearned(nn.Module):
    def __init__(self, n_filters: int, seed: int):
        super().__init__()
        with torch.random.fork_rng():  # seeded init without touching the global RNG
            torch.manual_seed(seed)
            self.conv = nn.Conv2d(1, N_QUBITS * n_filters, kernel_size=2, stride=2)
        self.out_channels = N_QUBITS * n_filters

    def forward(self, images: Tensor) -> Tensor:
        if images.dim() == 3:
            images = images[:, None]
        return torch.relu(self.conv(images))


class NoisyQuanvolution(nn.Module):
    """Fixed circuits evaluated with depolarizing/readout noise and/or finite shots (experiment E4).

    Noise-free and infinite shots reduce exactly to :class:`~quanvlab.quanv.Quanvolution`. Shot noise is drawn
    from ``generator``, so a run is reproducible.
    """

    def __init__(
        self,
        specs: list[CircuitSpec],
        depolarizing: float = 0.0,
        readout: float = 0.0,
        shots: int | None = None,
        seed: int = 0,
        chunk: int = 65_536,
    ):
        super().__init__()
        self.specs = list(specs)
        self.depolarizing, self.readout, self.shots = depolarizing, readout, shots
        self.seed, self.chunk = seed, chunk
        self.out_channels = N_QUBITS * len(self.specs)

    @torch.no_grad()
    def forward(self, images: Tensor) -> Tensor:
        patches = patchify(images)
        n, gh, gw, _ = patches.shape
        flat = patches.reshape(-1, N_QUBITS).to(torch.float32)
        g = torch.Generator(device=flat.device).manual_seed(self.seed)
        outs = []
        for spec in self.specs:
            vals = []
            for i in range(0, flat.shape[0], self.chunk):
                x = flat[i : i + self.chunk]
                if self.depolarizing > 0 or self.readout > 0:
                    p = st.noisy_probs(
                        spec, x, self.depolarizing, self.readout, dtype=torch.complex64
                    )
                else:
                    p = st.probs(spec, x, dtype=torch.complex64)
                if self.shots:
                    vals.append(st.sample_expvals(p, self.shots, g).to(torch.float32))
                else:
                    vals.append(st.expvals_from_probs(p).to(torch.float32))
            outs.append(torch.cat(vals))
        feats = torch.cat(outs, dim=1)
        return feats.reshape(n, gh, gw, -1).permute(0, 3, 1, 2).contiguous()


def build_frontend(
    name: str, seed: int, n_filters: int = 1, depth: int = 1, entangler: Entangler = "ring"
) -> nn.Module:
    if name == "raw":
        return Raw()
    if name == "c_random":
        return CRandom(n_filters, seed)
    if name == "c_learned":
        return CLearned(n_filters, seed)
    if name in QUANTUM:
        return Quanvolution(
            circuit_specs(seed, n_filters, depth, entangler), trainable=name == "q_trainable"
        )
    raise ValueError(f"unknown front-end {name!r}; choose from {FRONTENDS}")
