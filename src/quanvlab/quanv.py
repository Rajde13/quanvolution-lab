"""The quanvolution layer: 2x2 patches with stride 2 -> 4-qubit circuits -> <Z> feature maps."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from . import sim_torch as st
from .circuits import N_QUBITS, CircuitSpec


def patchify(images: Tensor) -> Tensor:
    """``[N, H, W]`` (or ``[N, 1, H, W]``) -> ``[N, H/2, W/2, 4]`` non-overlapping 2x2 patches.

    Pixel order within a patch is top-left, top-right, bottom-left, bottom-right (wires 0..3).
    """
    if images.dim() == 4:
        images = images[:, 0]
    n, h, w = images.shape
    if h % 2 or w % 2:
        raise ValueError("image height and width must be even")
    x = images.reshape(n, h // 2, 2, w // 2, 2)
    return x.permute(0, 1, 3, 2, 4).reshape(n, h // 2, w // 2, 4)


class Quanvolution(nn.Module):
    """One or more 4-qubit circuits applied to every 2x2 patch.

    Output: ``[N, 4 * len(specs), H/2, W/2]``, channel ``4 * f + w`` holding <Z_w> of circuit ``f``.
    With ``trainable=True`` the rotation angles are learned by backpropagation through the simulator.
    """

    def __init__(
        self,
        specs: list[CircuitSpec],
        trainable: bool = False,
        dtype: torch.dtype = torch.complex64,
    ):
        super().__init__()
        if not specs:
            raise ValueError("need at least one circuit")
        self.specs = list(specs)
        self.trainable = trainable
        self.dtype = dtype
        real = torch.float64 if dtype == torch.complex128 else torch.float32
        init = [torch.tensor(s.params(), dtype=real) for s in self.specs]
        if trainable:
            self.params = nn.ParameterList([nn.Parameter(p) for p in init])
        else:
            for i, p in enumerate(init):
                self.register_buffer(f"params_{i}", p)

    @property
    def out_channels(self) -> int:
        return N_QUBITS * len(self.specs)

    def _params(self, i: int) -> Tensor:
        return self.params[i] if self.trainable else getattr(self, f"params_{i}")

    def forward(self, images: Tensor) -> Tensor:
        patches = patchify(images)
        n, gh, gw, _ = patches.shape
        flat = patches.reshape(-1, N_QUBITS)
        outs = []
        for i, spec in enumerate(self.specs):
            u = st.circuit_unitary(spec, self._params(i), self.dtype, flat.device)
            outs.append(st.expvals(spec, flat, unitary=u))
        feats = torch.cat(outs, dim=1).to(images.dtype)
        return feats.reshape(n, gh, gw, -1).permute(0, 3, 1, 2).contiguous()

    def current_specs(self) -> list[CircuitSpec]:
        """The circuits with their current (possibly trained) angles, ready to export to the site."""
        return [
            s.with_params(self._params(i).detach().cpu().tolist()) for i, s in enumerate(self.specs)
        ]


@torch.no_grad()
def extract_features(
    images: Tensor,
    specs: list[CircuitSpec],
    batch_size: int = 2048,
    device: str = "cpu",
) -> Tensor:
    """Fixed-circuit features for a whole dataset, in batches: ``[N, 28, 28]`` -> ``[N, 4F, 14, 14]``.

    CPU by default. A GPU is used only when asked for explicitly (``device="cuda"``), which only the
    Colab notebook does; the local machine's GPU is never selected automatically.
    """
    dev = torch.device(device)
    layer = Quanvolution(specs).to(dev)
    out = []
    for i in range(0, images.shape[0], batch_size):
        out.append(layer(images[i : i + batch_size].to(dev, torch.float32)).cpu())
    return torch.cat(out)
