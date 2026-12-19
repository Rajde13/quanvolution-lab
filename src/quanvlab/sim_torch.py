"""Batched 4-qubit simulator in PyTorch: the workhorse for feature extraction and training.

Three paths, all built from a :class:`~quanvlab.circuits.CircuitSpec`:

* **Pure, fast** (:func:`expvals`): after the RY encoding the circuit is fixed, so it is multiplied into a
  single 16x16 unitary once and applied to every patch with one batched matmul. Differentiable with respect
  to the circuit's rotation angles, which is how the trainable quantum filter learns.
* **Gate by gate** (:func:`run_steps`): the state after the encoding and after every op, used for golden test
  vectors and for the step-by-step view on the site.
* **Noisy** (:func:`noisy_probs`): a density matrix with single-qubit depolarizing noise after every gate (on
  each wire the gate touches, encoding gates included) and a classical bit-flip readout error.

Finite-shot estimates are drawn from the exact probabilities by :func:`sample_expvals`.
Wire 0 is the most significant bit of a basis-state index, matching PennyLane.
"""

from __future__ import annotations

import math
from functools import cache

import torch
from torch import Tensor

from .circuits import N_QUBITS, CircuitSpec

DIM = 2**N_QUBITS


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.complex128 else torch.float32


# ---------------------------------------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------------------------------------


def rotation(gate: str, theta: Tensor) -> Tensor:
    """2x2 rotation matrix ``exp(-i theta P / 2)`` for P in {X, Y, Z}; ``theta`` is a 0-d tensor."""
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    zero = torch.zeros_like(c)
    if gate == "RX":
        re = torch.stack([torch.stack([c, zero]), torch.stack([zero, c])])
        im = torch.stack([torch.stack([zero, -s]), torch.stack([-s, zero])])
    elif gate == "RY":
        re = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
        im = torch.zeros_like(re)
    elif gate == "RZ":
        re = torch.stack([torch.stack([c, zero]), torch.stack([zero, c])])
        im = torch.stack([torch.stack([-s, zero]), torch.stack([zero, s])])
    else:
        raise ValueError(f"not a rotation: {gate}")
    return torch.complex(re, im)


def embed_1q(mat: Tensor, wire: int) -> Tensor:
    """Lift a 2x2 matrix acting on ``wire`` to the full 16x16 space."""
    eye_l = torch.eye(2**wire, dtype=mat.dtype, device=mat.device)
    eye_r = torch.eye(2 ** (N_QUBITS - 1 - wire), dtype=mat.dtype, device=mat.device)
    return torch.kron(torch.kron(eye_l, mat), eye_r)


@cache
def _cnot_perm(control: int, target: int) -> tuple[int, ...]:
    perm = []
    for idx in range(DIM):
        if (idx >> (N_QUBITS - 1 - control)) & 1:
            idx ^= 1 << (N_QUBITS - 1 - target)
        perm.append(idx)
    return tuple(perm)


def cnot_matrix(control: int, target: int, dtype=torch.complex128, device=None) -> Tensor:
    perm = _cnot_perm(control, target)
    m = torch.zeros(DIM, DIM, dtype=dtype, device=device)
    m[list(perm), list(range(DIM))] = 1
    return m


def op_matrices(
    spec: CircuitSpec, params: Tensor | None = None, dtype=torch.complex128, device=None
) -> list[Tensor]:
    """16x16 matrix of every op, in order. ``params`` (one per rotation, in op order) overrides the spec."""
    if params is None:
        params = torch.tensor(spec.params(), dtype=_real_dtype(dtype), device=device)
    mats: list[Tensor] = []
    k = 0
    for op in spec.ops:
        if op.gate == "CNOT":
            mats.append(cnot_matrix(op.wires[0], op.wires[1], dtype, device))
        else:
            mats.append(embed_1q(rotation(op.gate, params[k]).to(dtype), op.wires[0]))
            k += 1
    return mats


def circuit_unitary(
    spec: CircuitSpec, params: Tensor | None = None, dtype=torch.complex128, device=None
) -> Tensor:
    """The 16x16 unitary of the post-encoding circuit (differentiable in ``params``)."""
    u = torch.eye(DIM, dtype=dtype, device=device)
    for m in op_matrices(spec, params, dtype, device):
        u = m @ u
    return u


# ---------------------------------------------------------------------------------------------------------
# Encoding and readout
# ---------------------------------------------------------------------------------------------------------


def encode(patches: Tensor, dtype=torch.complex128) -> Tensor:
    """``[B, 4]`` pixels in [0, 1] -> ``[B, 16]`` product state of ``RY(pi x_w)|0>`` on each wire."""
    rd = _real_dtype(dtype)
    half = patches.to(rd) * (math.pi / 2)
    q = torch.stack([torch.cos(half), torch.sin(half)], dim=-1)  # [B, 4, 2]
    psi = torch.einsum("bi,bj,bk,bl->bijkl", q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    return psi.reshape(-1, DIM).to(dtype)


@cache
def _z_signs_cpu() -> Tensor:
    idx = torch.arange(DIM)
    bits = torch.stack([(idx >> (N_QUBITS - 1 - w)) & 1 for w in range(N_QUBITS)], dim=1)
    return (1 - 2 * bits).to(torch.float64)  # [16, 4]


def z_signs(dtype=torch.float64, device=None) -> Tensor:
    return _z_signs_cpu().to(dtype=dtype, device=device)


def expvals_from_probs(probs: Tensor) -> Tensor:
    """``[B, 16]`` probabilities -> ``[B, 4]`` values of <Z_w>."""
    return probs @ z_signs(probs.dtype, probs.device)


# ---------------------------------------------------------------------------------------------------------
# Pure simulation
# ---------------------------------------------------------------------------------------------------------


def probs(
    spec: CircuitSpec,
    patches: Tensor,
    params: Tensor | None = None,
    dtype=torch.complex128,
    unitary: Tensor | None = None,
) -> Tensor:
    """Exact basis-state probabilities ``[B, 16]`` after the circuit."""
    u = unitary if unitary is not None else circuit_unitary(spec, params, dtype, patches.device)
    psi = encode(patches, u.dtype) @ u.transpose(0, 1)  # row vectors: (U psi)^T = psi^T U^T
    return psi.real**2 + psi.imag**2


def expvals(
    spec: CircuitSpec,
    patches: Tensor,
    params: Tensor | None = None,
    dtype=torch.complex128,
    unitary: Tensor | None = None,
) -> Tensor:
    """Exact <Z_w> for every patch: ``[B, 4]`` -> ``[B, 4]``."""
    return expvals_from_probs(probs(spec, patches, params, dtype, unitary))


def run_steps(spec: CircuitSpec, patch: Tensor, dtype=torch.complex128) -> list[Tensor]:
    """Statevectors ``[16]`` after the encoding and after each op, applied one gate at a time."""
    state = encode(patch.reshape(1, N_QUBITS), dtype)[0]
    states = [state]
    for m in op_matrices(spec, dtype=dtype, device=patch.device):
        state = m @ state
        states.append(state)
    return states


# ---------------------------------------------------------------------------------------------------------
# Noisy simulation (density matrices)
# ---------------------------------------------------------------------------------------------------------


def _depolarize(rho: Tensor, wire: int, p: float) -> Tensor:
    """Single-qubit depolarizing channel ``(1-p) rho + p/3 (X rho X + Y rho Y + Z rho Z)`` on ``wire``.

    Uses the identity ``sum_{P in X,Y,Z} P rho P = 2 I (x) Tr_w(rho) - rho``.
    """
    b = rho.shape[0]
    t = rho.reshape(b, *([2] * (2 * N_QUBITS)))
    t = torch.movedim(t, (1 + wire, 1 + N_QUBITS + wire), (-2, -1))
    tr = t[..., 0, 0] + t[..., 1, 1]
    eye = torch.eye(2, dtype=rho.dtype, device=rho.device)
    t = (1 - 4 * p / 3) * t + (2 * p / 3) * tr[..., None, None] * eye
    t = torch.movedim(t, (-2, -1), (1 + wire, 1 + N_QUBITS + wire))
    return t.reshape(b, DIM, DIM)


def _readout_flip(p: Tensor, r: float) -> Tensor:
    """Independent bit-flip with probability ``r`` on each measured wire: ``[B, 16]`` -> ``[B, 16]``."""
    b = p.shape[0]
    t = p.reshape(b, *([2] * N_QUBITS))
    for w in range(N_QUBITS):
        t = (1 - r) * t + r * torch.flip(t, dims=(1 + w,))
    return t.reshape(b, DIM)


def noisy_probs(
    spec: CircuitSpec,
    patches: Tensor,
    depolarizing: float = 0.0,
    readout: float = 0.0,
    dtype=torch.complex128,
) -> Tensor:
    """Basis-state probabilities under depolarizing noise after every gate and readout bit-flips."""
    if not (0 <= depolarizing <= 0.75 and 0 <= readout <= 0.5):
        raise ValueError("need 0 <= depolarizing <= 0.75 and 0 <= readout <= 0.5")
    psi = encode(patches, dtype)
    rho = psi[:, :, None] * psi.conj()[:, None, :]
    if depolarizing > 0:
        for w in range(N_QUBITS):  # after each encoding RY
            rho = _depolarize(rho, w, depolarizing)
    for op, m in zip(spec.ops, op_matrices(spec, dtype=dtype, device=patches.device), strict=True):
        rho = m @ rho @ m.conj().transpose(0, 1)
        if depolarizing > 0:
            for w in op.wires:
                rho = _depolarize(rho, w, depolarizing)
    p = torch.diagonal(rho, dim1=1, dim2=2).real.clamp_min(0)
    if readout > 0:
        p = _readout_flip(p, readout)
    return p


# ---------------------------------------------------------------------------------------------------------
# Shots
# ---------------------------------------------------------------------------------------------------------


def sample_counts(p: Tensor, shots: int, generator: torch.Generator | None = None) -> Tensor:
    """Multinomial counts ``[B, 16]`` for ``shots`` measurements of each row of ``p``.

    Drawn as a chain of conditional binomials, which needs O(B * 16) memory instead of O(B * shots).
    """
    p = p.to(torch.float64)
    p = p / p.sum(dim=1, keepdim=True)
    remaining = torch.full((p.shape[0],), float(shots), dtype=torch.float64, device=p.device)
    mass = torch.ones(p.shape[0], dtype=torch.float64, device=p.device)
    counts = torch.zeros_like(p)
    for k in range(DIM - 1):
        q = (p[:, k] / mass.clamp_min(1e-300)).clamp(0, 1)
        c = torch.binomial(remaining, q, generator=generator)
        counts[:, k] = c
        remaining = remaining - c
        mass = mass - p[:, k]
    counts[:, DIM - 1] = remaining
    return counts


def sample_expvals(p: Tensor, shots: int, generator: torch.Generator | None = None) -> Tensor:
    """Finite-shot estimate of <Z_w> from exact probabilities ``[B, 16]``."""
    counts = sample_counts(p, shots, generator)
    return expvals_from_probs(counts / shots).to(p.dtype)


# ---------------------------------------------------------------------------------------------------------
# Entanglement
# ---------------------------------------------------------------------------------------------------------


def meyer_wallach(states: Tensor) -> Tensor:
    """Meyer-Wallach entanglement Q of pure states ``[B, 16]``: 0 for product states, up to 1."""
    b = states.shape[0]
    t = states.reshape(b, *([2] * N_QUBITS))
    purity = torch.zeros(b, dtype=_real_dtype(states.dtype), device=states.device)
    for k in range(N_QUBITS):
        m = torch.movedim(t, 1 + k, 1).reshape(b, 2, DIM // 2)
        rho_k = m @ m.conj().transpose(1, 2)
        purity = purity + (rho_k.abs() ** 2).sum(dim=(1, 2))
    return 2 * (1 - purity / N_QUBITS)


def entangling_capability(spec: CircuitSpec, n_samples: int = 2048, seed: int = 0) -> float:
    """Mean Meyer-Wallach Q of the circuit's outputs over patches drawn uniformly from [0, 1]^4."""
    g = torch.Generator().manual_seed(seed)
    patches = torch.rand(n_samples, N_QUBITS, generator=g, dtype=torch.float64)
    u = circuit_unitary(spec)
    psi = encode(patches) @ u.transpose(0, 1)
    return float(meyer_wallach(psi).mean())
