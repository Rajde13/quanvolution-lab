"""Circuit specifications shared by every simulator in the project.

A :class:`CircuitSpec` is plain data that round-trips through JSON. The PyTorch simulator, the PennyLane
reference, the API and the browser simulator (``web/src/quantum/sim.ts``) all build the same circuit from it,
which is what lets the tests prove that the browser computes exactly what the models were trained on.

Conventions (identical in every simulator):

* 4 qubits; wire 0 is the most significant bit of a basis-state index (PennyLane's convention).
* Encoding: pixel ``x_w`` in [0, 1] is loaded as ``RY(pi * x_w)`` on wire ``w``, starting from ``|0000>``.
  Patch pixels map to wires as ``[top-left, top-right, bottom-left, bottom-right] -> [0, 1, 2, 3]``.
* After the encoding, ``ops`` are applied in order; the readout is ``<Z_w>`` for every wire.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal

import numpy as np

N_QUBITS = 4
SPEC_VERSION = 1

GateName = Literal["RX", "RY", "RZ", "CNOT"]
Entangler = Literal["none", "ring", "all"]

ROTATIONS: tuple[str, ...] = ("RX", "RY", "RZ")
ENTANGLERS: tuple[str, ...] = ("none", "ring", "all")


@dataclass(frozen=True)
class Op:
    gate: GateName
    wires: tuple[int, ...]
    param: float | None = None

    def to_dict(self) -> dict:
        d: dict = {"gate": self.gate, "wires": list(self.wires)}
        if self.param is not None:
            d["param"] = self.param
        return d

    @staticmethod
    def from_dict(d: dict) -> Op:
        return Op(gate=d["gate"], wires=tuple(d["wires"]), param=d.get("param"))


@dataclass(frozen=True)
class CircuitSpec:
    ops: tuple[Op, ...]
    depth: int
    entangler: Entangler
    seed: int | None = None
    n_qubits: int = N_QUBITS
    encoding: str = "ry_pi"
    version: int = SPEC_VERSION
    name: str = field(default="")

    def __post_init__(self) -> None:
        validate(self)

    @property
    def n_params(self) -> int:
        return sum(1 for op in self.ops if op.param is not None)

    def params(self) -> list[float]:
        return [op.param for op in self.ops if op.param is not None]

    def with_params(self, values: list[float] | np.ndarray) -> CircuitSpec:
        """Return a copy whose rotation angles are replaced, in order (used to export trained filters)."""
        values = [float(v) for v in values]
        if len(values) != self.n_params:
            raise ValueError(f"expected {self.n_params} params, got {len(values)}")
        it = iter(values)
        ops = tuple(
            Op(op.gate, op.wires, next(it)) if op.param is not None else op for op in self.ops
        )
        return CircuitSpec(
            ops,
            self.depth,
            self.entangler,
            self.seed,
            self.n_qubits,
            self.encoding,
            self.version,
            self.name,
        )

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "name": self.name,
            "n_qubits": self.n_qubits,
            "encoding": self.encoding,
            "depth": self.depth,
            "entangler": self.entangler,
            "seed": self.seed,
            "ops": [op.to_dict() for op in self.ops],
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @staticmethod
    def from_dict(d: dict) -> CircuitSpec:
        return CircuitSpec(
            ops=tuple(Op.from_dict(o) for o in d["ops"]),
            depth=int(d["depth"]),
            entangler=d["entangler"],
            seed=d.get("seed"),
            n_qubits=int(d.get("n_qubits", N_QUBITS)),
            encoding=d.get("encoding", "ry_pi"),
            version=int(d.get("version", SPEC_VERSION)),
            name=d.get("name", ""),
        )

    @staticmethod
    def from_json(s: str) -> CircuitSpec:
        return CircuitSpec.from_dict(json.loads(s))

    def content_hash(self) -> str:
        """Short hash of what the circuit computes (ops and conventions; not its name or seed)."""
        d = self.to_dict()
        for k in ("name", "seed"):
            d.pop(k)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def validate(spec: CircuitSpec) -> None:
    if spec.version != SPEC_VERSION:
        raise ValueError(f"unsupported spec version {spec.version}")
    if spec.n_qubits != N_QUBITS:
        raise ValueError(f"only {N_QUBITS}-qubit circuits are supported")
    if spec.encoding != "ry_pi":
        raise ValueError(f"unsupported encoding {spec.encoding!r}")
    if spec.entangler not in ENTANGLERS:
        raise ValueError(f"unknown entangler {spec.entangler!r}")
    for op in spec.ops:
        if any(not 0 <= w < spec.n_qubits for w in op.wires):
            raise ValueError(f"wire out of range in {op}")
        if op.gate in ROTATIONS:
            if len(op.wires) != 1 or op.param is None or not math.isfinite(op.param):
                raise ValueError(f"rotation needs one wire and a finite param: {op}")
        elif op.gate == "CNOT":
            if len(op.wires) != 2 or op.wires[0] == op.wires[1] or op.param is not None:
                raise ValueError(f"CNOT needs two distinct wires and no param: {op}")
        else:
            raise ValueError(f"unknown gate {op.gate!r}")


def entangling_pairs(entangler: Entangler, n: int = N_QUBITS) -> list[tuple[int, int]]:
    if entangler == "none":
        return []
    if entangler == "ring":
        return [(i, (i + 1) % n) for i in range(n)]
    if entangler == "all":
        return list(combinations(range(n), 2))
    raise ValueError(f"unknown entangler {entangler!r}")


_U32 = 0xFFFFFFFF


def mulberry32(seed: int) -> Iterator[float]:
    """Portable 32-bit PRNG yielding floats in [0, 1).

    Bit-identical to the JavaScript version in ``web/src/quantum/rng.ts``, so the browser can generate the
    same random circuit as Python for any seed.
    """
    a = seed & _U32
    while True:
        a = (a + 0x6D2B79F5) & _U32
        t = ((a ^ (a >> 15)) * (a | 1)) & _U32
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & _U32)) & _U32) ^ t
        yield ((t ^ (t >> 14)) & _U32) / 4294967296


def random_spec(
    seed: int, depth: int = 1, entangler: Entangler = "ring", name: str = ""
) -> CircuitSpec:
    """A random quanvolution circuit: each layer is a random rotation on every wire, then the entangler.

    For each rotation, one draw picks the gate (RX/RY/RZ) and the next gives the angle in [0, 2pi). The
    draws come from :func:`mulberry32`, so the same seed gives the same circuit in Python and the browser.
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if not 0 <= seed <= _U32:
        raise ValueError("seed must fit in 32 bits")
    rng = mulberry32(seed)
    ops: list[Op] = []
    for _ in range(depth):
        for w in range(N_QUBITS):
            gate = ROTATIONS[int(next(rng) * len(ROTATIONS))]
            ops.append(Op(gate, (w,), next(rng) * 2.0 * math.pi))
        for a, b in entangling_pairs(entangler):
            ops.append(Op("CNOT", (a, b)))
    return CircuitSpec(
        tuple(ops),
        depth=depth,
        entangler=entangler,
        seed=seed,
        name=name or f"random-s{seed}-d{depth}-{entangler}",
    )
