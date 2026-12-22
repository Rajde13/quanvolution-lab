"""PennyLane reference: the same circuits, built by an independent, widely used library.

Used as ground truth in the tests (our PyTorch simulator must agree to 1e-6) and by the API's
"Check with PennyLane" endpoint. One patch at a time; not meant to be fast.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .circuits import N_QUBITS, CircuitSpec

WIRES = list(range(N_QUBITS))


def _apply(spec: CircuitSpec, patch, depolarizing: float = 0.0, readout: float = 0.0) -> None:
    for w in WIRES:
        qml.RY(np.pi * patch[w], wires=w)
        if depolarizing > 0:
            qml.DepolarizingChannel(depolarizing, wires=w)
    for op in spec.ops:
        if op.gate == "CNOT":
            qml.CNOT(wires=list(op.wires))
        else:
            getattr(qml, op.gate)(op.param, wires=op.wires[0])
        if depolarizing > 0:
            for w in op.wires:
                qml.DepolarizingChannel(depolarizing, wires=w)
    if readout > 0:
        for w in WIRES:
            qml.BitFlip(readout, wires=w)


def expvals(spec: CircuitSpec, patch) -> np.ndarray:
    """Exact <Z_w> for one patch of 4 pixels in [0, 1]."""
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def circuit():
        _apply(spec, patch)
        return [qml.expval(qml.PauliZ(w)) for w in WIRES]

    return np.asarray(circuit(), dtype=np.float64)


def probs(spec: CircuitSpec, patch) -> np.ndarray:
    """Exact basis-state probabilities (wire 0 = most significant bit) for one patch."""
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def circuit():
        _apply(spec, patch)
        return qml.probs(wires=WIRES)

    return np.asarray(circuit(), dtype=np.float64)


def state(spec: CircuitSpec, patch) -> np.ndarray:
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def circuit():
        _apply(spec, patch)
        return qml.state()

    return np.asarray(circuit(), dtype=np.complex128)


def noisy_probs(
    spec: CircuitSpec, patch, depolarizing: float = 0.0, readout: float = 0.0
) -> np.ndarray:
    """Probabilities with depolarizing noise after every gate and bit-flip readout error (default.mixed)."""
    dev = qml.device("default.mixed", wires=N_QUBITS)

    @qml.qnode(dev)
    def circuit():
        _apply(spec, patch, depolarizing, readout)
        return qml.probs(wires=WIRES)

    return np.asarray(circuit(), dtype=np.float64)


def counts(
    spec: CircuitSpec,
    patch,
    shots: int,
    depolarizing: float = 0.0,
    readout: float = 0.0,
    seed: int | None = None,
) -> list[int]:
    """Measure the circuit ``shots`` times: how often each of the 16 basis states came up."""
    noisy = depolarizing > 0 or readout > 0
    dev = qml.device("default.mixed" if noisy else "default.qubit", wires=N_QUBITS, seed=seed)

    @qml.set_shots(shots)
    @qml.qnode(dev)
    def circuit():
        _apply(spec, patch, depolarizing, readout)
        return qml.counts(wires=WIRES, all_outcomes=True)

    result = circuit()
    return [int(result[format(i, f"0{N_QUBITS}b")]) for i in range(2**N_QUBITS)]
