"""Request models. Their bounds are the public limits; ``/health`` reports them so the UI can show the same ones."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..circuits import CircuitSpec

MAX_OPS = 160
MAX_SHOTS = 100_000
TRAIN_SIZE = (500, 5000)
MAX_EPOCHS = 5
MAX_DEPTH = 4
MAX_FILTERS = 4
LIMITS = {
    "max_ops": MAX_OPS,
    "max_shots": MAX_SHOTS,
    "train_size": TRAIN_SIZE,
    "max_epochs": MAX_EPOCHS,
    "max_depth": MAX_DEPTH,
    "max_filters": MAX_FILTERS,
}

Pixel = Annotated[float, Field(ge=0, le=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class OpIn(Strict):
    gate: Literal["RX", "RY", "RZ", "CNOT"]
    wires: Annotated[list[Annotated[int, Field(ge=0, le=3)]], Field(min_length=1, max_length=2)]
    param: float | None = None


class SpecIn(Strict):
    """The circuit JSON shared with the browser (:class:`quanvlab.circuits.CircuitSpec`)."""

    ops: Annotated[list[OpIn], Field(max_length=MAX_OPS)]
    depth: Annotated[int, Field(ge=1, le=MAX_OPS)]
    entangler: Literal["none", "ring", "all"]
    seed: Annotated[int, Field(ge=0, le=0xFFFFFFFF)] | None = None
    n_qubits: Literal[4] = 4
    encoding: Literal["ry_pi"] = "ry_pi"
    version: Literal[1] = 1
    name: Annotated[str, Field(max_length=100)] = ""

    @model_validator(mode="after")
    def _is_a_valid_circuit(self) -> SpecIn:
        self.to_spec()  # raises ValueError, which pydantic reports as a 422
        return self

    def to_spec(self) -> CircuitSpec:
        return CircuitSpec.from_dict(self.model_dump())


class SimulateIn(Strict):
    spec: SpecIn
    patch: Annotated[list[Pixel], Field(min_length=4, max_length=4)]
    shots: Annotated[int, Field(ge=1, le=MAX_SHOTS)] | None = None
    depolarizing: Annotated[float, Field(ge=0, le=0.5)] = 0.0
    readout: Annotated[float, Field(ge=0, le=0.5)] = 0.0
    seed: Annotated[int, Field(ge=0, le=0xFFFFFFFF)] | None = None


class TrainIn(Strict):
    model_config = ConfigDict(
        extra="forbid", frozen=True
    )  # hashable: identical requests share one job

    dataset: Literal["mnist", "fashion"] = "mnist"
    frontend: Literal["raw", "c_random", "c_learned", "q_random", "q_trainable"] = "q_random"
    head: Literal["linear", "cnn"] = "cnn"
    depth: Annotated[int, Field(ge=1, le=MAX_DEPTH)] = 1
    n_filters: Annotated[int, Field(ge=1, le=MAX_FILTERS)] = 1
    entangler: Literal["none", "ring", "all"] = "ring"
    train_size: Annotated[int, Field(ge=TRAIN_SIZE[0], le=TRAIN_SIZE[1])] = 2000
    epochs: Annotated[int, Field(ge=1, le=MAX_EPOCHS)] = 3
    seed: Annotated[int, Field(ge=0, le=9999)] = 0
