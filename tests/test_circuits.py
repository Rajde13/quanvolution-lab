import pytest

from quanvlab.circuits import CircuitSpec, Op, entangling_pairs, random_spec


def test_random_spec_is_deterministic():
    assert random_spec(7, depth=3, entangler="all") == random_spec(7, depth=3, entangler="all")
    assert random_spec(7).ops != random_spec(8).ops


@pytest.mark.parametrize("entangler,n_cnots", [("none", 0), ("ring", 4), ("all", 6)])
def test_layer_structure(entangler, n_cnots):
    spec = random_spec(0, depth=2, entangler=entangler)
    assert spec.n_params == 8
    assert sum(op.gate == "CNOT" for op in spec.ops) == 2 * n_cnots
    assert len(entangling_pairs(entangler)) == n_cnots


def test_json_round_trip():
    spec = random_spec(3, depth=4, entangler="ring")
    assert CircuitSpec.from_json(spec.to_json()) == spec


def test_with_params_replaces_angles_in_order():
    spec = random_spec(1, depth=1, entangler="ring")
    new = spec.with_params([0.1, 0.2, 0.3, 0.4])
    assert new.params() == [0.1, 0.2, 0.3, 0.4]
    assert [op.gate for op in new.ops] == [op.gate for op in spec.ops]


@pytest.mark.parametrize(
    "op",
    [
        Op("RX", (0, 1), 0.1),
        Op("RX", (0,), None),
        Op("CNOT", (1, 1)),
        Op("CNOT", (0, 4)),
        Op("H", (0,)),
    ],
)
def test_invalid_ops_are_rejected(op):
    with pytest.raises(ValueError):
        CircuitSpec((op,), depth=1, entangler="none")
