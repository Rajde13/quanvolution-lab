"""The comparisons and the table that the site's Results page reads."""

import csv
from pathlib import Path

import pytest

from quanvlab.runner import (
    aggregate_e2,
    aggregate_e3,
    aggregate_e5,
    summary_rows,
    write_summary,
)


def _run(acc: float, seed: int, **config) -> dict:
    base = {"dataset": "mnist", "frontend": "q_random", "seed": seed}
    return {
        "config": {**base, **config},
        "test_acc": acc,
        "mean_entangling_capability": 0.0,
        "n_train": config.get("train_size", 0),
        "curve": [{"epoch": 1, "val_acc": acc}],
        "specs": [],
    }


def test_e2_compares_linked_with_unlinked_circuits_averaged_over_depths():
    acc = {("none", 1): 0.90, ("none", 2): 0.92, ("ring", 1): 0.85, ("ring", 2): 0.89}
    runs = [
        _run(a + 0.01 * seed, seed, depth=depth, n_filters=1, entangler=ent)
        for (ent, depth), a in acc.items()
        for seed in range(3)
    ]
    runs += [
        _run(0.86 + 0.01 * seed, seed, frontend="c_random", depth=1, n_filters=1, entangler="ring")
        for seed in range(3)
    ]
    c, classical = aggregate_e2(runs)["comparisons"]
    assert (classical["a"], classical["b"]) == ("none", "c_random")
    assert classical["mean"] == pytest.approx(0.05)
    assert (c["dataset"], c["n_filters"], c["a"], c["b"]) == ("mnist", 1, "ring", "none")
    assert c["mean"] == pytest.approx(-0.04)
    assert c["significant"] and c["n"] == 3


def test_e3_and_e5_pair_runs_of_the_same_seed():
    level = {"raw": 0.9, "c_random": 0.8, "c_learned": 0.85, "q_random": 0.7, "q_trainable": 0.75}
    runs = [
        _run(a + 0.05 * seed, seed, frontend=f, train_size=n)
        for f, a in level.items()
        for n in (100, 300)
        for seed in range(3)
    ]
    e5 = {(c["n_train"], c["a"], c["b"]): c for c in aggregate_e5(runs)["comparisons"]}
    assert len(e5) == 10
    assert e5[300, "q_random", "raw"]["mean"] == pytest.approx(-0.2)
    # the seeds differ by far more than this, but in both front-ends alike
    assert e5[100, "q_random", "c_random"]["std"] == pytest.approx(0, abs=1e-12)
    e3 = aggregate_e3([r for r in runs if r["n_train"] == 100])["comparisons"]
    assert [(c["a"], c["b"], round(c["mean"], 6)) for c in e3] == [
        ("q_trainable", "q_random", 0.05),
        ("q_trainable", "c_learned", -0.1),
    ]


def test_summary_table_has_one_line_per_result(tmp_path: Path):
    row = {"key": ["mnist", "raw"], "mean": 0.9123456, "lo": 0.9, "hi": 0.92, "n": 5}
    path = tmp_path / "summary.csv"
    write_summary(path, summary_rows("e3", [row]))
    with path.open(newline="", encoding="utf-8") as f:
        (line,) = csv.DictReader(f)
    assert {k: v for k, v in line.items() if v} == {
        "experiment": "e3",
        "dataset": "mnist",
        "frontend": "raw",
        "test_acc": "0.91235",
        "ci_low": "0.9",
        "ci_high": "0.92",
        "runs": "5",
    }
