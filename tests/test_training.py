"""Data splits, front-ends, the training loop and statistics, on a small synthetic dataset (no downloads)."""

import json

import pytest
import torch
from synthetic import synthetic

from quanvlab.data import Splits, make_splits, stratified_indices
from quanvlab.experiments import EXPERIMENTS
from quanvlab.frontends import FRONTENDS, CRandom, NoisyQuanvolution, build_frontend, circuit_specs
from quanvlab.heads import HEADS, build_head
from quanvlab.quanv import Quanvolution
from quanvlab.runner import _write_atomic, load_tuned, main, shard_of
from quanvlab.stats import mean_ci, paired_diff, summarize
from quanvlab.train import Noise, RunConfig, _features, run


@pytest.fixture(scope="module")
def splits() -> Splits:
    return Splits(synthetic(600, 0), synthetic(200, 1), synthetic(200, 2))


QUICK = {"max_epochs": 3, "min_steps": 60, "patience": 3, "lr": 3e-3}


# ---- data ---------------------------------------------------------------------------------------------------


def test_stratified_indices_are_balanced_and_unique():
    y = torch.arange(1000) % 10
    idx = stratified_indices(y, 95, torch.Generator().manual_seed(0))
    assert len(idx) == len(set(idx.tolist())) == 95
    counts = torch.bincount(y[idx], minlength=10)
    assert counts.min() >= 9 and counts.max() <= 10


def test_imbalanced_classes_water_fill_and_full_size_takes_everything():
    # class 0 is scarce: it gives up its unused share, the rest stay balanced
    y = torch.cat([torch.zeros(3, dtype=torch.int64), torch.arange(1, 10).repeat_interleave(50)])
    idx = stratified_indices(y, 93, torch.Generator().manual_seed(1))
    counts = torch.bincount(y[idx], minlength=10)
    assert counts[0] == 3 and counts[1:].min() == 10 and counts[1:].max() == 10
    full = stratified_indices(y, len(y), torch.Generator().manual_seed(1))
    assert sorted(full.tolist()) == list(range(len(y)))
    with pytest.raises(ValueError):
        stratified_indices(y, len(y) + 1, torch.Generator())


def test_splits_fixed_val_disjoint_train_and_seeded_subsets():
    full, test = synthetic(1200, 3), synthetic(100, 4)
    a = make_splits(full, test, seed=0, train_size=200, val_size=100)
    b = make_splits(full, test, seed=1, train_size=200, val_size=100)
    assert torch.equal(a.val.x, b.val.x)  # same validation set for every run
    assert not torch.equal(a.train.x, b.train.x)  # different training subsets per seed
    assert len(a.train) == 200 and len(a.val) == 100
    val_rows = {tuple(r.flatten()[:8].tolist()) for r in a.val.x}
    assert not any(tuple(r.flatten()[:8].tolist()) in val_rows for r in a.train.x)


# ---- front-ends and heads -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", FRONTENDS)
@pytest.mark.parametrize("n_filters", [1, 2])
def test_frontend_shapes(name, n_filters):
    fe = build_frontend(name, seed=0, n_filters=n_filters)
    out = fe(torch.rand(3, 28, 28))
    channels = 4 if name == "raw" else 4 * n_filters
    assert out.shape == (3, channels, 14, 14) and fe.out_channels == channels
    for head in HEADS:
        assert build_head(head, channels)(out).shape == (3, 10)


def test_c_random_is_seeded():
    x = torch.rand(2, 28, 28)
    assert torch.equal(CRandom(1, 5)(x), CRandom(1, 5)(x))
    assert not torch.equal(CRandom(1, 5)(x), CRandom(1, 6)(x))


def test_clean_noisy_quanvolution_equals_exact():
    specs = circuit_specs(0, 2, 2, "ring")
    x = torch.rand(2, 28, 28)
    torch.testing.assert_close(
        NoisyQuanvolution(specs)(x), Quanvolution(specs)(x), atol=1e-5, rtol=0
    )


def test_noise_moves_features_toward_zero():
    specs = circuit_specs(0, 1, 2, "all")
    x = torch.rand(2, 28, 28)
    clean = Quanvolution(specs)(x).abs().mean()
    noisy = NoisyQuanvolution(specs, depolarizing=0.05)(x).abs().mean()
    assert noisy < clean


def test_noise_is_rejected_for_non_quantum_frontends():
    with pytest.raises(ValueError):
        RunConfig("t", "mnist", "raw", "cnn", 0, train_noise=Noise(shots=64))


def test_run_id_is_stable_and_sensitive():
    a = RunConfig("e1", "mnist", "q_random", "cnn", 0)
    assert a.run_id() == RunConfig("e1", "mnist", "q_random", "cnn", 0).run_id()
    assert a.run_id() != RunConfig("e1", "mnist", "q_random", "cnn", 1).run_id()


# ---- training -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("frontend", FRONTENDS)
def test_every_frontend_learns_the_synthetic_task(frontend, splits):
    cfg = RunConfig("t", "synthetic", frontend, "linear", seed=0, **QUICK)
    r = run(cfg, splits=splits)
    assert r["test_acc"] > 0.6, r["test_acc"]  # chance is 0.1
    assert r["curve"] and r["best_val_acc"] >= max(p["val_acc"] for p in r["curve"]) - 1e-12
    json.dumps(r)  # results must be JSON-serialisable
    if frontend in ("q_random", "q_trainable"):
        assert len(r["specs"]) == 1 and len(r["entangling_capability"]) == 1


def test_trainable_quantum_angles_change(splits):
    r = run(RunConfig("t", "synthetic", "q_trainable", "linear", seed=0, **QUICK), splits=splits)
    start = circuit_specs(0, 1, 1, "ring")[0].params()
    assert r["specs"][0]["ops"][0]["param"] != start[0]


def test_noisy_training_and_noisy_tests(splits):
    cfg = RunConfig(
        "t",
        "synthetic",
        "q_random",
        "cnn",
        seed=0,
        train_noise=Noise(shots=64),
        test_noises=(Noise(), Noise(depolarizing=0.01, shots=256)),
        **QUICK,
    )
    r = run(cfg, splits=splits)
    assert [t["label"] for t in r["noisy_tests"]] == ["p=0,r=0,shots=inf", "p=0.01,r=0,shots=256"]
    assert abs(r["noisy_tests"][0]["test_acc"] - r["test_acc"]) < 1e-12
    assert all(t["test_acc"] > 0.5 for t in r["noisy_tests"])


def test_runs_are_reproducible(splits):
    cfg = RunConfig("t", "synthetic", "c_learned", "cnn", seed=3, **QUICK)
    a, b = run(cfg, splits=splits), run(cfg, splits=splits)
    assert a["test_acc"] == b["test_acc"] and a["curve"] == b["curve"]


# ---- runner and statistics ----------------------------------------------------------------------------------


def test_load_tuned_picks_best_validation_setting(tmp_path):
    for i, (lr, acc) in enumerate([(1e-3, 0.90), (3e-3, 0.95), (1e-2, 0.93)]):
        _write_atomic(
            tmp_path / "tune" / f"{i}.json",
            {
                "config": {
                    "dataset": "mnist",
                    "frontend": "raw",
                    "head": "cnn",
                    "lr": lr,
                    "weight_decay": 0.0,
                },
                "best_val_acc": acc,
            },
        )
    assert load_tuned(tmp_path) == {("mnist", "raw", "cnn"): (3e-3, 0.0)}
    assert not list(tmp_path.rglob("*.tmp"))


def test_mean_ci_and_paired_diff():
    ci = mean_ci([0.9, 0.92, 0.91, 0.93, 0.89])
    assert ci["lo"] < 0.91 < ci["hi"] and ci["n"] == 5
    a = {s: 0.95 + 0.001 * s for s in range(5)}
    b = {s: 0.90 + 0.001 * s for s in range(5)}
    assert paired_diff(a, b)["significant"]  # constant gap: the paired test sees it clearly
    same = {s: v + (0.001 if s % 2 else -0.001) for s, v in a.items()}
    assert not paired_diff(a, same)["significant"]
    json.dumps(paired_diff(a, b))  # plain Python values, so results can be saved


def test_summarize_refuses_groups_that_mix_different_runs():
    runs = [
        {"config": {"seed": 0, "head": h}, "test_acc": acc} for h, acc in [("a", 0.5), ("b", 0.9)]
    ]
    assert [r["mean"] for r in summarize(runs, lambda r: (r["config"]["head"],))] == [0.5, 0.9]
    with pytest.raises(ValueError, match="same seed"):
        summarize(runs, lambda r: ("all",))


def test_shot_noise_is_independent_across_images():
    """Regression: identical images far apart must not get identical shot noise."""
    x = torch.full((4100, 28, 28), 0.3)
    fe = NoisyQuanvolution(circuit_specs(0, 1, 1, "ring"), shots=16)
    f = _features(fe, x, torch.device("cpu"))
    assert not torch.equal(f[0], f[4096])


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_shards_cover_the_grid_exactly_once(name):
    configs = EXPERIMENTS[name]({}, False)
    ids = [c.run_id() for i in range(3) for c in shard_of(configs, name, i, 3)]
    assert len(ids) == len(set(ids)) and set(ids) == {c.run_id() for c in configs}


def test_experiments_wait_for_complete_tuning(tmp_path, capsys):
    assert main(["run", "e1", "--quick", "--out", str(tmp_path)]) == 2
    assert "tuning runs missing" in capsys.readouterr().out
