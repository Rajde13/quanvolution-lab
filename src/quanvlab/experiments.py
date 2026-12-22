"""The experiment grids.

``tune`` runs first: for each (dataset, front-end, head) it tries a small learning-rate x weight-decay grid with a
separate seed and keeps the setting with the best *validation* accuracy. Every other experiment then uses each
front-end's own tuned setting, so no front-end is handicapped by a learning rate that happens to suit another.

``quick=True`` shrinks every grid (MNIST only, one seed, small training sets, few steps) for local debugging.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

from .data import DATASETS
from .frontends import FRONTENDS
from .heads import HEADS
from .train import Noise, RunConfig

SEEDS = (0, 1, 2, 3, 4)
TUNE_SEED = 1000
LRS = (1e-3, 3e-3, 1e-2)
WDS = (0.0, 1e-4)
SIZES = (100, 300, 1000, 3000, 10_000, None)  # None = all 54,000
DEPTHS = (1, 2, 4, 8)
FILTERS = (1, 2, 4)
ENTANGLERS = ("none", "ring", "all")
E4_TRAIN_NOISES = (Noise(), Noise(depolarizing=0.01), Noise(shots=64))
E4_TEST_NOISES = tuple(
    Noise(depolarizing=p, shots=s)
    for p in (0.0, 0.001, 0.01, 0.05)
    for s in (16, 64, 256, 1024, None)
)

Tuned = dict[tuple[str, str, str], tuple[float, float]]  # (dataset, frontend, head) -> (lr, wd)

_QUICK = {"max_epochs": 2, "min_steps": 40, "patience": 2}


def _hp(tuned: Tuned, dataset: str, frontend: str, head: str) -> dict:
    lr, wd = tuned.get((dataset, frontend, head), (1e-3, 0.0))
    return {"lr": lr, "weight_decay": wd}


def tune(tuned: Tuned, quick: bool = False) -> list[RunConfig]:
    datasets = ("mnist",) if quick else DATASETS
    lrs, wds = ((1e-3,), (0.0,)) if quick else (LRS, WDS)
    size = 2000 if quick else None
    extra = _QUICK if quick else {}
    return [
        RunConfig("tune", d, f, h, TUNE_SEED, train_size=size, lr=lr, weight_decay=wd, **extra)
        for d, f, h, lr, wd in product(datasets, FRONTENDS, HEADS, lrs, wds)
    ]


def e1(tuned: Tuned, quick: bool = False) -> list[RunConfig]:
    """Head-to-head: every front-end x both heads x both datasets, all training data."""
    datasets, seeds = (("mnist",), (0,)) if quick else (DATASETS, SEEDS)
    size, extra = (2000, _QUICK) if quick else (None, {})
    return [
        RunConfig("e1", d, f, h, s, train_size=size, **_hp(tuned, d, f, h), **extra)
        for d, f, h, s in product(datasets, FRONTENDS, HEADS, seeds)
    ]


def e2(tuned: Tuned, quick: bool = False) -> list[RunConfig]:
    """Circuit design: depth x filters x entangler for q_random; c_random at the same widths for reference."""
    datasets, seeds = (("mnist",), (0,)) if quick else (DATASETS, SEEDS)
    depths, filters, ents = (
        ((1, 2), (1, 2), ("none", "ring")) if quick else (DEPTHS, FILTERS, ENTANGLERS)
    )
    size, extra = (2000, _QUICK) if quick else (None, {})
    runs = [
        RunConfig(
            "e2",
            d,
            "q_random",
            "cnn",
            s,
            train_size=size,
            n_filters=nf,
            depth=dp,
            entangler=en,
            **_hp(tuned, d, "q_random", "cnn"),
            **extra,
        )
        for d, dp, nf, en, s in product(datasets, depths, filters, ents, seeds)
    ]
    runs += [
        RunConfig(
            "e2",
            d,
            "c_random",
            "cnn",
            s,
            train_size=size,
            n_filters=nf,
            **_hp(tuned, d, "c_random", "cnn"),
            **extra,
        )
        for d, nf, s in product(datasets, filters, seeds)
    ]
    return runs


def e3(tuned: Tuned, quick: bool = False) -> list[RunConfig]:
    """Trainable vs fixed, with a linear head so the front-end does the work; longer training for the curves."""
    datasets, seeds = (("mnist",), (0,)) if quick else (DATASETS, SEEDS)
    size, extra = (2000, _QUICK) if quick else (None, {"max_epochs": 30, "patience": 6})
    fes = ("q_trainable", "q_random", "c_learned", "c_random")
    return [
        RunConfig("e3", d, f, "linear", s, train_size=size, **_hp(tuned, d, f, "linear"), **extra)
        for d, f, s in product(datasets, fes, seeds)
    ]


def e4(tuned: Tuned, quick: bool = False) -> list[RunConfig]:
    """Noise: train clean or noisy, then test every model under every shot/depolarizing setting (MNIST)."""
    seeds = (0,) if quick else SEEDS
    size, extra = (1000, _QUICK) if quick else (10_000, {})
    test_noises = E4_TEST_NOISES[:3] if quick else E4_TEST_NOISES
    return [
        RunConfig(
            "e4",
            "mnist",
            "q_random",
            "cnn",
            s,
            train_size=size,
            train_noise=tn,
            test_noises=test_noises,
            **_hp(tuned, "mnist", "q_random", "cnn"),
            **extra,
        )
        # seed-major order: the runs of one seed share their noisy test features (cached in train.py)
        for s, tn in product(seeds, E4_TRAIN_NOISES[:2] if quick else E4_TRAIN_NOISES)
    ]


def e5(tuned: Tuned, quick: bool = False) -> list[RunConfig]:
    """Data efficiency: every front-end at 100 .. 54,000 training images (CNN head)."""
    datasets, seeds = (("mnist",), (0,)) if quick else (DATASETS, SEEDS)
    sizes, extra = ((100, 1000), _QUICK) if quick else (SIZES, {})
    return [
        RunConfig("e5", d, f, "cnn", s, train_size=n, **_hp(tuned, d, f, "cnn"), **extra)
        for d, f, n, s in product(datasets, FRONTENDS, sizes, seeds)
    ]


EXPERIMENTS: dict[str, Callable[[Tuned, bool], list[RunConfig]]] = {
    "tune": tune,
    "e1": e1,
    "e2": e2,
    "e3": e3,
    "e4": e4,
    "e5": e5,
}
