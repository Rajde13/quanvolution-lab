"""Datasets and splits.

Every run sees the same protocol:

* **Test set**: the official 10,000 test images, used once per run, after training.
* **Validation set**: 6,000 images held out of the official training set, fixed for all runs (its own seed), used
  only for early stopping and hyperparameter tuning.
* **Training set**: a class-balanced subset of the remaining 54,000 images, drawn with the run's seed, so
  data-efficiency curves are not skewed by an unlucky class mix.

Images are ``float32`` in [0, 1], shape ``[N, 28, 28]``. Files live in ``$QUANVLAB_DATA`` (default
``~/.cache/quanvlab``), outside the repository and outside OneDrive.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

DATASETS = ("mnist", "fashion")
N_CLASSES = 10
VAL_SIZE = 6000
VAL_SEED = 20261219  # fixed: every run shares the same validation set
FULL_TRAIN = 54_000


def data_root() -> Path:
    return Path(os.environ.get("QUANVLAB_DATA", Path.home() / ".cache" / "quanvlab"))


@dataclass(frozen=True)
class Split:
    x: Tensor  # [N, 28, 28] float32 in [0, 1]
    y: Tensor  # [N] int64

    def __len__(self) -> int:
        return self.y.shape[0]

    def subset(self, idx: Tensor) -> Split:
        return Split(self.x[idx], self.y[idx])


@dataclass(frozen=True)
class Splits:
    train: Split
    val: Split
    test: Split


@cache
def load(name: str, train: bool) -> Split:
    """The official train or test split, downloaded by torchvision on first use."""
    import torchvision  # imported lazily: tests and the API can run without touching the datasets

    if name == "mnist":
        cls = torchvision.datasets.MNIST
    elif name == "fashion":
        cls = torchvision.datasets.FashionMNIST
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    ds = cls(root=str(data_root() / "torchvision"), train=train, download=True)
    return Split(ds.data.to(torch.float32) / 255.0, ds.targets.to(torch.int64))


def balanced_allocation(available: list[int], n: int, generator: torch.Generator) -> list[int]:
    """How many samples to take per class: as equal as possible, never more than a class has.

    Water-filling from the scarcest class up: each class takes an equal share of what is left, or all it has if
    that is less, so scarce classes pass their unused share on. The few samples left by rounding then go, one each,
    to randomly chosen classes that still have spare samples.
    """
    k = len(available)
    if n > sum(available):
        raise ValueError(f"asked for {n} samples from {sum(available)}")
    alloc = [0] * k
    remaining = n
    for j, i in enumerate(sorted(range(k), key=lambda c: available[c])):
        alloc[i] = min(available[i], remaining // (k - j))
        remaining -= alloc[i]
    while remaining > 0:
        spare = [i for i in range(k) if alloc[i] < available[i]]
        for j in torch.randperm(len(spare), generator=generator)[:remaining].tolist():
            alloc[spare[j]] += 1
            remaining -= 1
    return alloc


def stratified_indices(y: Tensor, n: int, generator: torch.Generator) -> Tensor:
    """``n`` shuffled indices with classes as balanced as the data allows (see :func:`balanced_allocation`)."""
    classes = torch.unique(y)
    members = [torch.nonzero(y == c).flatten() for c in classes]
    alloc = balanced_allocation([len(m) for m in members], n, generator)
    picks = [
        m[torch.randperm(len(m), generator=generator)[:a]]
        for m, a in zip(members, alloc, strict=True)
    ]
    out = torch.cat(picks)
    return out[torch.randperm(len(out), generator=generator)]


def make_splits(
    train_full: Split,
    test: Split,
    seed: int,
    train_size: int | None = None,
    val_size: int = VAL_SIZE,
) -> Splits:
    """Fixed validation set, then a seeded class-balanced training subset of what remains."""
    g_val = torch.Generator().manual_seed(VAL_SEED)
    val_idx = stratified_indices(train_full.y, val_size, g_val)
    mask = torch.ones(len(train_full), dtype=torch.bool)
    mask[val_idx] = False
    pool = torch.nonzero(mask).flatten()
    n = len(pool) if train_size is None else train_size
    g = torch.Generator().manual_seed(seed)
    train_idx = pool[stratified_indices(train_full.y[pool], n, g)]
    return Splits(train_full.subset(train_idx), train_full.subset(val_idx), test)


def dataset_splits(name: str, seed: int, train_size: int | None = None) -> Splits:
    return make_splits(load(name, True), load(name, False), seed, train_size)
