"""A small made-up dataset, so tests never touch MNIST."""

import torch

from quanvlab.data import Split


def synthetic(n: int, seed: int) -> Split:
    """Class c = a bright 7x7 block at grid cell c of a 4x4 grid, plus noise: easy but not trivial."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 10
    x = torch.rand(n, 28, 28, generator=g) * 0.3
    for i, c in enumerate(y.tolist()):
        r, col = divmod(c, 4)
        x[i, 7 * r : 7 * r + 7, 7 * col : 7 * col + 7] += 0.7
    return Split(x.clamp(0, 1), y)
