"""Classifier heads placed on top of every front-end's ``[N, C, 14, 14]`` features."""

from __future__ import annotations

from torch import nn

HEADS = ("linear", "cnn")


def build_head(name: str, in_channels: int, n_classes: int = 10, grid: int = 14) -> nn.Module:
    """``linear``: a linear probe, which shows how separable the features are on their own.
    ``cnn``: conv(16, 3x3) -> ReLU -> 2x2 max-pool -> FC(64) -> ReLU -> FC(classes), a small realistic head.
    """
    if name == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(in_channels * grid * grid, n_classes))
    if name == "cnn":
        half = grid // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * half * half, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )
    raise ValueError(f"unknown head {name!r}; choose from {HEADS}")


def count_params(module: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
