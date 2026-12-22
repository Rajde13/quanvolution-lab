"""One training run: (dataset, front-end, head, seed, size, circuit settings, noise) -> metrics.

Protocol (identical for every front-end):

* Fixed front-ends (``raw``, ``c_random``, ``q_random``) compute features once; only the head trains.
  Learned front-ends (``c_learned``, ``q_trainable``) train end to end on the images.
* Adam with the configured learning rate and weight decay, batch 128. Training is measured in steps
  (``max(max_epochs * steps_per_epoch, min_steps)``), so a 100-image run still gets enough updates.
* Validation accuracy is checked every epoch (at least every 50 steps); the best weights are kept and training
  stops after ``patience`` checks without improvement. The test set is evaluated once, with the best weights.
* CPU unless ``device`` says otherwise (only the Colab notebook passes ``cuda``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import torch
from torch import Tensor, nn

from . import __version__
from . import sim_torch as st
from .data import Split, Splits, dataset_splits
from .frontends import FIXED, QUANTUM, NoisyQuanvolution, build_frontend, circuit_specs
from .heads import build_head, count_params


@dataclass(frozen=True)
class Noise:
    depolarizing: float = 0.0
    readout: float = 0.0
    shots: int | None = None

    @property
    def is_clean(self) -> bool:
        return self.depolarizing == 0 and self.readout == 0 and not self.shots

    def label(self) -> str:
        shots = "inf" if not self.shots else str(self.shots)
        return f"p={self.depolarizing:g},r={self.readout:g},shots={shots}"


PROTOCOL_VERSION = 2  # 2: independent shot noise for every image (was repeated every 4096)


@dataclass(frozen=True)
class RunConfig:
    experiment: str
    dataset: str
    frontend: str
    head: str
    seed: int
    train_size: int | None = None  # None = all 54,000 non-validation training images
    n_filters: int = 1
    depth: int = 1
    entangler: str = "ring"
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 128
    max_epochs: int = 15
    min_steps: int = 600
    patience: int = 4
    train_noise: Noise = field(default_factory=Noise)
    test_noises: tuple[Noise, ...] = ()  # extra noisy test evaluations (q_random only)
    # Bump when the data protocol or training loop changes, so old result files are not reused as "done".
    protocol: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        noisy = not self.train_noise.is_clean or any(not n.is_clean for n in self.test_noises)
        if noisy and self.frontend != "q_random":
            raise ValueError("noise settings apply to the q_random front-end only")

    def to_dict(self) -> dict:
        return asdict(self)

    def run_id(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def set_determinism(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(
    model: nn.Module, x: Tensor, y: Tensor, device: torch.device, batch_size: int = 1024
) -> tuple[float, float, Tensor]:
    """Accuracy, mean cross-entropy and the 10x10 confusion matrix (rows = true class)."""
    model.eval()
    correct, loss_sum = 0, 0.0
    confusion = torch.zeros(10, 10, dtype=torch.int64)
    for i in range(0, len(y), batch_size):
        xb, yb = x[i : i + batch_size].to(device), y[i : i + batch_size].to(device)
        logits = model(xb)
        loss_sum += nn.functional.cross_entropy(logits, yb, reduction="sum").item()
        pred = logits.argmax(1)
        correct += (pred == yb).sum().item()
        confusion += torch.bincount(yb.cpu() * 10 + pred.cpu(), minlength=100).reshape(10, 10)
    return correct / len(y), loss_sum / len(y), confusion


@torch.no_grad()
def _features(
    frontend: nn.Module, x: Tensor, device: torch.device, batch_size: int = 4096
) -> Tensor:
    frontend = frontend.to(device).eval()
    if isinstance(frontend, NoisyQuanvolution):
        # One call = one continuous noise stream; it chunks internally. Calling it per batch would restart its
        # generator and give images in different batches the same shot noise.
        return frontend(x.to(device)).cpu()
    return torch.cat(
        [frontend(x[i : i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)]
    )


_NOISY_CACHE: OrderedDict[tuple, Tensor] = OrderedDict()
_NOISY_CACHE_SIZE = 24  # one seed's full E4 test grid (~30 MB each for MNIST's 10k test images)


def _noisy_test_features(
    cfg: RunConfig, specs, nz: Noise, x: Tensor, device: torch.device
) -> Tensor:
    """Noisy test-set features, cached: every E4 run of a seed tests the same circuits under the same noise.

    The shot-noise seed is fixed per (run seed, noise setting), so cached and recomputed features are identical.
    """
    key = (cfg.dataset, tuple(s.content_hash() for s in specs), nz, cfg.seed, x.shape[0])
    if key in _NOISY_CACHE:
        _NOISY_CACHE.move_to_end(key)
        return _NOISY_CACHE[key]
    fe = NoisyQuanvolution(specs, nz.depolarizing, nz.readout, nz.shots, seed=3 * cfg.seed + 2)
    feats = _features(fe, x, device)
    _NOISY_CACHE[key] = feats
    while len(_NOISY_CACHE) > _NOISY_CACHE_SIZE:
        _NOISY_CACHE.popitem(last=False)
    return feats


def run(
    cfg: RunConfig,
    device: str = "cpu",
    splits: Splits | None = None,
    on_model: Callable[[nn.Module, nn.Module], None] | None = None,
    on_step: Callable[[int, int], None] | None = None,
    on_eval: Callable[[dict], None] | None = None,
    eval_every: int | None = None,
) -> dict:
    """Train one model and return its metrics as a JSON-ready dict.

    ``on_model(frontend, head)`` receives the trained modules (best weights), e.g. to export them.
    ``on_step(step, total)`` and ``on_eval(point)`` report progress; an exception raised in one stops the run.
    ``eval_every`` overrides how many steps lie between validation checks. These are arguments, not settings in
    ``cfg``, because every field of ``cfg`` is part of the run id.
    """
    dev = torch.device(device)
    set_determinism(cfg.seed, dev)
    t0 = time.perf_counter()
    splits = splits or dataset_splits(cfg.dataset, cfg.seed, cfg.train_size)
    frontend = build_frontend(cfg.frontend, cfg.seed, cfg.n_filters, cfg.depth, cfg.entangler)
    specs = (
        circuit_specs(cfg.seed, cfg.n_filters, cfg.depth, cfg.entangler)
        if cfg.frontend in QUANTUM
        else []
    )
    fixed = cfg.frontend in FIXED

    # ---- inputs: cached features for fixed front-ends, raw images otherwise -------------------------------
    t_feat = time.perf_counter()
    if fixed:
        if cfg.frontend == "q_random" and not cfg.train_noise.is_clean:
            n = cfg.train_noise
            noise = (specs, n.depolarizing, n.readout, n.shots)
            # distinct streams for train, val and (in _noisy_test_features) test
            train_fe = NoisyQuanvolution(*noise, seed=3 * cfg.seed)
            val_fe = NoisyQuanvolution(*noise, seed=3 * cfg.seed + 1)
        else:
            train_fe = val_fe = frontend
        x_train = _features(train_fe, splits.train.x, dev)
        x_val = _features(val_fe, splits.val.x, dev)
        x_test = _features(frontend, splits.test.x, dev)
        model = build_head(cfg.head, frontend.out_channels)
    else:
        x_train, x_val, x_test = splits.train.x, splits.val.x, splits.test.x
        model = nn.Sequential(frontend, build_head(cfg.head, frontend.out_channels))
    feature_seconds = time.perf_counter() - t_feat
    model = model.to(dev)
    # Move the data once instead of batch by batch (a no-op on the CPU, most of the speed on a GPU).
    x_train, x_val, x_test = x_train.to(dev), x_val.to(dev), x_test.to(dev)
    y_train, y_val, y_test = splits.train.y.to(dev), splits.val.y.to(dev), splits.test.y.to(dev)

    # ---- training -------------------------------------------------------------------------------------------
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = len(y_train)
    steps_per_epoch = math.ceil(n / cfg.batch_size)
    total_steps = max(cfg.max_epochs * steps_per_epoch, cfg.min_steps)
    eval_every = eval_every or (
        steps_per_epoch if steps_per_epoch >= 50 else 50
    )  # once per epoch, tiny sets every 50 steps
    g = torch.Generator().manual_seed(cfg.seed)
    best = (-1.0, None, 0)  # (val_acc, state, step)
    curve, bad, step, running, since = [], 0, 0, 0.0, 0
    t_train = time.perf_counter()
    while step < total_steps and bad < cfg.patience:
        perm = torch.randperm(n, generator=g).to(
            dev
        )  # drawn on the CPU: same order on every device
        for i in range(0, n, cfg.batch_size):
            model.train()
            idx = perm[i : i + cfg.batch_size]
            xb, yb = x_train[idx], y_train[idx]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.detach().double()  # no GPU sync per step
            step += 1
            since += 1
            if on_step is not None:
                on_step(step, total_steps)
            if step % eval_every == 0 or step == total_steps:
                val_acc, val_loss, _ = evaluate(model, x_val, y_val, dev)
                curve.append(
                    {
                        "step": step,
                        "epoch": step / steps_per_epoch,
                        "train_loss": float(running) / since,
                        "val_acc": val_acc,
                        "val_loss": val_loss,
                    }
                )
                if on_eval is not None:
                    on_eval(curve[-1])
                running, since = 0.0, 0
                if val_acc > best[0]:
                    best, bad = (val_acc, copy.deepcopy(model.state_dict()), step), 0
                else:
                    bad += 1
            if step >= total_steps or bad >= cfg.patience:
                break
    train_seconds = time.perf_counter() - t_train
    model.load_state_dict(best[1])
    if on_model is not None:
        on_model(frontend, model if fixed else model[1])

    # ---- test (once, best weights) --------------------------------------------------------------------------
    test_acc, test_loss, confusion = evaluate(model, x_test, y_test, dev)
    noisy_tests = []
    for nz in cfg.test_noises:
        feats = _noisy_test_features(cfg, specs, nz, splits.test.x, dev)
        acc, loss, _ = evaluate(model, feats, y_test, dev)
        noisy_tests.append({**asdict(nz), "label": nz.label(), "test_acc": acc, "test_loss": loss})

    final_specs = frontend.current_specs() if cfg.frontend == "q_trainable" else specs
    return {
        "run_id": cfg.run_id(),
        "config": cfg.to_dict(),
        "best_val_acc": best[0],
        "best_step": best[2],
        "steps": step,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "confusion": confusion.tolist(),
        "noisy_tests": noisy_tests,
        "curve": curve,
        "n_train": n,
        "trainable_params": count_params(model),
        "specs": [s.to_dict() for s in final_specs],
        "entangling_capability": [st.entangling_capability(s, n_samples=512) for s in final_specs],
        "seconds": {
            "features": feature_seconds,
            "train": train_seconds,
            "total": time.perf_counter() - t0,
        },
        "env": {
            "device": str(dev),
            "torch": torch.__version__,
            "quanvlab": __version__,
            "python": platform.python_version(),
        },
    }


def split_from_tensors(x: Tensor, y: Tensor) -> Split:
    """Helper for tests and notebooks: wrap tensors as a :class:`Split`."""
    return Split(x.to(torch.float32), y.to(torch.int64))
