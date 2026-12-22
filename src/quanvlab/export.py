"""Exports from Python to the web app.

``python -m quanvlab.export golden``  writes the test fixtures the TypeScript simulator must reproduce.
``python -m quanvlab.export samples``  writes a few test images per dataset for the site's sample picker.
``python -m quanvlab.export models``  trains the demo classifiers (E1's small-CNN runs, seed 0, tuned settings) on the
CPU and writes each head as ONNX, plus a manifest with every front-end's parameters. The browser computes the
front-end's features itself, so the feature maps it draws are exactly what the head classifies.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from itertools import islice
from pathlib import Path

import torch
from torch import nn

from . import sim_torch as st
from .circuits import ENTANGLERS, mulberry32, random_spec
from .data import data_root, load
from .experiments import DATASETS, e1
from .frontends import CLearned, CRandom
from .quanv import Quanvolution
from .runner import load_tuned
from .train import run

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
GOLDEN_PATH = WEB / "src" / "quantum" / "__fixtures__" / "golden.json"
SAMPLES_PATH = WEB / "public" / "samples" / "samples.json"
MODELS_DIR = WEB / "public" / "models"
PARITY_DIR = WEB / "src" / "model" / "__fixtures__"
PARITY_ATOL = 1e-4


def _cplx(v: torch.Tensor) -> list[list[float]]:
    return [[float(z.real), float(z.imag)] for z in v]


def golden() -> dict:
    rng_cases = [
        {"seed": s, "values": list(islice(mulberry32(s), 12))} for s in (0, 1, 42, 2**32 - 1)
    ]
    patch_rng = mulberry32(2024)
    cases = []
    for i, (depth, ent) in enumerate([(d, e) for d in (1, 2, 4) for e in ENTANGLERS]):
        spec = random_spec(seed=100 + i, depth=depth, entangler=ent)
        patch = [next(patch_rng) for _ in range(4)]
        x = torch.tensor(patch, dtype=torch.float64)
        steps = st.run_steps(spec, x)
        p = st.probs(spec, x[None])[0]
        cases.append(
            {
                "spec": spec.to_dict(),
                "patch": patch,
                "steps": [_cplx(s) for s in steps],
                "probs": p.tolist(),
                "expvals": st.expvals_from_probs(p[None])[0].tolist(),
                "meyer_wallach": [float(st.meyer_wallach(s[None])[0]) for s in steps],
                "entangling_capability": st.entangling_capability(spec),
            }
        )
    noisy = []
    for p_dep, r in [(0.01, 0.0), (0.05, 0.02)]:
        spec = random_spec(seed=7, depth=2, entangler="ring")
        x = torch.tensor([0.1, 0.5, 0.9, 0.3], dtype=torch.float64)
        noisy.append(
            {
                "spec": spec.to_dict(),
                "patch": x.tolist(),
                "depolarizing": p_dep,
                "readout": r,
                "probs": st.noisy_probs(spec, x[None], p_dep, r)[0].tolist(),
            }
        )
    return {"version": 1, "atol": 1e-9, "rng": rng_cases, "cases": cases, "noisy": noisy}


def head_to_onnx(head: nn.Module, in_channels: int, path: Path) -> None:
    """Write a classifier head as ONNX: ``features [N, C, 14, 14]`` -> ``logits [N, 10]``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        head.cpu().eval(),
        (torch.zeros(1, in_channels, 14, 14),),
        str(path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "n"}, "logits": {0: "n"}},
        opset_version=17,
        dynamo=False,  # the head is plain conv/linear layers; this path needs no extra dependency
    )


def onnx_logits(path: Path, features: torch.Tensor) -> torch.Tensor:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return torch.from_numpy(session.run(["logits"], {"features": features.numpy()})[0])


def frontend_params(frontend: nn.Module) -> dict:
    """What the browser needs to compute this front-end's features."""
    if isinstance(frontend, Quanvolution):
        return {"specs": [s.to_dict() for s in frontend.current_specs()]}
    if isinstance(frontend, CRandom):
        return {"w": frontend.w.tolist(), "b": frontend.b.tolist()}
    if isinstance(frontend, CLearned):  # one 2x2 kernel per channel, flattened to (TL, TR, BL, BR)
        return {
            "w": frontend.conv.weight.detach().flatten(1).tolist(),
            "b": frontend.conv.bias.detach().tolist(),
        }
    return {}


def sample_indices(labels: torch.Tensor, per_class: int = 2) -> list[int]:
    return [i for c in range(10) for i in (labels == c).nonzero()[:per_class, 0].tolist()]


def export_models(runs: Path) -> None:
    tuned = load_tuned(runs)
    configs = [c for c in e1(tuned) if c.head == "cnn" and c.seed == 0]
    missing = [
        (c.dataset, c.frontend) for c in configs if (c.dataset, c.frontend, c.head) not in tuned
    ]
    if missing:
        raise SystemExit(f"no tuning results for {missing} in {runs}")
    manifest = {"version": 1, "models": []}
    for dataset in DATASETS:
        test = load(dataset, train=False)
        idx = sample_indices(test.y)
        images = test.x[idx]
        parity = {
            "atol": PARITY_ATOL,
            "labels": test.y[idx].tolist(),
            "images": (images * 255).round().int().flatten(1).tolist(),
            "logits": {},
            "features": {},  # of the first image
        }
        for cfg in (c for c in configs if c.dataset == dataset):
            trained: list[nn.Module] = []
            result = run(cfg, on_model=lambda *m, out=trained: out.extend(m))
            frontend, head = (m.cpu().eval() for m in trained)
            path = MODELS_DIR / f"{dataset}-{cfg.frontend}.onnx"
            head_to_onnx(head, frontend.out_channels, path)
            with torch.no_grad():
                features = frontend(images)
                logits = head(features)
            error = (onnx_logits(path, features) - logits).abs().max().item()
            if not math.isfinite(error) or error > PARITY_ATOL:
                raise SystemExit(f"{path.name}: ONNX differs from PyTorch by {error:.2e}")
            manifest["models"].append(
                {
                    "dataset": dataset,
                    "frontend": cfg.frontend,
                    "file": path.name,
                    "channels": frontend.out_channels,
                    "test_acc": result["test_acc"],
                    "run_id": cfg.run_id(),
                    "params": frontend_params(frontend),
                }
            )
            parity["logits"][cfg.frontend] = logits.tolist()
            parity["features"][cfg.frontend] = features[0].flatten().tolist()
            print(
                f"{path.name}: test {result['test_acc']:.4f}, ONNX max diff {error:.1e}", flush=True
            )
        PARITY_DIR.mkdir(parents=True, exist_ok=True)
        (PARITY_DIR / f"parity-{dataset}.json").write_text(json.dumps(parity))
    (MODELS_DIR / "manifest.json").write_text(json.dumps(manifest))


CLASS_NAMES = {
    "mnist": [str(d) for d in range(10)],
    "fashion": [
        "T-shirt",
        "Trousers",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Trainer",
        "Bag",
        "Ankle boot",
    ],
}


def samples() -> dict:
    """One test image per class; pixels are 784 bytes (0 = black), row by row, in base64."""
    out = {}
    for dataset in DATASETS:
        test = load(dataset, train=False)
        out[dataset] = [
            {
                "label": CLASS_NAMES[dataset][int(test.y[i])],
                "pixels": base64.b64encode(
                    bytes((test.x[i] * 255).round().int().flatten().tolist())
                ).decode(),
            }
            for i in sample_indices(test.y, per_class=1)
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m quanvlab.export")
    ap.add_argument("what", choices=["golden", "samples", "models"])
    ap.add_argument("--runs", type=Path, help="run files with the tuning results")
    args = ap.parse_args()
    if args.what == "golden":
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(json.dumps(golden(), indent=1))
        print(f"wrote {GOLDEN_PATH.relative_to(ROOT)}")
    if args.what == "samples":
        SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
        SAMPLES_PATH.write_text(json.dumps(samples()))
        print(f"wrote {SAMPLES_PATH.relative_to(ROOT)}")
    if args.what == "models":
        export_models(args.runs or data_root() / "runs")


if __name__ == "__main__":
    main()
