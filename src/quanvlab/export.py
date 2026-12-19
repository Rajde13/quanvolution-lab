"""Exports from Python to the web app.

``python -m quanvlab.export golden``  writes the test fixtures the TypeScript simulator must reproduce.
Later phases add ``specs``, ``models`` and ``results`` here.
"""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

import torch

from . import sim_torch as st
from .circuits import ENTANGLERS, mulberry32, random_spec

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
GOLDEN_PATH = WEB / "src" / "quantum" / "__fixtures__" / "golden.json"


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


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m quanvlab.export")
    ap.add_argument("what", choices=["golden"])
    args = ap.parse_args()
    if args.what == "golden":
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(json.dumps(golden(), indent=1))
        print(f"wrote {GOLDEN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
