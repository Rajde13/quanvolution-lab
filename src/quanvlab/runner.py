"""Resumable experiment runner.

    python -m quanvlab.runner run tune e1 e5 [--quick] [--device cpu] [--out DIR] [--limit N] [--workers K]
    python -m quanvlab.runner status [--quick] [--out DIR]
    python -m quanvlab.runner aggregate [--quick] [--out DIR] [--results results]

Each finished run is written at once to ``OUT/<experiment>/<run_id>.json`` (via a temporary file, so a crash never
leaves half a file). A run whose file exists is skipped, so an interrupted session (e.g. a Colab disconnect)
resumes where it stopped. ``OUT`` defaults to ``$QUANVLAB_DATA/runs`` (``runs-quick`` with ``--quick``).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from .data import data_root
from .experiments import EXPERIMENTS, Tuned
from .stats import paired_diff, summarize
from .train import run

REPO = Path(__file__).resolve().parents[2]


def default_out(quick: bool) -> Path:
    return data_root() / ("runs-quick" if quick else "runs")


def load_runs(out: Path, experiment: str) -> list[dict]:
    d = out / experiment
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.exists() else []


def load_tuned(out: Path) -> Tuned:
    best: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    for r in load_runs(out, "tune"):
        c = r["config"]
        key = (c["dataset"], c["frontend"], c["head"])
        if key not in best or r["best_val_acc"] > best[key][0]:
            best[key] = (r["best_val_acc"], c["lr"], c["weight_decay"])
    return {k: (lr, wd) for k, (_, lr, wd) in best.items()}


def _write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def shard_of(configs: list, name: str, index: int, count: int) -> list:
    """The part of a grid one worker handles. E4 is split by seed so each worker's noisy-feature cache is reused."""
    if name == "e4":
        return [c for c in configs if c.seed % count == index]
    return configs[index::count]


def run_workers(args, out: Path, name: str) -> int:
    """Run one experiment as ``args.workers`` parallel processes, each on its own shard."""
    base = [
        sys.executable,
        "-m",
        "quanvlab.runner",
        "run",
        name,
        "--device",
        args.device,
        "--out",
        str(out),
    ]
    base += ["--quick"] * args.quick + ["--allow-untuned"] * args.allow_untuned
    base += ["--limit", str(args.limit)] if args.limit else []
    procs = [
        subprocess.Popen([*base, "--shard", f"{i}/{args.workers}"]) for i in range(args.workers)
    ]
    return max(abs(p.wait()) for p in procs)


def cmd_run(args) -> int:
    out = Path(args.out) if args.out else default_out(args.quick)
    for name in args.experiments:
        tuned = load_tuned(out)
        tune_missing = sum(
            not (out / "tune" / f"{c.run_id()}.json").exists()
            for c in EXPERIMENTS["tune"]({}, args.quick)
        )
        if name != "tune" and tune_missing and not args.allow_untuned:
            print(
                f"[{name}] {tune_missing} tuning runs missing in {out / 'tune'}; "
                "run `tune` first (or --allow-untuned)"
            )
            return 2
        if args.workers > 1:
            if code := run_workers(args, out, name):
                return code
            continue
        configs = EXPERIMENTS[name](tuned, args.quick)
        if args.shard:
            index, count = map(int, args.shard.split("/"))
            configs = shard_of(configs, name, index, count)
        todo = [c for c in configs if not (out / name / f"{c.run_id()}.json").exists()]
        done = len(configs) - len(todo)
        if args.limit:
            todo = todo[: args.limit]
        print(f"[{name}] {len(configs)} runs, {done} done, running {len(todo)} -> {out / name}")
        t0 = time.perf_counter()
        for i, cfg in enumerate(todo, 1):
            result = run(cfg, device=args.device)
            _write_atomic(out / name / f"{cfg.run_id()}.json", result)
            c = result["config"]
            elapsed = time.perf_counter() - t0
            print(
                f"[{name}] {i}/{len(todo)} {c['dataset']:7s} {c['frontend']:11s} {c['head']:6s} "
                f"n={result['n_train']:<5d} seed={c['seed']} test={result['test_acc']:.4f} "
                f"({result['seconds']['total']:.0f}s, eta {elapsed / i * (len(todo) - i) / 60:.0f} min)",
                flush=True,
            )
    return 0


def cmd_status(args) -> int:
    out = Path(args.out) if args.out else default_out(args.quick)
    tuned = load_tuned(out)
    for name, fn in EXPERIMENTS.items():
        configs = fn(tuned, args.quick)
        done = sum((out / name / f"{c.run_id()}.json").exists() for c in configs)
        print(
            f"{name:5s} {done:4d}/{len(configs):<4d} "
            f"{'' if name == 'tune' else 'uses tuned settings' if tuned else 'waits for tune'}"
        )
    return 0


# --------------------------------------------------------------------------------------------------------------
# Aggregation -> results/*.json (small files, committed, read by the site)
# --------------------------------------------------------------------------------------------------------------

E1_PAIRS = [
    ("q_random", "c_random"),
    ("q_random", "raw"),
    ("q_trainable", "c_learned"),
    ("q_random", "c_learned"),
]
E3_PAIRS = [("q_trainable", "q_random"), ("q_trainable", "c_learned")]
E5_PAIRS = [(f, "raw") for f in ("c_random", "c_learned", "q_random", "q_trainable")] + [
    ("q_random", "c_random")
]


def _by_seed(runs, **match) -> dict[int, float]:
    return {
        r["config"]["seed"]: r["test_acc"]
        for r in runs
        if all(r["config"][k] == v for k, v in match.items())
    }


def aggregate_e1(runs: list[dict]) -> dict:
    def key(r):
        return (r["config"]["dataset"], r["config"]["head"], r["config"]["frontend"])

    rows = summarize(runs, key)
    comparisons = []
    for d in sorted({r["config"]["dataset"] for r in runs}):
        for h in sorted({r["config"]["head"] for r in runs}):
            for a, b in E1_PAIRS:
                diff = paired_diff(
                    _by_seed(runs, dataset=d, head=h, frontend=a),
                    _by_seed(runs, dataset=d, head=h, frontend=b),
                )
                if diff["n"]:
                    comparisons.append({"dataset": d, "head": h, "a": a, "b": b, **diff})
    cost = summarize(runs, key, metric="trainable_params")
    feat = summarize(runs, key, metric="feature_seconds")
    return {"rows": rows, "comparisons": comparisons, "params": cost, "feature_seconds": feat}


def _mean_by_seed(runs: list[dict[int, float]]) -> dict[int, float]:
    return {s: sum(r[s] for r in runs) / len(runs) for s in runs[0]}


def aggregate_e2(runs: list[dict]) -> dict:
    def key(r):
        c = r["config"]
        return (c["dataset"], c["frontend"], c["depth"], c["n_filters"], c["entangler"])

    rows = summarize(runs, key)
    ent = summarize(runs, key, metric="mean_entangling_capability")
    for row, e in zip(rows, ent, strict=True):
        row["entangling_capability"] = e["mean"]
    # does linking the qubits help? linked minus unlinked circuits, each averaged over the depths first;
    # and unlinked circuits minus the classical random filters of the same width
    by_design = defaultdict(list)
    for r in rows:
        dataset, frontend, _, n_filters, entangler = r["key"]
        name = entangler if frontend == "q_random" else frontend
        by_design[dataset, n_filters, name].append(r["by_seed"])
    comparisons = [
        {
            "dataset": d,
            "n_filters": nf,
            "a": a,
            "b": b,
            **paired_diff(_mean_by_seed(by_design[d, nf, a]), _mean_by_seed(by_design[d, nf, b])),
        }
        for d, nf in sorted({(d, nf) for d, nf, _ in by_design})
        for a, b in (("ring", "none"), ("all", "none"), ("none", "c_random"))
        if (d, nf, a) in by_design and (d, nf, b) in by_design
    ]
    return {"rows": rows, "comparisons": comparisons}


def aggregate_e3(runs: list[dict]) -> dict:
    rows = summarize(runs, lambda r: (r["config"]["dataset"], r["config"]["frontend"]))
    curves = [
        {
            "dataset": r["config"]["dataset"],
            "frontend": r["config"]["frontend"],
            "seed": r["config"]["seed"],
            "curve": [(p["epoch"], p["val_acc"]) for p in r["curve"]],
        }
        for r in runs
    ]
    trained = [
        {"seed": r["config"]["seed"], "dataset": r["config"]["dataset"], "specs": r["specs"]}
        for r in runs
        if r["config"]["frontend"] == "q_trainable"
    ]
    by_key = {tuple(r["key"]): r["by_seed"] for r in rows}
    comparisons = [
        {"dataset": d, "a": a, "b": b, **paired_diff(by_key[d, a], by_key[d, b])}
        for d in sorted({d for d, _ in by_key})
        for a, b in E3_PAIRS
    ]
    return {
        "rows": rows,
        "comparisons": comparisons,
        "curves": curves,
        "trained_specs": trained,
    }


def aggregate_e4(runs: list[dict]) -> dict:
    flat = []
    for r in runs:
        tn = r["config"]["train_noise"]
        train_label = f"p={tn['depolarizing']:g},r={tn['readout']:g},shots={tn['shots'] or 'inf'}"
        for t in r["noisy_tests"]:
            flat.append(
                {
                    "config": {"seed": r["config"]["seed"]},
                    "train": train_label,
                    "test": t["label"],
                    "depolarizing": t["depolarizing"],
                    "shots": t["shots"],
                    "test_acc": t["test_acc"],
                }
            )
    rows = summarize(flat, lambda r: (r["train"], r["test"]))
    meta = {(f["train"], f["test"]): (f["depolarizing"], f["shots"]) for f in flat}
    for row in rows:
        row["depolarizing"], row["shots"] = meta[tuple(row["key"])]
    return {"rows": rows}


def aggregate_e5(runs: list[dict]) -> dict:
    rows = summarize(
        runs, lambda r: (r["config"]["dataset"], r["config"]["frontend"], r["n_train"])
    )
    by_key = {tuple(r["key"]): r["by_seed"] for r in rows}
    comparisons = [
        {
            "dataset": d,
            "n_train": n,
            "a": a,
            "b": b,
            **paired_diff(by_key[d, a, n], by_key[d, b, n]),
        }
        for d, n in sorted({(d, n) for d, _, n in by_key})
        for a, b in E5_PAIRS
    ]
    return {"rows": rows, "comparisons": comparisons}


def aggregate_tune(out: Path) -> dict:
    return {
        "n_runs": len(load_runs(out, "tune")),
        "best": [
            {"dataset": d, "frontend": f, "head": h, "lr": lr, "weight_decay": wd}
            for (d, f, h), (lr, wd) in sorted(load_tuned(out).items())
        ],
    }


AGGREGATORS = {
    "e1": aggregate_e1,
    "e2": aggregate_e2,
    "e3": aggregate_e3,
    "e4": aggregate_e4,
    "e5": aggregate_e5,
}


# what each part of a row's key is called in results/summary.csv
KEY_NAMES = {
    "e1": ("dataset", "head", "frontend"),
    "e2": ("dataset", "frontend", "depth", "n_filters", "entangler"),
    "e3": ("dataset", "frontend"),
    "e4": ("train_noise", "test_noise"),
    "e5": ("dataset", "frontend", "n_train"),
}


def summary_rows(name: str, rows: list[dict]) -> list[dict]:
    """The rows of one experiment as flat records for the table of all results."""
    return [
        {
            "experiment": name,
            **dict(zip(KEY_NAMES[name], r["key"], strict=True)),
            "test_acc": round(r["mean"], 5),
            "ci_low": round(r["lo"], 5),
            "ci_high": round(r["hi"], 5),
            "runs": r["n"],
        }
        for r in rows
    ]


def write_summary(path: Path, records: list[dict]) -> None:
    columns = ["experiment", *dict.fromkeys(k for names in KEY_NAMES.values() for k in names)]
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(
            f, [*columns, "test_acc", "ci_low", "ci_high", "runs"], lineterminator="\n"
        )
        out.writeheader()
        out.writerows(records)


def _derived(r: dict) -> dict:
    caps = r.get("entangling_capability") or [0.0]
    return {
        **r,
        "feature_seconds": r["seconds"]["features"],
        "mean_entangling_capability": sum(caps) / len(caps),
    }


def cmd_aggregate(args) -> int:
    out = Path(args.out) if args.out else default_out(args.quick)
    results = (
        Path(args.results)
        if args.results
        else REPO / ("results-quick" if args.quick else "results")
    )
    results.mkdir(parents=True, exist_ok=True)
    (results / "tune.json").write_text(json.dumps(aggregate_tune(out), indent=1))
    records = []
    for name, agg in AGGREGATORS.items():
        runs = [_derived(r) for r in load_runs(out, name)]
        if not runs:
            print(f"{name}: no runs yet")
            continue
        summary = agg(runs)
        records += summary_rows(name, summary["rows"])
        (results / f"{name}.json").write_text(
            json.dumps({"n_runs": len(runs), **summary}, indent=1)
        )
        print(f"{name}: {len(runs)} runs -> {results / f'{name}.json'}")
    write_summary(results / "summary.csv", records)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m quanvlab.runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "status", "aggregate"):
        p = sub.add_parser(name)
        p.add_argument("--quick", action="store_true", help="tiny grids for local debugging")
        p.add_argument("--out", help="run directory (default: $QUANVLAB_DATA/runs[-quick])")
        if name == "run":
            p.add_argument("experiments", nargs="+", choices=list(EXPERIMENTS))
            p.add_argument("--device", default="cpu", help="cpu (default) or cuda on Colab")
            p.add_argument("--limit", type=int, default=0, help="run at most N runs per experiment")
            p.add_argument("--allow-untuned", action="store_true")
            p.add_argument(
                "--workers", type=int, default=1, help="parallel processes per experiment"
            )
            p.add_argument("--shard", help="internal: I/K, the part of the grid this worker runs")
        if name == "aggregate":
            p.add_argument("--results", help="where to write summaries (default: results[-quick]/)")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "status": cmd_status, "aggregate": cmd_aggregate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
