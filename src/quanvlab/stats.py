"""Summaries across seeds.

With 5 seeds a percentile bootstrap is unreliable, so intervals use Student's t: a 95% CI on the mean over seeds,
and a *paired* CI on the difference between two front-ends (same seeds, splits and head), which removes the
seed-to-seed variation both share and is the right test for "is A better than B here?".
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

from scipy import stats as sps


def mean_ci(values: Sequence[float], conf: float = 0.95) -> dict:
    n = len(values)
    if n == 0:
        raise ValueError("no values")
    mean = sum(values) / n
    if n == 1:
        return {"mean": mean, "lo": mean, "hi": mean, "std": 0.0, "n": 1}
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = float(sps.t.ppf((1 + conf) / 2, n - 1)) * std / math.sqrt(n)  # not a NumPy number: JSON
    return {"mean": mean, "lo": mean - half, "hi": mean + half, "std": std, "n": n}


def paired_diff(a: dict[int, float], b: dict[int, float], conf: float = 0.95) -> dict:
    """CI on mean(a - b) over the seeds both have; ``significant`` when the interval excludes 0."""
    seeds = sorted(set(a) & set(b))
    out = mean_ci([a[s] - b[s] for s in seeds], conf)
    out["significant"] = out["n"] > 1 and (out["lo"] > 0 or out["hi"] < 0)
    out["seeds"] = seeds
    return out


def group_runs(runs: Iterable[dict], key: Callable[[dict], tuple]) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[key(r)].append(r)
    return dict(groups)


def summarize(
    runs: Iterable[dict], key: Callable[[dict], tuple], metric: str = "test_acc"
) -> list[dict]:
    """One row per group: the group key, the CI of ``metric`` across seeds, and the per-seed values.

    A group holds one run per seed; more means ``key`` leaves out something the runs differ in.
    """
    rows = []
    for k, rs in sorted(group_runs(runs, key).items(), key=lambda kv: str(kv[0])):
        by_seed = {r["config"]["seed"]: r[metric] for r in rs}
        if len(by_seed) < len(rs):
            raise ValueError(f"group {k} has several runs with the same seed")
        rows.append({"key": list(k), **mean_ci(list(by_seed.values())), "by_seed": by_seed})
    return rows
