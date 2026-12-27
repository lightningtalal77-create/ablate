"""Small, dependency-free statistics: Wilson intervals and paired bootstrap."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Iterable

from .core import Trial


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion. Returns (0, 1) when n == 0."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def per_task_success(trials: Iterable[Trial]) -> dict[str, float]:
    """Mean success per task over its (non-error) repetitions."""
    acc: dict[str, list[int]] = defaultdict(list)
    for t in trials:
        if t.error:
            continue
        acc[t.task_id].append(1 if t.correct else 0)
    return {k: sum(v) / len(v) for k, v in acc.items() if v}


def accuracy(trials: Iterable[Trial]) -> tuple[float, int, int]:
    ok = n = 0
    for t in trials:
        if t.error:
            continue
        n += 1
        ok += 1 if t.correct else 0
    return (ok / n if n else 0.0, ok, n)


def paired_bootstrap(diffs: list[float], iters: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Bootstrap the mean of per-task differences. Returns (mean, lo, hi).

    Resamples TASKS (not individual repetitions) so the interval reflects
    task-to-task variation, which is the honest unit of evidence.
    """
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean = sum(diffs) / n
    if n == 1:
        return (mean, mean, mean)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return (mean, lo, hi)


def paired_delta(base: dict[str, float], other: dict[str, float], task_ids: Iterable[str], seed: int = 0) -> dict:
    """Per-task paired difference (other - base) with a bootstrap interval."""
    diffs = [other[t] - base[t] for t in task_ids if t in base and t in other]
    mean, lo, hi = paired_bootstrap(diffs, seed=seed)
    return {"n_tasks": len(diffs), "mean": mean, "lo": lo, "hi": hi}


def verdict(delta: dict, max_drop: float = 0.02) -> str:
    """Honest three-way (+ inconclusive) verdict from a paired delta.

    improved      - the whole interval is above zero
    regression    - the whole interval is below zero (or mean drops more than max_drop)
    no_regression - no significant drop and the mean did not fall by more than max_drop
    inconclusive  - too few tasks to say
    """
    if delta["n_tasks"] < 5:
        return "inconclusive"
    if delta["lo"] > 0:
        return "improved"
    if delta["hi"] < 0 or delta["mean"] < -max_drop:
        return "regression"
    return "no_regression"
