"""The measurement engine: run a tool menu against tasks, repeatedly, with caching."""

from __future__ import annotations

import hashlib
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from .cache import Cache
from .core import Choice, Task, Tool, Trial, menu_names, tools_signature
from .providers import SYSTEM_PROMPT, Provider


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def run_condition(
    provider: Provider,
    tools: list[Tool],
    tasks: list[Task],
    reps: int,
    cache: Cache,
    workers: int = 8,
    progress: Callable[[int, int], None] | None = None,
    system: str = SYSTEM_PROMPT,
) -> list[Trial]:
    """Ask the model to pick a tool for every (task, rep) with this exact menu.

    Results are cached on (provider, model, menu, task, rep), so re-running is free
    and an interrupted run resumes where it stopped.
    """
    names = menu_names(tools)
    rev = {v: k for k, v in names.items()}
    sig = tools_signature(tools)
    jobs = [(task, rep) for task in tasks for rep in range(reps)]
    total = len(jobs)
    done = [0]

    def one(job):
        task, rep = job
        key = Cache.key("choose", provider.name, provider.model, getattr(provider, "temperature", ""), sig,
                        task.id, task.text, rep, system)
        hit = cache.get(key)
        if hit is not None:
            choice = Choice.from_dict(hit)
        else:
            choice = provider.choose(system, task.text, tools, _seed(sig, task.id, rep))
            if not choice.error:  # never cache failures
                cache.put(key, choice.to_dict())
        picked = rev.get(choice.api_name) if choice.api_name else None
        trial = Trial(
            task_id=task.id, rep=rep, picked=picked, correct=(picked in task.expected) if picked else False,
            input_tokens=choice.input_tokens, error=choice.error,
        )
        done[0] += 1
        if progress and (done[0] % 10 == 0 or done[0] == total):
            progress(done[0], total)
        return trial

    if workers <= 1 or provider.is_mock:
        return [one(j) for j in jobs]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, jobs))


def split_tasks(tasks: list[Task], dev_fraction: float = 0.5) -> tuple[list[Task], list[Task], bool]:
    """Deterministic, stratified dev/test split. Returns (dev, test, heldout_ok).

    Tasks are grouped by the tool they primarily need and split inside each group, so every
    tool with 2+ tasks has at least one dev task and one held-out test task.
    Decisions (what to remove / rewrite) use DEV tasks only; headline numbers use the
    held-out TEST tasks, so rewrites cannot simply overfit the tasks they were scored on.
    """
    groups: dict[str, list[Task]] = {}
    for t in tasks:
        groups.setdefault(t.expected[0], []).append(t)
    dev: list[Task] = []
    test: list[Task] = []
    for _, items in sorted(groups.items()):
        items = sorted(items, key=lambda t: hashlib.sha1(t.id.encode()).hexdigest())
        if len(items) == 1:
            dev.extend(items)
            continue
        k = min(len(items) - 1, max(1, int(round(len(items) * dev_fraction))))
        dev.extend(items[:k])
        test.extend(items[k:])
    if len(dev) < 5 or len(test) < 5:
        return list(tasks), list(tasks), False
    return dev, test, True


def mean_input_tokens(trials: list[Trial]) -> float | None:
    vals = [t.input_tokens for t in trials if t.input_tokens is not None and not t.error]
    return sum(vals) / len(vals) if vals else None


def error_count(trials: list[Trial]) -> int:
    return sum(1 for t in trials if t.error)


def shuffled(items: list, seed: int) -> list:
    out = list(items)
    random.Random(seed).shuffle(out)
    return out
