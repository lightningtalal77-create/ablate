"""End-to-end audit: load -> baseline -> findings -> ablation -> slim (guarded) -> report."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from . import __version__
from .ablation import run_ablations
from .analysis import analyze
from .cache import Cache
from .config import Config
from .core import Task, Tool, menu_tokens
from .engine import error_count, mean_input_tokens, run_condition, split_tasks
from .lint import lint
from .loader import load_tools, save_manifest
from .optimize import optimize
from .providers import Provider, make_provider
from .stats import accuracy, wilson
from .taskgen import load_tasks, save_tasks


def estimate_calls(cfg: Config, n_tools: int, n_servers: int, n_tasks: int) -> dict:
    """Upper-bound number of model calls, so you can check cost BEFORE running."""
    dev = max(1, int(n_tasks * cfg.dev_fraction))
    test = max(1, n_tasks - dev)
    baseline = n_tasks * cfg.reps
    server_abl = (n_servers * dev * cfg.reps) if n_servers > 1 else 0
    tool_abl = 5 * dev * cfg.reps  # assumes up to 5 suspected stealers
    optimise = (2 + cfg.max_rewrites) * dev * cfg.reps + test * cfg.reps
    total = baseline + server_abl + tool_abl + optimise
    return {
        "baseline": baseline, "server_ablations": server_abl, "tool_ablations_max": tool_abl,
        "optimise_max": optimise, "total_max": total, "tasks": n_tasks, "reps": cfg.reps,
        "note": "Upper bound. Cached calls are free and re-runs resume from the cache. "
                "Each call sends the full tool menu, so cost scales with menu size.",
    }


def validate_tasks(tools: list[Tool], tasks: list[Task]) -> None:
    known = {t.qname for t in tools}
    bad = sorted({e for t in tasks for e in t.expected if e not in known})
    if bad:
        raise ValueError("tasks expect tools that were not loaded: " + ", ".join(bad[:8]) + (" ..." if len(bad) > 8 else ""))


def _say(msg: str, progress: Callable | None):
    if progress:
        progress(msg)


def run_pipeline(
    cfg: Config,
    agent: Provider | None = None,
    generator: Provider | None = None,
    tools: list[Tool] | None = None,
    tasks: list[Task] | None = None,
    run_name: str | None = None,
    progress: Callable[[str], None] | None = print,
    cache: Cache | None = None,
) -> dict:
    t0 = time.time()
    agent = agent or make_provider(cfg.model)
    generator = generator or make_provider(cfg.generator)
    _say("loading tools ...", progress)
    if tools is None:
        tools, errors = load_tools(cfg)
    if tasks is None:
        tpath = cfg.path(cfg.tasks_file)
        if not tpath.exists():
            raise FileNotFoundError(f"{tpath} not found. Write your own tasks or run `ablate gen-tasks`.")
        tasks = load_tasks(tpath)
    validate_tasks(tools, tasks)
    dev, test, heldout = split_tasks(tasks, cfg.dev_fraction)
    own_cache = cache is None
    cache = cache or Cache(cfg.path(cfg.cache_path))
    hits0, miss0 = cache.hits, cache.misses

    def prog(label):
        return lambda d, n: _say(f"  {label}: {d}/{n} calls", progress) if (d == n or d % 50 == 0) else None

    # 1. baseline on every task
    _say(f"baseline: {len(tasks)} tasks x {cfg.reps} reps, {len(tools)} tools ({menu_tokens(tools)} est. menu tokens)", progress)
    base = run_condition(agent, tools, tasks, cfg.reps, cache, cfg.workers, prog("baseline"))
    errs = error_count(base)
    if errs > max(3, 0.2 * len(base)):
        first = next((t.error for t in base if t.error), "")
        raise RuntimeError(f"{errs}/{len(base)} model calls failed - check your API key/model name. First error: {first}")
    dev_ids = {t.id for t in dev}
    base_dev = [t for t in base if t.task_id in dev_ids]

    # 2. findings, measured on DEV tasks only (test tasks stay untouched for the final numbers)
    covered = {e for t in tasks for e in t.expected}
    stats, conf = analyze(tools, dev, base_dev, cfg.guard, covered)

    # 3. ablations on DEV
    _say("ablation: removing servers / suspected stealers ...", progress)
    ablations = run_ablations(agent, tools, dev, base_dev, stats, cfg.reps, cache, cfg.workers)

    # 4. guarded slimming, final numbers on held-out TEST
    _say("slimming with the regression guard ...", progress)
    slim = optimize(agent, generator, tools, dev, test, heldout, base, stats, conf, cfg, cache, prog("slim"))

    findings = lint(tools)
    acc_all = accuracy(base)
    lo, hi = wilson(acc_all[1], acc_all[2])
    summary = {
        "meta": {
            "ablate_version": __version__, "provider": agent.name, "model": agent.model, "mock": bool(agent.is_mock),
            "generator_model": generator.model, "n_tools": len(tools), "n_servers": len({t.server for t in tools}),
            "n_tasks": len(tasks), "n_dev": len(dev), "n_test": len(test), "heldout": heldout, "reps": cfg.reps,
            "menu_tokens_est": menu_tokens(tools), "model_calls_made": cache.misses - miss0,
            "cache_hits": cache.hits - hits0, "baseline_errors": errs, "seconds": round(time.time() - t0, 1),
            "run_name": run_name or "run", "tasks_generated": sum(1 for t in tasks if t.source == "generated"),
            "tasks_user": sum(1 for t in tasks if t.source != "generated"),
        },
        "baseline": {
            "accuracy_all": acc_all[0], "ci_lo": lo, "ci_hi": hi,
            "mean_input_tokens": mean_input_tokens(base),
        },
        "tools": [s.to_dict() for s in stats],
        "confusion": conf,
        "ablations": [a.to_dict() for a in ablations],
        "slim": slim.to_dict(),
        "lint": [f.to_dict() for f in findings],
    }

    out = cfg.path(cfg.out_dir) / (run_name or "latest")
    out.mkdir(parents=True, exist_ok=True)
    save_manifest(tools, out / "tools.json")
    save_tasks(tasks, out / "tasks.json")
    save_manifest(slim.slim_tools, out / "slim_manifest.json")
    (out / "baseline_trials.json").write_text(json.dumps([t.to_dict() for t in base]), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from .report import write_reports

    write_reports(summary, out)
    summary["out_dir"] = str(out)
    if own_cache:
        cache.close()
    _say(f"done in {summary['meta']['seconds']}s -> {out}", progress)
    return summary
