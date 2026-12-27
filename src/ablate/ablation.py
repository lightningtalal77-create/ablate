"""Leave-one-out ablation: remove a server (or a suspected stealer tool) and re-measure everyone else."""

from __future__ import annotations

from dataclasses import dataclass

from .analysis import ToolStat
from .cache import Cache
from .core import Task, Tool, Trial, menu_tokens
from .engine import mean_input_tokens, run_condition
from .providers import Provider
from .stats import paired_delta, per_task_success


@dataclass
class AblationResult:
    target: str  # server name or qname
    kind: str  # server | tool
    n_removed_tools: int
    n_tasks: int  # bystander tasks (tasks that do not need the removed tools)
    delta_mean: float
    delta_lo: float
    delta_hi: float
    tokens_saved_est: int
    measured_tokens_saved: float | None
    verdict: str  # hurts_others | neutral | helps_others | inconclusive

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _verdict(delta: dict) -> str:
    if delta["n_tasks"] < 5:
        return "inconclusive"
    if delta["lo"] > 0:
        return "hurts_others"  # removing it makes the OTHER tasks better
    if delta["hi"] < 0:
        return "helps_others"  # removing it makes the other tasks worse: it contributes
    return "neutral"


def ablate_one(
    provider: Provider, tools: list[Tool], dev_tasks: list[Task], base_dev: list[Trial], target_qnames: set[str],
    target: str, kind: str, reps: int, cache: Cache, workers: int, seed: int = 0,
) -> AblationResult:
    remaining = [t for t in tools if t.qname not in target_qnames]
    bystanders = [t for t in dev_tasks if not (set(t.expected) & target_qnames)]
    trials = run_condition(provider, remaining, bystanders, reps, cache, workers) if remaining and bystanders else []
    base_ps = per_task_success([t for t in base_dev if t.task_id in {b.id for b in bystanders}])
    ps = per_task_success(trials)
    delta = paired_delta(base_ps, ps, [b.id for b in bystanders], seed=seed)
    base_tokens = mean_input_tokens([t for t in base_dev if t.task_id in {b.id for b in bystanders}])
    new_tokens = mean_input_tokens(trials)
    measured = (base_tokens - new_tokens) if (base_tokens is not None and new_tokens is not None) else None
    removed_tools = [t for t in tools if t.qname in target_qnames]
    return AblationResult(
        target=target, kind=kind, n_removed_tools=len(removed_tools), n_tasks=delta["n_tasks"],
        delta_mean=delta["mean"], delta_lo=delta["lo"], delta_hi=delta["hi"],
        tokens_saved_est=menu_tokens(removed_tools), measured_tokens_saved=measured, verdict=_verdict(delta),
    )


def run_ablations(
    provider: Provider, tools: list[Tool], dev_tasks: list[Task], base_dev: list[Trial], stats: list[ToolStat],
    reps: int, cache: Cache, workers: int,
) -> list[AblationResult]:
    out: list[AblationResult] = []
    servers = sorted({t.server for t in tools})
    if len(servers) > 1:
        for s in servers:
            q = {t.qname for t in tools if t.server == s}
            out.append(ablate_one(provider, tools, dev_tasks, base_dev, q, s, "server", reps, cache, workers))
    # per-tool ablation only for tools that actually stole picks (others cannot be 'hurting')
    for st in stats:
        if st.steals:
            out.append(ablate_one(provider, tools, dev_tasks, base_dev, {st.qname}, st.qname, "tool", reps, cache, workers))
    return out
