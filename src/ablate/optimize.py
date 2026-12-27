"""Slim the tool set - but only keep changes that provably do not make the agent worse."""

from __future__ import annotations

from dataclasses import dataclass, field

from .analysis import PROBLEM_LABELS, ToolStat
from .cache import Cache
from .config import Config
from .core import Task, Tool, Trial, menu_tokens
from .engine import mean_input_tokens, run_condition
from .providers import Provider
from .stats import paired_delta, per_task_success, verdict

PROMPT_VERSION = "rewrite-v1"


@dataclass
class Rewrite:
    qname: str
    old: str
    new: str
    accepted: bool = False
    reason: str = ""
    dev_delta: dict | None = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class SlimResult:
    removed: list[str] = field(default_factory=list)
    rewrites: list[Rewrite] = field(default_factory=list)
    slim_tools: list[Tool] = field(default_factory=list)
    dev: dict = field(default_factory=dict)
    test: dict = field(default_factory=dict)
    heldout: bool = True
    changed: bool = True  # False when the candidate failed the held-out check and was rolled back
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "changed": self.changed,
            "removed": self.removed,
            "rewrites": [r.to_dict() for r in self.rewrites],
            "slim_tool_count": len(self.slim_tools),
            "dev": self.dev,
            "test": self.test,
            "heldout": self.heldout,
            "notes": self.notes,
        }


def _valid(old: str, new: str, max_chars: int) -> str | None:
    """Return a rejection reason, or None if the rewrite is acceptable to evaluate."""
    if not new.strip():
        return "empty rewrite"
    if len(new) > max_chars:
        return f"longer than {max_chars} characters"
    if new.strip() == old.strip():
        return "identical to the original"
    if "```" in new or "\n" in new:
        return "contains markup or newlines"
    return None


def _apply(tools: list[Tool], removed: set[str], new_desc: dict[str, str]) -> list[Tool]:
    out = []
    for t in tools:
        if t.qname in removed:
            continue
        out.append(t.with_description(new_desc[t.qname]) if t.qname in new_desc else t)
    return out


def _evaluate(agent: Provider, base_tools: list[Tool], cand_tools: list[Tool], tasks: list[Task],
              base_trials: list[Trial], cfg: Config, cache: Cache, label: str, progress=None) -> dict:
    ids = {t.id for t in tasks}
    trials = run_condition(agent, cand_tools, tasks, cfg.reps, cache, cfg.workers, progress)
    base_ps = per_task_success([t for t in base_trials if t.task_id in ids])
    new_ps = per_task_success(trials)
    delta = paired_delta(base_ps, new_ps, [t.id for t in tasks])
    common = [t for t in base_ps if t in new_ps]
    tb, ta = menu_tokens(base_tools), menu_tokens(cand_tools)
    return {
        "label": label,
        "acc_before": (sum(base_ps[t] for t in common) / len(common)) if common else None,
        "acc_after": (sum(new_ps[t] for t in common) / len(common)) if common else None,
        "delta": delta,
        "verdict": verdict(delta, cfg.guard.max_drop),
        "tokens_before_est": tb,
        "tokens_after_est": ta,
        "tokens_saved_pct": (100.0 * (tb - ta) / tb) if tb else 0.0,
        "token_ok": ta <= tb * (1 + cfg.guard.token_slack),
        "measured_input_tokens_before": mean_input_tokens([t for t in base_trials if t.task_id in ids]),
        "measured_input_tokens_after": mean_input_tokens(trials),
        "n_tasks": len(tasks),
        "errors": sum(1 for t in trials if t.error),
    }


def _accept(ev: dict) -> bool:
    """The guard. A change is kept only if it is a real improvement, or costs nothing in accuracy AND saves tokens."""
    if ev["verdict"] == "improved":
        return ev["token_ok"]
    if ev["verdict"] == "no_regression":
        return ev["tokens_after_est"] < ev["tokens_before_est"]
    return False


def optimize(
    agent: Provider, generator: Provider, tools: list[Tool], dev: list[Task], test: list[Task], heldout: bool,
    base_trials: list[Trial], stats: list[ToolStat], confusion: list[dict], cfg: Config, cache: Cache, progress=None,
) -> SlimResult:
    res = SlimResult(heldout=heldout)
    by_q = {t.qname: t for t in tools}
    removed = {s.qname for s in stats if s.label == "unused"} if cfg.remove_unused else set()

    # ---- propose rewrites for problem tools (worst first) ----
    cands = [s for s in stats if s.label in PROBLEM_LABELS or s.steals]
    cands.sort(key=lambda s: (s.own_acc if s.own_acc is not None else 1.0, -s.steal_rate))
    cands = [c for c in cands if c.qname not in removed][: cfg.max_rewrites]
    proposals: dict[str, str] = {}
    for s in cands:
        tool = by_q[s.qname]
        partners = []
        for c in confusion:
            if c["expected"] == s.qname and c["picked"] in by_q:
                partners.append(by_q[c["picked"]].name)
            elif c["picked"] == s.qname and c["expected"] in by_q:
                partners.append(by_q[c["expected"]].name)
        partners = list(dict.fromkeys(partners))[:3]
        siblings = [t for t in tools if t.server == tool.server][:12]
        key = cache.key("rewrite", PROMPT_VERSION, generator.name, generator.model, tool.sig(), cfg.rewrite_max_chars,
                        ",".join(partners))
        new = cache.get(key)
        if new is None:
            try:
                new = generator.rewrite_description(tool, siblings, cfg.rewrite_max_chars, partners)
            except Exception as exc:  # noqa: BLE001
                res.rewrites.append(Rewrite(s.qname, tool.description, "", False, f"generator error: {type(exc).__name__}"))
                continue
            cache.put(key, new)
        why = _valid(tool.description, new, cfg.rewrite_max_chars)
        if why:
            res.rewrites.append(Rewrite(s.qname, tool.description, new, False, f"rejected before testing: {why}"))
        else:
            proposals[s.qname] = new
            res.rewrites.append(Rewrite(s.qname, tool.description, new, False, "proposed"))
    rw = {r.qname: r for r in res.rewrites}

    def finish(slim_tools: list[Tool]) -> SlimResult:
        res.slim_tools = slim_tools
        res.removed = sorted(removed)
        res.test = _evaluate(agent, tools, slim_tools, test, base_trials, cfg, cache, "test" if heldout else "test (NOT held out)", progress)
        if not heldout:
            res.notes.append("Too few tasks to hold any out: final numbers reuse the tasks the changes were chosen on, so they are optimistic.")
        elif res.test["verdict"] == "regression":
            # Final gate: the candidate looked fine on the tasks it was tuned on but got WORSE on tasks it never saw.
            res.notes.append("The candidate failed the held-out check (accuracy dropped on tasks it was not tuned on), so NOTHING was changed. "
                             "The numbers below describe the rejected candidate.")
            res.changed = False
            res.slim_tools = list(tools)
            res.removed = []
            for r in res.rewrites:
                if r.accepted:
                    r.accepted, r.reason = False, "rejected: the full set failed the held-out check"
        return res

    if not removed and not proposals:
        res.dev = {"label": "dev", "verdict": "no_regression", "note": "nothing to change"}
        res.notes.append("No removable or rewritable tools found - the tool set already looks fine for this task mix.")
        return finish(list(tools))

    # ---- evaluate everything together on DEV ----
    full = _evaluate(agent, tools, _apply(tools, removed, proposals), dev, base_trials, cfg, cache, "dev: all changes", progress)
    res.dev = full
    if _accept(full):
        for q in proposals:
            rw[q].accepted, rw[q].reason, rw[q].dev_delta = True, "accepted with the full change set", full["delta"]
        return finish(_apply(tools, removed, proposals))

    # ---- the batch regressed or grew tokens: test changes one at a time ----
    res.notes.append("The full change set did not pass the guard on dev tasks; testing each change on its own.")
    keep: dict[str, str] = {}
    for q, new in proposals.items():
        ev = _evaluate(agent, tools, _apply(tools, set(), {q: new}), dev, base_trials, cfg, cache, f"dev: {q}")
        rw[q].dev_delta = ev["delta"]
        better = ev["delta"]["mean"] > 0 or ev["tokens_after_est"] < ev["tokens_before_est"]
        if ev["verdict"] in ("improved", "no_regression") and ev["delta"]["mean"] >= 0 and better:
            keep[q] = new
            rw[q].accepted, rw[q].reason = True, "accepted on its own"
        else:
            rw[q].reason = f"rejected: {ev['verdict']} (mean change {ev['delta']['mean']:+.3f})"
    cand_removed = removed
    combined = _evaluate(agent, tools, _apply(tools, cand_removed, keep), dev, base_trials, cfg, cache, "dev: kept changes", progress)
    if not _accept(combined):
        res.notes.append("Even the kept changes failed the guard when combined; falling back to removals only.")
        for q in keep:
            rw[q].accepted, rw[q].reason = False, "rejected: failed when combined with the others"
        keep = {}
        combined = _evaluate(agent, tools, _apply(tools, cand_removed, {}), dev, base_trials, cfg, cache, "dev: removals only", progress)
        if not _accept(combined):
            res.notes.append("Removals also failed the guard; nothing is changed.")
            removed.clear()
            combined = {"label": "dev", "verdict": "no_regression", "note": "no change kept"}
            res.dev = combined
            return finish(list(tools))
    res.dev = combined
    return finish(_apply(tools, removed, keep))
