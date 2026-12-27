"""Turn baseline trials into per-tool findings: ok / weak / shadowed / unreachable / unused."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .config import Guard
from .core import Task, Tool, Trial
from .stats import wilson

#  ok            - the agent picks it when it should
#  weak          - the agent often fails to pick it when it should (no single culprit)
#  shadowed      - when it should be picked, ONE other tool usually wins instead
#  unreachable   - the agent almost never picks it when it should
#  unused        - no task needs it: pure menu weight for this workload (check the stealing flag too)
#  inconclusive  - too few trials to say
PROBLEM_LABELS = ("weak", "shadowed", "unreachable")


@dataclass
class ToolStat:
    qname: str
    server: str
    name: str
    tokens: int
    own_n: int = 0
    own_ok: int = 0
    own_acc: float | None = None
    own_lo: float | None = None
    own_hi: float | None = None
    picks_total: int = 0
    steal_count: int = 0
    steal_rate: float = 0.0
    top_wrong: str | None = None
    top_wrong_share: float = 0.0
    victims: list[str] = field(default_factory=list)  # whose tasks this tool steals
    label: str = "inconclusive"
    steals: bool = False

    @property
    def flagged(self) -> bool:
        """Anything Ablate would tell you to look at."""
        return self.label in PROBLEM_LABELS or self.label == "unused" or self.steals

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["flagged"] = self.flagged
        return d


def analyze(tools: list[Tool], tasks: list[Task], trials: list[Trial], guard: Guard,
            covered: set[str] | None = None) -> tuple[list[ToolStat], list[dict]]:
    """`covered` = tools that ANY task (dev or test) expects. A tool is only 'unused' if nothing covers it."""
    covered = covered if covered is not None else {e for t in tasks for e in t.expected}
    by_task = {t.id: t for t in tasks}
    stats = {t.qname: ToolStat(t.qname, t.server, t.name, t.tokens()) for t in tools}
    trials_with_expected: Counter = Counter()  # trials whose task lists the tool as acceptable
    total_trials = 0
    own_misses: dict[str, Counter] = defaultdict(Counter)
    steal_victims: dict[str, Counter] = defaultdict(Counter)
    confusion: Counter = Counter()
    primary_trials: Counter = Counter()

    for tr in trials:
        if tr.error or tr.task_id not in by_task:
            continue
        task = by_task[tr.task_id]
        total_trials += 1
        primary = task.expected[0]
        for e in task.expected:
            trials_with_expected[e] += 1
        if primary in stats:
            s = stats[primary]
            s.own_n += 1
            primary_trials[primary] += 1
            if tr.correct:
                s.own_ok += 1
            else:
                own_misses[primary][tr.picked or "(no tool)"] += 1
        if tr.picked in stats:
            stats[tr.picked].picks_total += 1
            if not tr.correct:
                stats[tr.picked].steal_count += 1
                steal_victims[tr.picked][primary] += 1
        if not tr.correct:
            confusion[(primary, tr.picked or "(no tool)")] += 1

    overall = (sum(1 for tr in trials if not tr.error and tr.task_id in by_task and tr.correct) / total_trials) if total_trials else 0.0
    for q, s in stats.items():
        non_own = max(1, total_trials - trials_with_expected[q])
        s.steal_rate = s.steal_count / non_own
        s.steals = s.steal_rate >= guard.steal_rate and s.steal_count >= guard.steal_min
        s.victims = [v for v, _ in steal_victims[q].most_common(3)]
        if s.own_n:
            s.own_acc = s.own_ok / s.own_n
            s.own_lo, s.own_hi = wilson(s.own_ok, s.own_n)
            misses = own_misses[q]
            if misses:
                top, cnt = misses.most_common(1)[0]
                s.top_wrong = top
                s.top_wrong_share = cnt / sum(misses.values())
        if s.own_n == 0:
            if q in covered:
                s.label = "inconclusive"  # a task needs it, but none of the trials we analysed did
            else:
                # No task needs it. Pure menu weight for this workload - and if it also gets picked, it can only be stealing.
                s.label = "unused"
        elif s.own_n < guard.min_trials:
            s.label = "inconclusive"
        elif s.own_hi is not None and s.own_hi < guard.unreachable_below and s.own_hi < overall:
            s.label = "shadowed" if (s.top_wrong and s.top_wrong != "(no tool)" and s.top_wrong_share >= guard.shadow_share) else "unreachable"
        elif s.own_acc is not None and s.own_acc < guard.weak_below and (s.own_hi or 0) < overall:
            # weak only if statistically worse than the agent's typical accuracy, so a generally weak agent
            # does not make every tool look broken
            s.label = "shadowed" if (s.top_wrong and s.top_wrong != "(no tool)" and s.top_wrong_share >= guard.shadow_share) else "weak"
        else:
            s.label = "ok"

    conf = [
        {"expected": e, "picked": p, "count": c, "rate": c / max(1, primary_trials[e])}
        for (e, p), c in confusion.most_common()
        if c >= 2
    ]
    ordered = sorted(stats.values(), key=lambda x: (not x.flagged, x.label == "ok", x.qname))
    return ordered, conf
