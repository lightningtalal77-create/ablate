"""Reports: report.md and a self-contained report.html (no external assets)."""

from __future__ import annotations

import html
import json
from pathlib import Path

VERDICT_TEXT = {
    "improved": "Better (the whole 95% range is above zero)",
    "no_regression": "No regression (no significant drop, accuracy did not fall)",
    "regression": "Worse - not kept",
    "inconclusive": "Inconclusive (too few tasks)",
}
LABEL_HELP = {
    "ok": "the agent picks it when it should",
    "weak": "often not picked when it should be",
    "shadowed": "another tool usually wins its tasks",
    "unreachable": "almost never picked when it should be",
    "unused": "no task needs it - pure menu weight for this workload (check whether it also steals picks)",
    "unmeasured": "no task needs it, but it gets picked (stealing)",
    "inconclusive": "too few trials",
}


def pct(x, digits=1):
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def sgn(x):
    return "n/a" if x is None else f"{100 * x:+.1f} pts"


def _headline(s: dict) -> dict:
    slim = s["slim"]
    test = slim.get("test") or {}
    d = test.get("delta") or {}
    return {
        "acc_before": test.get("acc_before"), "acc_after": test.get("acc_after"),
        "delta": d.get("mean"), "lo": d.get("lo"), "hi": d.get("hi"),
        "verdict": test.get("verdict", "inconclusive"),
        "tok_before": test.get("tokens_before_est"), "tok_after": test.get("tokens_after_est"),
        "tok_pct": test.get("tokens_saved_pct"),
        "m_before": test.get("measured_input_tokens_before"), "m_after": test.get("measured_input_tokens_after"),
        "heldout": slim.get("heldout"),
        "changed": slim.get("changed", True),
    }


def build_markdown(s: dict) -> str:
    m, h = s["meta"], _headline(s)
    L = []
    L.append("# Ablate report")
    if m["mock"]:
        L.append("\n> **MOCK MODEL - PIPELINE CHECK ONLY.** These numbers come from an offline stand-in, not a real LLM. "
                 "Do not quote them as results.\n")
    L.append(f"Agent model: `{m['model']}` | tools: {m['n_tools']} across {m['n_servers']} server(s) | tasks: {m['n_tasks']} "
             f"({m['tasks_user']} from a task file, {m['tasks_generated']} generated) | repeats: {m['reps']} | "
             f"model calls this run: {m['model_calls_made']} (cache hits {m['cache_hits']})\n")
    if not h["changed"]:
        L.append("> **Nothing was changed.** The slimmed candidate failed the held-out check, so the original tool set is kept. "
                 "The headline below describes the REJECTED candidate.\n")
    L.append("## Headline (held-out test tasks)" if h["heldout"] else "## Headline (NOT held out - optimistic)")
    L.append(f"- Accuracy of picking the right tool: **{pct(h['acc_before'])} -> {pct(h['acc_after'])}** "
             f"(change {sgn(h['delta'])}, 95% range {sgn(h['lo'])} to {sgn(h['hi'])})")
    L.append(f"- Verdict: **{VERDICT_TEXT.get(h['verdict'], h['verdict'])}**")
    if h["tok_before"] is not None:
        L.append(f"- Tool-menu size (estimated tokens): **{h['tok_before']} -> {h['tok_after']}** ({h['tok_pct']:.1f}% saved)")
    if h["m_before"] is not None and h["m_after"] is not None:
        L.append(f"- Measured input tokens per call (provider-reported): {h['m_before']:.0f} -> {h['m_after']:.0f}")
    slim = s["slim"]
    acc = [r for r in slim["rewrites"] if r["accepted"]]
    L.append(f"- Removed {len(slim['removed'])} unused tool(s); accepted {len(acc)} of {len(slim['rewrites'])} proposed rewrites\n")
    for n in slim.get("notes", []):
        L.append(f"> {n}")
    L.append("\n## Tool findings (measured on dev tasks)")
    L.append("| Tool | Status | Own-task accuracy (95% range) | Wrongly picked | Est. tokens | Note |")
    L.append("|---|---|---|---|---|---|")
    for t in s["tools"]:
        rng = "-" if t["own_acc"] is None else f"{pct(t['own_acc'], 0)} ({pct(t['own_lo'], 0)}-{pct(t['own_hi'], 0)}) over {t['own_n']}"
        note = []
        if t["label"] in ("shadowed",) and t["top_wrong"]:
            note.append(f"mostly loses to `{t['top_wrong']}`")
        if t["steals"]:
            note.append("steals picks from " + ", ".join(f"`{v}`" for v in t["victims"]))
        L.append(f"| `{t['qname']}` | {t['label']} | {rng} | {t['steal_count']} | {t['tokens']} | {'; '.join(note)} |")
    if s["confusion"]:
        L.append("\n## Most confused pairs (tool that should win -> tool that won)")
        L.append("| Should have picked | Picked instead | Times | Share of its tasks |\n|---|---|---|---|")
        for c in s["confusion"][:10]:
            L.append(f"| `{c['expected']}` | `{c['picked']}` | {c['count']} | {pct(c['rate'], 0)} |")
    if s["ablations"]:
        L.append("\n## Ablation: what happens to everyone else if this is removed?")
        L.append("| Removed | Kind | Other tasks | Change in their accuracy (95% range) | Est. tokens saved | Reading |\n|---|---|---|---|---|---|")
        reading = {"hurts_others": "removing it HELPS the others", "neutral": "no measurable effect on others",
                   "helps_others": "others get worse without it (it contributes)", "inconclusive": "too few tasks"}
        for a in s["ablations"]:
            L.append(f"| `{a['target']}` | {a['kind']} | {a['n_tasks']} | {sgn(a['delta_mean'])} ({sgn(a['delta_lo'])} to {sgn(a['delta_hi'])}) | "
                     f"{a['tokens_saved_est']} | {reading.get(a['verdict'], a['verdict'])} |")
    if slim["rewrites"]:
        L.append("\n## Proposed rewrites (review before shipping)")
        for r in slim["rewrites"]:
            L.append(f"- `{r['qname']}` - **{'ACCEPTED' if r['accepted'] else 'not kept'}** ({r['reason']})\n"
                     f"  - before: {r['old']}\n  - after: {r['new']}")
    flagged_lint = {f["qname"] for f in s["lint"]}
    flagged_ab = {t["qname"] for t in s["tools"] if t["flagged"]}
    L.append(f"\n## Versus a static linter\nA rule-based linter flags {len(flagged_lint)} tool(s); Ablate's measurements flag {len(flagged_ab)}; "
             f"{len(flagged_lint & flagged_ab)} in common. The linter cannot see which tools the agent actually confuses or never uses.")
    L.append("\n## How to read this (limits)")
    L.append("- This measures single-turn *tool selection* with a forced tool call, not whole multi-step tasks or tool execution.\n"
             "- Tasks written from a tool's own description can flatter it. Use real user requests and a different generator model.\n"
             "- Results depend on the agent model and on your task mix; 'unused' means unused *by these tasks*.\n"
             "- Token counts are estimates (about 4 characters per token) unless marked provider-reported.\n"
             "- Changes were chosen on dev tasks; headline numbers are on held-out test tasks.")
    return "\n".join(L) + "\n"


CSS = """
body{font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#0f1419;color:#e6e9ee}
.wrap{max-width:1100px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:28px;margin:0 0 4px}h2{margin:34px 0 10px;font-size:19px;border-bottom:1px solid #2a3340;padding-bottom:6px}
.sub{color:#93a1b3;margin-bottom:18px}
.banner{background:#5b1f1f;border:1px solid #c0392b;padding:12px 14px;border-radius:8px;margin:14px 0;font-weight:600}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:16px 0}
.card{background:#171e27;border:1px solid #2a3340;border-radius:10px;padding:14px}
.card .k{color:#93a1b3;font-size:12px;text-transform:uppercase;letter-spacing:.05em}
.card .v{font-size:22px;font-weight:700;margin-top:4px}.card .s{color:#93a1b3;font-size:13px;margin-top:2px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:7px 8px;border-bottom:1px solid #222b37;text-align:left;vertical-align:top}
th{color:#93a1b3;font-weight:600}code{background:#1c2530;padding:1px 5px;border-radius:4px;font-size:13px}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:700}
.ok{background:#173a26;color:#5fe08f}.weak,.shadowed,.unreachable{background:#46361a;color:#ffc857}
.unused,.unmeasured,.inconclusive{background:#2a3340;color:#b8c4d3}.bad{background:#4a1f24;color:#ff7b86}
.bar{position:relative;height:10px;background:#222b37;border-radius:5px;min-width:120px}
.bar i{position:absolute;top:0;bottom:0;background:#3b82f6;opacity:.35;border-radius:5px}.bar b{position:absolute;top:-2px;width:3px;height:14px;background:#7cb2ff}
.good{color:#5fe08f}.warn{color:#ffc857}.old{color:#ff9aa2}.new{color:#8ff0b0}
ul.lim li{margin:4px 0;color:#c4cedb}
"""


def _bar(acc, lo, hi) -> str:
    if acc is None:
        return "-"
    return (f"<div class='bar'><i style='left:{lo*100:.0f}%;width:{max(1,(hi-lo)*100):.0f}%'></i>"
            f"<b style='left:{acc*100:.0f}%'></b></div>")


def build_html(s: dict) -> str:
    e = html.escape
    m, h, slim = s["meta"], _headline(s), s["slim"]
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>Ablate report</title><style>{CSS}</style></head><body><div class='wrap'>"]
    parts.append("<h1>Ablate report</h1>")
    parts.append(f"<div class='sub'>agent model <code>{e(str(m['model']))}</code> &middot; {m['n_tools']} tools / {m['n_servers']} server(s) "
                 f"&middot; {m['n_tasks']} tasks ({m['tasks_user']} from a task file, {m['tasks_generated']} generated) &middot; {m['reps']} repeats "
                 f"&middot; {m['model_calls_made']} model calls</div>")
    if m["mock"]:
        parts.append("<div class='banner'>MOCK MODEL &mdash; pipeline check only. These numbers come from an offline stand-in, not a real LLM. Do not quote them as results.</div>")
    vcls = {"improved": "good", "no_regression": "good", "regression": "old", "inconclusive": "warn"}.get(h["verdict"], "warn")
    title = "Held-out accuracy" if h["heldout"] else "Accuracy (NOT held out)"
    if not h["changed"]:
        parts.append("<div class='banner'>Nothing was changed: the slimmed candidate failed the held-out check, so the original tool set is kept. The numbers below describe the REJECTED candidate.</div>")
        title = "Rejected candidate (held-out)"
    parts.append("<div class='cards'>")
    parts.append(f"<div class='card'><div class='k'>{title}</div><div class='v'>{pct(h['acc_before'])} &rarr; {pct(h['acc_after'])}</div>"
                 f"<div class='s'>change {sgn(h['delta'])} (95%: {sgn(h['lo'])} to {sgn(h['hi'])})</div></div>")
    parts.append(f"<div class='card'><div class='k'>Verdict</div><div class='v {vcls}'>{e(h['verdict'].replace('_',' '))}</div>"
                 f"<div class='s'>{e(VERDICT_TEXT.get(h['verdict'], ''))}</div></div>")
    if h["tok_before"] is not None:
        extra = ""
        if h["m_before"] is not None and h["m_after"] is not None:
            extra = f" Provider-reported: {h['m_before']:.0f} &rarr; {h['m_after']:.0f} input tokens/call."
        parts.append(f"<div class='card'><div class='k'>Tool-menu tokens (est.)</div><div class='v'>{h['tok_before']} &rarr; {h['tok_after']}</div>"
                     f"<div class='s'>{h['tok_pct']:.1f}% saved.{extra}</div></div>")
    acc = [r for r in slim["rewrites"] if r["accepted"]]
    parts.append(f"<div class='card'><div class='k'>Changes kept</div><div class='v'>{len(slim['removed'])} removed, {len(acc)} rewritten</div>"
                 f"<div class='s'>{len(slim['rewrites'])} rewrites proposed; the rest failed the guard</div></div></div>")
    for n in slim.get("notes", []):
        parts.append(f"<div class='sub'>&#9432; {e(n)}</div>")

    parts.append("<h2>Tool findings <span class='sub'>(measured on dev tasks)</span></h2><table><tr><th>Tool</th><th>Status</th><th>Own-task accuracy</th><th></th><th>Wrongly picked</th><th>Est. tokens</th><th>Note</th></tr>")
    for t in s["tools"]:
        cls = t["label"] if t["label"] in ("ok", "weak", "shadowed", "unreachable", "unused", "unmeasured", "inconclusive") else "unused"
        rng = "-" if t["own_acc"] is None else f"{pct(t['own_acc'], 0)} <span class='sub'>({pct(t['own_lo'],0)}&ndash;{pct(t['own_hi'],0)}, n={t['own_n']})</span>"
        note = []
        if t["label"] == "shadowed" and t["top_wrong"]:
            note.append(f"mostly loses to <code>{e(t['top_wrong'])}</code>")
        if t["steals"]:
            note.append("steals picks from " + ", ".join(f"<code>{e(v)}</code>" for v in t["victims"]))
        help_txt = e(LABEL_HELP.get(t["label"], ""))
        parts.append(f"<tr><td><code>{e(t['qname'])}</code></td><td><span class='badge {cls}' title='{help_txt}'>{e(t['label'])}</span></td>"
                     f"<td>{rng}</td><td style='width:150px'>{_bar(t['own_acc'], t['own_lo'] or 0, t['own_hi'] or 0)}</td>"
                     f"<td>{t['steal_count']}</td><td>{t['tokens']}</td><td>{'; '.join(note)}</td></tr>")
    parts.append("</table>")
    if s["confusion"]:
        parts.append("<h2>Most confused pairs</h2><table><tr><th>Should have picked</th><th>Picked instead</th><th>Times</th><th>Share of its tasks</th></tr>")
        for c in s["confusion"][:10]:
            parts.append(f"<tr><td><code>{e(c['expected'])}</code></td><td><code>{e(c['picked'])}</code></td><td>{c['count']}</td><td>{pct(c['rate'],0)}</td></tr>")
        parts.append("</table>")
    if s["ablations"]:
        parts.append("<h2>Ablation: remove it, re-measure everyone else</h2><table><tr><th>Removed</th><th>Kind</th><th>Other tasks</th><th>Change in their accuracy</th><th>Est. tokens saved</th><th>Reading</th></tr>")
        reading = {"hurts_others": "<span class='good'>removing it helps the others</span>", "neutral": "no measurable effect on others",
                   "helps_others": "<span class='warn'>others get worse without it (it contributes)</span>", "inconclusive": "too few tasks"}
        for a in s["ablations"]:
            parts.append(f"<tr><td><code>{e(a['target'])}</code></td><td>{a['kind']}</td><td>{a['n_tasks']}</td>"
                         f"<td>{sgn(a['delta_mean'])} <span class='sub'>({sgn(a['delta_lo'])} to {sgn(a['delta_hi'])})</span></td>"
                         f"<td>{a['tokens_saved_est']}</td><td>{reading.get(a['verdict'], e(a['verdict']))}</td></tr>")
        parts.append("</table>")
    if slim["rewrites"]:
        parts.append("<h2>Proposed rewrites <span class='sub'>(review before shipping)</span></h2><table><tr><th>Tool</th><th>Result</th><th>Before &rarr; after</th></tr>")
        for r in slim["rewrites"]:
            ok = "<span class='badge ok'>kept</span>" if r["accepted"] else "<span class='badge unused'>not kept</span>"
            parts.append(f"<tr><td><code>{e(r['qname'])}</code></td><td>{ok}<div class='sub'>{e(r['reason'])}</div></td>"
                         f"<td><div class='old'>&minus; {e(r['old'])}</div><div class='new'>+ {e(r['new'])}</div></td></tr>")
        parts.append("</table>")
    fl = {f["qname"] for f in s["lint"]}
    fa = {t["qname"] for t in s["tools"] if t["flagged"]}
    parts.append(f"<h2>Versus a static linter</h2><p>A rule-based linter flags <b>{len(fl)}</b> tool(s); Ablate's measurements flag <b>{len(fa)}</b>; "
                 f"<b>{len(fl & fa)}</b> in common. A linter cannot see which tools the agent actually confuses or never uses.</p>")
    parts.append("<h2>How to read this</h2><ul class='lim'><li>Measures single-turn tool <i>selection</i> with a forced tool call - not whole multi-step tasks or tool execution.</li>"
                 "<li>Tasks written from a tool's own description can flatter it; use real user requests and a different generator model.</li>"
                 "<li>Results depend on the agent model and your task mix; &ldquo;unused&rdquo; means unused <i>by these tasks</i>.</li>"
                 "<li>Token counts are estimates (~4 characters per token) unless marked provider-reported.</li>"
                 "<li>Changes were chosen on dev tasks; the headline numbers are on held-out test tasks.</li></ul>")
    parts.append("</div></body></html>")
    return "".join(parts)


def write_reports(summary: dict, out: Path) -> None:
    out = Path(out)
    (out / "report.md").write_text(build_markdown(summary), encoding="utf-8")
    (out / "report.html").write_text(build_html(summary), encoding="utf-8")


def regenerate(run_dir: str | Path) -> None:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    write_reports(summary, run_dir)
