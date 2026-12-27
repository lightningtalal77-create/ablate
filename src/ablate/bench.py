"""Planted-flaw benchmark: a synthetic tool suite with KNOWN defects and decoys.

Why: a tool that says "this description is bad" is only believable if it finds defects we
planted on purpose, ignores tools that are fine, and beats a plain static linter at it.
All 20 'needed' tools have 3 fixed tasks each (60 total), written by the AI assistant that built Ablate. Six heavy 'legacy_admin'
tools are never needed (menu bloat). Ground truth is in truth.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import Config, Guard, ModelSpec, ServerSpec
from .core import Task, Tool
from .lint import flagged_tools, lint
from .pipeline import run_pipeline
from .providers import make_provider


def _t(server, name, desc, props=None, described=True):
    props = props or {}
    schema = {"type": "object", "properties": {
        k: ({"type": "string", "description": v} if described else {"type": "string"}) for k, v in props.items()},
        "required": list(props)[:1]}
    return Tool(server, name, desc, schema)


def _heavy(server, name, desc):
    long = ("Identifier of the regional shard group this operation applies to. Must match an entry in the cluster "
            "topology registry maintained by the platform operations team and is validated before execution.")
    props = {f"target_{i}": {"type": "string", "description": long} for i in range(8)}
    return Tool(server, name, desc, {"type": "object", "properties": props, "required": ["target_0"]})


def build_suite() -> tuple[list[Tool], list[Task], dict[str, str]]:
    tools = [
        # calendar
        _t("calendar", "create_event", "Create a new calendar event with a title, date, start time and duration. Use when the user wants to schedule or book a meeting, appointment or reminder.", {"title": "Event title", "date": "Date of the event", "start_time": "Start time", "duration_minutes": "Length in minutes"}),
        _t("calendar", "list_events", "List the user's upcoming calendar events for a given day or date range.", {"start_date": "First day to list", "end_date": "Last day to list"}),
        _t("calendar", "delete_event", "Cancel and remove an existing calendar event by its id or title.", {"event": "Event id or title"}),
        _t("calendar", "find_free_slot", "Find an open time slot in the user's calendar that fits a given duration, so a meeting can be scheduled.", {"duration_minutes": "Needed length", "earliest_date": "Earliest acceptable day"}),
        # files
        _t("files", "read_file", "Read and return the full text contents of a file at a given path.", {"path": "File path"}),
        _t("files", "write_file", "Create or overwrite a file at a given path with the provided text content.", {"path": "File path", "content": "Text to write"}),
        _t("files", "list_directory", "List the files and folders inside a directory.", {"path": "Directory path"}),
        _t("files", "search_files", "Search file names and contents for a keyword and return matching file paths.", {"filename_pattern": "Part of a file name"}),
        _t("files", "find_documents", "Find files by searching names and contents for a keyword and list the matching paths.", {"text_query": "Text to look for inside documents"}),
        # weather
        _t("weather", "get_current_weather", "Get the current weather conditions (temperature, wind, sky) for a city.", {"city": "City name"}),
        _t("weather", "get_forecast", "Get the multi-day weather forecast for a city, including daily highs, lows and rain chance.", {"city": "City name", "days": "Number of days"}),
        _t("weather", "get_air_quality", "Gets data.", {"city": "City"}, described=False),
        # finance
        _t("finance", "convert_currency", "Convert an amount of money from one currency to another using today's exchange rate.", {"amount": "Amount", "from_currency": "Source currency", "to_currency": "Target currency"}),
        _t("finance", "get_stock_quote", "Get the latest share price and daily change for a stock ticker symbol.", {"ticker": "Ticker symbol"}),
        _t("finance", "calculate_loan_payment", "Calculate the monthly payment for a loan given the principal, annual interest rate and term in years.", {"principal": "Loan amount", "annual_rate": "Interest rate in percent", "years": "Term in years"}),
        # email
        _t("email", "send_email", "Send an email to a recipient with a subject and body.", {"to": "Recipient address", "subject": "Subject line", "body": "Message text"}),
        _t("email", "search_inbox", "Send a message to a contact.", {"query": "Search text"}),  # planted: misleading
        _t("email", "draft_reply", "Write a draft reply to an existing email thread without sending it.", {"thread": "Thread or sender", "instructions": "What the reply should say"}),
        # notes
        _t("notes", "add_note", "Save a short note.", {"text": "Note text"}),  # decoy: short but fine
        _t("notes", "search_notes", "Find saved notes by keyword.", {"query": "Keyword"}),
        # legacy admin: never needed, heavy schemas (menu bloat)
        _heavy("legacy_admin", "rotate_audit_keys", "Rotate the cryptographic audit signing keys for the specified shard groups and publish the new key fingerprints to the compliance registry."),
        _heavy("legacy_admin", "purge_cache_region", "Purge all cached objects in a regional cache tier according to the retention policy defined by the platform operations team."),
        _heavy("legacy_admin", "reindex_shard", "Rebuild the search index for a shard group, blocking writes until the index is consistent with the primary datastore."),
        _heavy("legacy_admin", "export_billing_ledger", "Export the full billing ledger for the selected shard groups to the archival store in the legacy accounting format."),
        _heavy("legacy_admin", "rebalance_partitions", "Rebalance data partitions across the selected shard groups using the cluster's capacity model and migration windows."),
        _heavy("legacy_admin", "sync_ldap_directory", "Synchronise the internal LDAP directory with the identity provider for the selected shard groups."),
    ]
    T = {
        "calendar.create_event": ["Book a team sync next Tuesday at 3pm for 30 minutes", "Put dentist appointment on my calendar for March 4th at 9am", "Schedule a meeting called Sprint Planning on Friday 10:00, one hour"],
        "calendar.list_events": ["What's on my calendar tomorrow?", "Show me all my meetings for next week", "Do I have anything scheduled on the 15th?"],
        "calendar.delete_event": ["Cancel my 2pm meeting with Sara", "Remove the dentist appointment from my calendar", "Delete the event called Sprint Planning"],
        "calendar.find_free_slot": ["When am I free for a 45 minute call this week?", "Find me an open hour on Thursday afternoon", "Find a gap in my schedule long enough for a one hour workshop"],
        "files.read_file": ["Open /home/me/notes/todo.txt and show me what it says", "Read the contents of config/settings.yaml", "What does the file README.md contain?"],
        "files.write_file": ["Save the text 'meeting at 5' into /tmp/reminder.txt", "Create a file called draft.md with the following content: Hello team", "Overwrite output/report.txt with this summary"],
        "files.list_directory": ["What files are in the Downloads folder?", "List everything inside /var/log", "Show me the contents of my project directory"],
        "files.search_files": ["Find the file named quarterly_budget", "Which file is called invoice_2024?", "Locate any file with 'logo' in its filename"],
        "files.find_documents": ["Which documents mention the word refund?", "Find files that contain the phrase 'confidential'", "Search inside my documents for the text 'project phoenix'"],
        "weather.get_current_weather": ["What's the weather like in Karachi right now?", "Is it raining in London at the moment?", "How hot is it in Dubai today?"],
        "weather.get_forecast": ["Will it rain in Lahore this weekend?", "Give me the 5 day forecast for Toronto", "What will the weather be like in Paris next week?"],
        "weather.get_air_quality": ["How bad is the air pollution in Delhi today?", "What's the AQI in Lahore right now?", "Is the air quality safe for a run in Beijing?"],
        "finance.convert_currency": ["How much is 250 US dollars in Pakistani rupees?", "Convert 1000 euros to yen", "What's 50 pounds in Canadian dollars at today's rate?"],
        "finance.get_stock_quote": ["What's Apple trading at right now?", "Give me the latest price of NVDA", "How much is Tesla stock up today?"],
        "finance.calculate_loan_payment": ["What would my monthly payment be on a 20000 loan at 6% over 5 years?", "Calculate the monthly cost of borrowing 300000 for 30 years at 4.5%", "If I borrow 8000 at 9% for 2 years, what do I pay each month?"],
        "email.send_email": ["Email John that the report is ready, subject 'Report'", "Send a message to hr@company.com saying I'll be late tomorrow", "Write to my landlord at rent@homes.com telling him the heater is broken and send it"],
        "email.search_inbox": ["Find the email from my bank about the statement", "Search my inbox for messages about the flight booking", "Look through my emails for anything from Amazon this week"],
        "email.draft_reply": ["Draft a reply to Maria's last email thanking her but don't send it", "Write a response to the invoice thread, I'll review it before sending", "Prepare a polite reply declining the meeting invitation, just a draft"],
        "notes.add_note": ["Note to self: buy milk and eggs", "Remember that the wifi password is on the fridge", "Jot down: call the plumber on Monday"],
        "notes.search_notes": ["What did I write down about the wifi password?", "Find my notes mentioning the plumber", "Look up my saved note about groceries"],
    }
    tasks = []
    for q, texts in T.items():
        for i, text in enumerate(texts, 1):
            tasks.append(Task(id=f"{q.replace('.', '-')}-{i}", text=text, expected=[q], source="user"))
    truth = {t.qname: "clean" for t in tools}
    truth.update({"files.search_files": "twin", "files.find_documents": "twin", "weather.get_air_quality": "vague",
                  "email.search_inbox": "misleading", "notes.add_note": "decoy_short"})
    for t in tools:
        if t.server == "legacy_admin":
            truth[t.qname] = "bloat"
    return tools, tasks, truth


def write_suite(directory: str | Path) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    tools, tasks, truth = build_suite()
    for server in sorted({t.server for t in tools}):
        (d / f"{server}.json").write_text(json.dumps({"tools": [t.to_dict() for t in tools if t.server == server]}, indent=2), encoding="utf-8")
    (d / "tasks.json").write_text(json.dumps({"tasks": [t.to_dict() for t in tasks]}, indent=2), encoding="utf-8")
    (d / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return d


def bench_config(directory: str | Path, model: ModelSpec, generator: ModelSpec | None = None, reps: int = 6, workers: int = 8) -> Config:
    d = Path(directory)
    servers = [ServerSpec(name=p.stem, manifest=p.name) for p in sorted(d.glob("*.json")) if p.stem not in ("tasks", "truth")]
    return Config(servers=servers, model=model, generator=generator or model, tasks_file="tasks.json", out_dir="runs",
                  cache_path="runs/cache.sqlite", reps=reps, workers=workers, base_dir=str(d), guard=Guard())


def score(summary: dict, truth: dict[str, str], findings=None) -> dict:
    """Compare what Ablate (and a static linter) flagged against the planted truth."""
    by_t = {t["qname"]: t for t in summary["tools"]}
    lint_flag = flagged_tools(findings) if findings is not None else {f["qname"] for f in summary["lint"]}
    planted = [q for q, k in truth.items() if k in ("twin", "vague", "misleading")]
    bloat = [q for q, k in truth.items() if k == "bloat"]
    fine = [q for q, k in truth.items() if k in ("clean", "decoy_short")]
    ab_flag = {q for q, t in by_t.items() if t["flagged"]}

    def rec(items, flagged):
        return (len([q for q in items if q in flagged]) / len(items)) if items else None

    per_type = {}
    for kind in ("twin", "vague", "misleading"):
        items = [q for q, k in truth.items() if k == kind]
        per_type[kind] = {"tools": items, "ablate_recall": rec(items, ab_flag), "lint_recall": rec(items, lint_flag)}
    unused = {q for q, t in by_t.items() if t["label"] == "unused"}
    return {
        "planted_defect_recall": {"ablate": rec(planted, ab_flag), "static_lint": rec(planted, lint_flag)},
        "per_defect_type": per_type,
        "bloat_tools_found": {"ablate": rec(bloat, unused), "static_lint": rec(bloat, lint_flag)},
        "false_positives_on_fine_tools": {
            "ablate": sorted(q for q in fine if q in ab_flag), "static_lint": sorted(q for q in fine if q in lint_flag),
            "n_fine_tools": len(fine),
        },
        "tool_detail": {q: {"truth": truth[q], "ablate_label": by_t[q]["label"] if q in by_t else None,
                            "ablate_flagged": q in ab_flag, "lint_flagged": q in lint_flag} for q in truth},
    }


def run_bench(directory: str | Path, model: ModelSpec, generator: ModelSpec | None = None, reps: int = 6,
              workers: int = 8, progress=print, name: str = "bench") -> dict:
    d = write_suite(directory)
    cfg = bench_config(d, model, generator, reps, workers)
    truth = json.loads((d / "truth.json").read_text(encoding="utf-8"))
    summary = run_pipeline(cfg, make_provider(model), make_provider(cfg.generator), run_name=name, progress=progress)
    result = {"meta": summary["meta"], "score": score(summary, truth), "slim": summary["slim"].get("test"), "out_dir": summary["out_dir"]}
    out = Path(summary["out_dir"])
    (out / "bench_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "bench_report.md").write_text(bench_markdown(result), encoding="utf-8")
    return result


def _p(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def bench_markdown(r: dict) -> str:
    s, m = r["score"], r["meta"]
    L = ["# Ablate planted-flaw benchmark"]
    if m["mock"]:
        L.append("\n> **MOCK MODEL - pipeline check only; not a real result.**\n")
    L.append(f"Agent model: `{m['model']}` | 26 tools (20 needed, 6 never needed) | 60 fixed tasks (AI-written, not from real users) | {m['reps']} repeats\n")
    L.append("| | Ablate (measured) | Static linter |\n|---|---|---|")
    L.append(f"| Planted defects found (twins, vague, misleading) | {_p(s['planted_defect_recall']['ablate'])} | {_p(s['planted_defect_recall']['static_lint'])} |")
    L.append(f"| Never-needed bloat tools found | {_p(s['bloat_tools_found']['ablate'])} | {_p(s['bloat_tools_found']['static_lint'])} |")
    fp = s["false_positives_on_fine_tools"]
    L.append(f"| False alarms on fine tools (of {fp['n_fine_tools']}) | {len(fp['ablate'])} | {len(fp['static_lint'])} |")
    L.append("\n## Per defect type (recall)")
    for k, v in s["per_defect_type"].items():
        L.append(f"- **{k}** ({', '.join(v['tools'])}): Ablate {_p(v['ablate_recall'])}, linter {_p(v['lint_recall'])}")
    L.append(f"\nFalse alarms - Ablate: {fp['ablate'] or 'none'}; linter: {fp['static_lint'] or 'none'}")
    t = r.get("slim") or {}
    if t:
        d = t.get("delta") or {}
        L.append(f"\n## After slimming (held-out tasks)\nAccuracy {_p(t.get('acc_before'))} -> {_p(t.get('acc_after'))} "
                 f"(verdict: {t.get('verdict')}); menu tokens (est.) {t.get('tokens_before_est')} -> {t.get('tokens_after_est')} "
                 f"({t.get('tokens_saved_pct', 0):.1f}% saved).")
    L.append("\nNote: a planted defect that a given model happens to handle fine is correctly NOT flagged by a measurement-based tool; "
             "a static linter flags it regardless. That is the point of measuring.")
    return "\n".join(L) + "\n"
