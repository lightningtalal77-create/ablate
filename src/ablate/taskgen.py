"""Task files: load your own, or generate realistic requests per tool with a (different) model."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .core import Task, Tool
from .providers import Provider


def load_tasks(path: str | Path) -> list[Task]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["tasks"] if isinstance(data, dict) and "tasks" in data else data
    tasks = [Task.from_dict(d) for d in items]
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("task ids must be unique")
    return tasks


def save_tasks(tasks: list[Task], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"tasks": [t.to_dict() for t in tasks]}, indent=2), encoding="utf-8")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def generate_tasks(generator: Provider, tools: list[Tool], per_tool: int = 4, skip: set[str] | None = None) -> list[Task]:
    """Write `per_tool` requests for each tool. Tools in `skip` get none (use that to model a real
    workload where some tools are never needed).

    Honest caveat: tasks written from a tool's own description tend to be easy for that description.
    Use a DIFFERENT model than the agent, add real tasks of your own, and see docs/HOW_IT_WORKS.md.
    """
    skip = skip or set()
    tasks: list[Task] = []
    seen: set[str] = set()
    for tool in tools:
        if tool.qname in skip:
            continue
        siblings = [t for t in tools if t.server == tool.server] + [t for t in tools if t.server != tool.server][:6]
        texts = generator.generate_tasks(tool, siblings, per_tool + 2)
        n = 0
        for text in texts:
            key = _norm(text)
            if not key or key in seen or tool.name.lower() in text.lower():
                continue
            seen.add(key)
            tid = hashlib.sha1(f"{tool.qname}|{text}".encode()).hexdigest()[:10]
            tasks.append(Task(id=tid, text=text, expected=[tool.qname], source="generated"))
            n += 1
            if n >= per_tool:
                break
    return tasks
