"""Core data types shared by every part of Ablate."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any


def estimate_tokens(text: str) -> int:
    """Cheap, deterministic token estimate (about 4 characters per token).

    This is an ESTIMATE. When a provider reports real input-token usage, the
    report shows the measured number next to it.
    """
    return int(math.ceil(len(text) / 4.0))


_NAME_OK = re.compile(r"[^a-zA-Z0-9_-]")


def sanitize_name(name: str) -> str:
    return _NAME_OK.sub("_", name)[:64] or "tool"


@dataclass(frozen=True)
class Tool:
    """One tool as an agent sees it: server, name, description, JSON schema."""

    server: str
    name: str
    description: str
    input_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})

    @property
    def qname(self) -> str:
        return f"{self.server}.{self.name}"

    def with_description(self, description: str) -> "Tool":
        return replace(self, description=description)

    def schema_for_model(self) -> dict:
        s = self.input_schema or {}
        if s.get("type") != "object":
            return {"type": "object", "properties": {}}
        return s

    def menu_text(self) -> str:
        """The text this tool adds to an agent's tool menu (for token estimates)."""
        return json.dumps(
            {"name": self.name, "description": self.description, "schema": self.schema_for_model()},
            sort_keys=True,
        )

    def tokens(self) -> int:
        return estimate_tokens(self.menu_text())

    def sig(self) -> str:
        return hashlib.sha1(self.menu_text().encode("utf-8") + self.server.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "server": self.server,
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }

    @staticmethod
    def from_dict(d: dict, server: str | None = None) -> "Tool":
        return Tool(
            server=server or d.get("server", "default"),
            name=d["name"],
            description=d.get("description") or "",
            input_schema=d.get("inputSchema") or d.get("input_schema") or {"type": "object", "properties": {}},
        )


def menu_names(tools: list[Tool]) -> dict[str, str]:
    """Map qname -> unique name exposed to the model (<= 64 chars, [a-zA-Z0-9_-])."""
    used: set[str] = set()
    out: dict[str, str] = {}
    for t in tools:
        base = sanitize_name(f"{t.server}__{t.name}")
        cand = base
        if cand in used:
            suffix = hashlib.sha1(t.qname.encode()).hexdigest()[:6]
            cand = f"{base[:57]}_{suffix}"
        used.add(cand)
        out[t.qname] = cand
    return out


def menu_tokens(tools: list[Tool]) -> int:
    return sum(t.tokens() for t in tools)


def tools_signature(tools: list[Tool]) -> str:
    h = hashlib.sha1()
    for s in sorted(t.sig() for t in tools):
        h.update(s.encode())
    return h.hexdigest()[:16]


@dataclass
class Task:
    """A user request plus which tool(s) would be an acceptable choice."""

    id: str
    text: str
    expected: list[str]  # qualified names "server.tool"
    source: str = "user"  # user | generated

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "expected": self.expected, "source": self.source}

    @staticmethod
    def from_dict(d: dict) -> "Task":
        exp = d.get("expected")
        if isinstance(exp, str):
            exp = [exp]
        if not exp:
            raise ValueError(f"task {d.get('id') or d.get('text')!r} has no 'expected' tool")
        tid = d.get("id") or hashlib.sha1(d["text"].encode()).hexdigest()[:10]
        return Task(id=str(tid), text=d["text"], expected=list(exp), source=d.get("source", "user"))


@dataclass
class Trial:
    task_id: str
    rep: int
    picked: str | None  # qname, or None if the model picked nothing/unknown
    correct: bool
    input_tokens: int | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Choice:
    """What a provider returns for one forced tool choice."""

    api_name: str | None
    args: dict = field(default_factory=dict)
    input_tokens: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"api_name": self.api_name, "args": self.args, "input_tokens": self.input_tokens, "error": self.error}

    @staticmethod
    def from_dict(d: dict) -> "Choice":
        return Choice(d.get("api_name"), d.get("args") or {}, d.get("input_tokens"), d.get("error"))
