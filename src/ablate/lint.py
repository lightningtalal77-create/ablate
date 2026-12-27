"""A simple STATIC lint pass - the baseline Ablate is compared against.

This is our own small re-implementation of the kind of rule-based checks that
description linters do (length, missing parameter docs, near-duplicate text).
It never calls a model, so it cannot see what an agent actually does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .core import Tool


@dataclass
class Finding:
    qname: str
    rule: str
    detail: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def lint(tools: list[Tool], min_desc_chars: int = 25, max_desc_chars: int = 700, twin_jaccard: float = 0.6) -> list[Finding]:
    out: list[Finding] = []
    for t in tools:
        d = (t.description or "").strip()
        if len(d) < min_desc_chars:
            out.append(Finding(t.qname, "short_description", f"{len(d)} characters"))
        elif _words(d) <= _words(t.name.replace("_", " ")):
            out.append(Finding(t.qname, "restates_name", "description adds no words beyond the name"))
        if len(d) > max_desc_chars:
            out.append(Finding(t.qname, "long_description", f"{len(d)} characters"))
        props = (t.schema_for_model().get("properties") or {})
        if props:
            missing = [k for k, v in props.items() if not (isinstance(v, dict) and v.get("description"))]
            if len(missing) > len(props) / 2:
                out.append(Finding(t.qname, "undocumented_parameters", f"{len(missing)}/{len(props)} parameters have no description"))
    seen: dict[str, str] = {}
    for t in tools:
        if t.name in seen:
            out.append(Finding(t.qname, "duplicate_name", f"same name as {seen[t.name]}"))
        seen[t.name] = t.qname
    ws = {t.qname: _words(t.description) for t in tools}
    names = list(ws)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            wa, wb = ws[a], ws[b]
            if not wa or not wb:
                continue
            j = len(wa & wb) / len(wa | wb)
            if j >= twin_jaccard:
                out.append(Finding(a, "near_duplicate_description", f"{j:.2f} word overlap with {b}"))
                out.append(Finding(b, "near_duplicate_description", f"{j:.2f} word overlap with {a}"))
    return out


def flagged_tools(findings: list[Finding]) -> set[str]:
    return {f.qname for f in findings}
