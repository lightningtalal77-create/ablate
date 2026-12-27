"""Find real MCP servers in the Wellknown index (https://wellknown.network).

NOTE: written from Wellknown's public docs (GET /api/v1/search?q=...; hits carry `handle`,
`status`, `primaryEndpointUrl`). The exact response envelope was not verifiable offline, so
parsing is tolerant and `--raw` shows what the API really returned. Reading needs no key
(30 requests/min per IP when anonymous).
"""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import yaml

API = "https://wellknown.network/api/v1"


def _hits(data) -> list[dict]:
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    if isinstance(data, dict):
        for key in ("results", "hits", "agents", "items", "data"):
            if isinstance(data.get(key), list):
                return [d for d in data[key] if isinstance(d, dict)]
    return []


def search(query: str, limit: int = 8, timeout: float = 30.0, client: httpx.Client | None = None) -> tuple[list[dict], object]:
    c = client or httpx.Client(timeout=timeout, headers={"User-Agent": "ablate/0.1"})
    r = c.get(f"{API}/search", params={"q": query, "limit": limit})
    r.raise_for_status()
    raw = r.json()
    out = []
    for h in _hits(raw):
        out.append({
            "handle": h.get("handle") or h.get("id") or h.get("name"),
            "name": h.get("name") or h.get("handle"),
            "status": h.get("status"),
            "endpoint": h.get("primaryEndpointUrl") or h.get("endpoint") or h.get("url"),
            "description": (h.get("description") or "")[:140],
        })
    return out, raw


def server_name(handle: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", (handle or "server").lower()).strip("_")[:30] or "server"


def add_to_config(config_path: str | Path, hits: list[dict]) -> list[str]:
    """Append hits that have an http(s) endpoint to the config's servers list."""
    p = Path(config_path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    servers = cfg.setdefault("servers", [])
    have = {s.get("name") for s in servers}
    added = []
    for h in hits:
        ep = h.get("endpoint") or ""
        if not ep.startswith("http"):
            continue
        name = server_name(h["handle"])
        if name in have:
            continue
        servers.append({"name": name, "url": ep})
        have.add(name)
        added.append(name)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return added
