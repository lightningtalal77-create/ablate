"""Slim gateway: an MCP server that serves the slimmed tool list and forwards calls upstream.

Point your agent at `ablate proxy` instead of the original servers and it sees only the
tools (and rewritten descriptions) that passed the regression guard. Tool calls are
forwarded unchanged to the real servers.
"""

from __future__ import annotations

from contextlib import AsyncExitStack

import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from .config import ServerSpec
from .core import Tool
from .loader import open_session


def exposed_names(tools: list[Tool]) -> dict[str, Tool]:
    """Keep original tool names where unique; prefix with the server name only on collisions."""
    counts: dict[str, int] = {}
    for t in tools:
        counts[t.name] = counts.get(t.name, 0) + 1
    out: dict[str, Tool] = {}
    for t in tools:
        out[t.name if counts[t.name] == 1 else f"{t.server}__{t.name}"] = t
    return out


def build_gateway(sessions: dict, tools: list[Tool]) -> Server:
    by_name = exposed_names(tools)
    server = Server("ablate-gateway")

    @server.list_tools()
    async def _list() -> list[types.Tool]:
        return [
            types.Tool(name=n, description=t.description or None, inputSchema=t.schema_for_model())
            for n, t in by_name.items()
        ]

    @server.call_tool()
    async def _call(name: str, arguments: dict | None):
        t = by_name.get(name)
        if t is None:
            raise ValueError(f"unknown tool {name!r}")
        res = await sessions[t.server].call_tool(t.name, arguments or {})
        if getattr(res, "isError", False):
            text = " ".join(getattr(c, "text", "") for c in res.content) or "upstream tool error"
            raise RuntimeError(text)
        return list(res.content)

    return server


async def serve_stdio(specs: list[ServerSpec], tools: list[Tool]) -> None:
    needed = {t.server for t in tools}
    async with AsyncExitStack() as stack:
        sessions = {}
        for spec in specs:
            if spec.name in needed:
                if spec.kind() == "manifest":
                    raise ValueError(f"server {spec.name!r} is a static manifest and cannot be proxied")
                sessions[spec.name] = await open_session(stack, spec)
        server = build_gateway(sessions, tools)
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
