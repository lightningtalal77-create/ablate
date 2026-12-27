"""Load tool definitions from live MCP servers (stdio / streamable HTTP) or JSON manifests."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path

from .config import Config, ServerSpec
from .core import Tool


def _tools_from_manifest(path: Path, server: str) -> list[Tool]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["tools"] if isinstance(data, dict) and "tools" in data else data
    return [Tool.from_dict(d, server=server) for d in items]


async def _list_all(session) -> list:
    tools, cursor = [], None
    while True:
        res = await session.list_tools(cursor) if cursor else await session.list_tools()
        tools.extend(res.tools)
        cursor = getattr(res, "nextCursor", None)
        if not cursor:
            return tools


async def open_session(stack: AsyncExitStack, spec: ServerSpec):
    """Open and initialize an MCP client session for a stdio or HTTP server."""
    from mcp import ClientSession

    if spec.kind() == "stdio":
        from mcp.client.stdio import StdioServerParameters, stdio_client

        env = None
        if spec.env:
            import os

            env = {**os.environ, **spec.env}
        params = StdioServerParameters(command=spec.command, args=spec.args, env=env, cwd=spec.cwd)
        read, write = await stack.enter_async_context(stdio_client(params))
    else:
        from mcp.client.streamable_http import streamablehttp_client

        read, write, *_ = await stack.enter_async_context(
            streamablehttp_client(spec.url, headers=spec.headers or None)
        )
    session = await stack.enter_async_context(ClientSession(read, write))
    await session.initialize()
    return session


async def _load_one(spec: ServerSpec, cfg: Config) -> list[Tool]:
    if spec.kind() == "manifest":
        return _tools_from_manifest(cfg.path(spec.manifest), spec.name)
    async with AsyncExitStack() as stack:
        session = await asyncio.wait_for(open_session(stack, spec), timeout=cfg.load_timeout)
        raw = await asyncio.wait_for(_list_all(session), timeout=cfg.load_timeout)
    return [
        Tool(
            server=spec.name,
            name=t.name,
            description=t.description or "",
            input_schema=getattr(t, "inputSchema", None) or {"type": "object", "properties": {}},
        )
        for t in raw
    ]


async def load_tools_async(cfg: Config, skip_failed: bool = False) -> tuple[list[Tool], dict[str, str]]:
    tools: list[Tool] = []
    errors: dict[str, str] = {}
    for spec in cfg.servers:
        try:
            tools.extend(await _load_one(spec, cfg))
        except BaseException as exc:  # noqa: BLE001 - report which server failed
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            msg = f"{type(exc).__name__}: {exc}"
            if not skip_failed:
                raise RuntimeError(f"could not load server {spec.name!r}: {msg}") from exc
            errors[spec.name] = msg
    return tools, errors


def load_tools(cfg: Config, skip_failed: bool = False) -> tuple[list[Tool], dict[str, str]]:
    """Synchronous wrapper (safe to call from threads and from the CLI)."""
    return asyncio.run(load_tools_async(cfg, skip_failed))


def save_manifest(tools: list[Tool], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"tools": [t.to_dict() for t in tools]}, indent=2), encoding="utf-8")


def load_manifest_tools(path: str | Path) -> list[Tool]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Tool.from_dict(d) for d in (data["tools"] if isinstance(data, dict) else data)]
