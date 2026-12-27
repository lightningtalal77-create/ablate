"""Ablate as an MCP server, so other agents can audit their own tool setup.

Tools:
  ablate_lint        - free static checks (no model calls)
  ablate_plan        - tool counts, menu size, upper-bound model calls (no model calls)
  ablate_audit       - the full measured audit; spends model calls ONLY when confirm=true
  ablate_get_report  - read a finished report
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .config import load_config
from .core import menu_tokens
from .lint import lint
from .loader import load_tools
from .pipeline import estimate_calls, run_pipeline
from .report import _headline
from .taskgen import load_tasks

mcp = FastMCP("ablate")


def _plan(config_path: str) -> dict:
    cfg = load_config(config_path)
    tools, errors = load_tools(cfg, skip_failed=True)
    tpath = cfg.path(cfg.tasks_file)
    n_tasks = len(load_tasks(tpath)) if tpath.exists() else 0
    return {
        "tools": len(tools), "servers": sorted({t.server for t in tools}), "menu_tokens_est": menu_tokens(tools),
        "load_errors": errors, "tasks_file": str(tpath), "tasks": n_tasks,
        "model": f"{cfg.model.provider}:{cfg.model.name}",
        "estimate": estimate_calls(cfg, len(tools), len({t.server for t in tools}), max(n_tasks, 1)) if n_tasks else None,
    }


@mcp.tool()
async def ablate_lint(config_path: str) -> str:
    """Run free static checks (short/duplicate descriptions, undocumented parameters) on the MCP servers in an Ablate config. Makes no model calls."""

    def work():
        cfg = load_config(config_path)
        tools, errors = load_tools(cfg, skip_failed=True)
        return {"tools": len(tools), "load_errors": errors, "findings": [f.to_dict() for f in lint(tools)]}

    return json.dumps(await asyncio.to_thread(work), indent=2)


@mcp.tool()
async def ablate_plan(config_path: str) -> str:
    """Show how many tools/tokens the configured servers expose and the maximum number of model calls a full audit could make. Makes no model calls."""
    return json.dumps(await asyncio.to_thread(_plan, config_path), indent=2)


@mcp.tool()
async def ablate_audit(config_path: str, confirm: bool = False, run_name: str = "mcp") -> str:
    """Measure which tools help, hurt, or are dead weight, and propose a slimmer tool set. SPENDS MODEL CALLS (your API key), so it only runs with confirm=true; otherwise it returns the plan."""
    if not confirm:
        plan = await asyncio.to_thread(_plan, config_path)
        plan["message"] = "Nothing was run. Call again with confirm=true to spend the model calls shown in 'estimate'."
        return json.dumps(plan, indent=2)

    def work():
        cfg = load_config(config_path)
        s = run_pipeline(cfg, run_name=run_name, progress=None)
        return {"headline": _headline(s), "out_dir": s["out_dir"], "meta": s["meta"],
                "flagged_tools": [t["qname"] for t in s["tools"] if t["flagged"]]}

    return json.dumps(await asyncio.to_thread(work), indent=2)


@mcp.tool()
async def ablate_get_report(run_dir: str) -> str:
    """Return the markdown report of a finished Ablate run directory."""
    p = Path(run_dir) / "report.md"
    if not p.exists():
        return f"no report at {p}"
    return p.read_text(encoding="utf-8")


def main() -> None:
    mcp.run()
