"""YAML config loading with ${ENV} expansion and sane defaults."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand(value):
    """Expand ${VAR} / ${VAR:-default}. ${PYTHON} is this interpreter."""
    if isinstance(value, str):
        def rep(m):
            name, default = m.group(1), m.group(2)
            if name == "PYTHON":
                return sys.executable
            return os.environ.get(name, default if default is not None else "")
        return _VAR.sub(rep, value)
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    return value


@dataclass
class ServerSpec:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    manifest: str | None = None  # path to a JSON tool manifest (no live server needed)

    def kind(self) -> str:
        if self.manifest:
            return "manifest"
        if self.url:
            return "http"
        if self.command:
            return "stdio"
        raise ValueError(f"server {self.name!r} needs one of: command, url, manifest")


@dataclass
class ModelSpec:
    provider: str = "anthropic"  # anthropic | openai | ollama | mock
    name: str = "claude-haiku-5-5"
    api_key_env: str | None = None
    base_url: str | None = None  # for OpenAI-compatible endpoints (Gemini, Groq, OpenRouter...)
    temperature: float = 0.7
    tool_choice: str = "required"  # openai-compatible only: required | auto
    num_ctx: int = 8192  # ollama only: context window; must hold the whole tool menu


@dataclass
class Guard:
    max_drop: float = 0.02  # a change may not lower mean accuracy by more than this
    token_slack: float = 0.05  # slim menu may not exceed baseline tokens by more than this
    min_trials: int = 6  # fewer trials than this -> label 'inconclusive'
    weak_below: float = 0.7  # own-task accuracy under this -> weak/shadowed
    unreachable_below: float = 0.2  # Wilson upper bound under this -> unreachable
    steal_rate: float = 0.05  # stolen-pick rate that flags a tool as a stealer
    steal_min: int = 3  # ... and at least this many stolen picks
    shadow_share: float = 0.5  # share of misses going to ONE other tool -> shadowed


@dataclass
class Config:
    servers: list[ServerSpec]
    model: ModelSpec = field(default_factory=ModelSpec)
    generator: ModelSpec = field(default_factory=lambda: ModelSpec(name="claude-sonnet-5-5", temperature=0.8))
    tasks_file: str = "tasks.json"
    out_dir: str = "runs"
    cache_path: str = "runs/cache.sqlite"
    reps: int = 5
    workers: int = 8
    dev_fraction: float = 0.5
    max_rewrites: int = 8
    rewrite_max_chars: int = 220
    remove_unused: bool = True
    guard: Guard = field(default_factory=Guard)
    load_timeout: float = 90.0
    base_dir: str = "."

    def path(self, p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else Path(self.base_dir) / pp


def _model(d: dict | None, default: ModelSpec) -> ModelSpec:
    if not d:
        return default
    d = expand(d)
    return ModelSpec(
        provider=d.get("provider", default.provider),
        name=d.get("name", default.name),
        api_key_env=d.get("api_key_env"),
        base_url=d.get("base_url"),
        temperature=float(d.get("temperature", default.temperature)),
        tool_choice=d.get("tool_choice", default.tool_choice),
        num_ctx=int(d.get("num_ctx", default.num_ctx)),
    )


def load_config(path: str | Path) -> Config:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    raw = expand(raw)
    servers = []
    for s in raw.get("servers", []):
        servers.append(
            ServerSpec(
                name=s["name"],
                command=s.get("command"),
                args=[str(a) for a in s.get("args", [])],
                env={k: str(v) for k, v in (s.get("env") or {}).items()},
                cwd=s.get("cwd"),
                url=s.get("url"),
                headers={k: str(v) for k, v in (s.get("headers") or {}).items()},
                manifest=s.get("manifest"),
            )
        )
    if not servers:
        raise ValueError("config has no servers")
    names = [s.name for s in servers]
    if len(set(names)) != len(names):
        raise ValueError("server names must be unique")
    for s in servers:
        s.kind()  # validates
    model = _model(raw.get("model"), ModelSpec())
    gen_default = ModelSpec(provider=model.provider, name="claude-sonnet-5-5", temperature=0.8)
    if model.provider != "anthropic":
        gen_default = ModelSpec(provider=model.provider, name=model.name, base_url=model.base_url,
                                api_key_env=model.api_key_env, temperature=0.8, tool_choice=model.tool_choice)
    generator = _model(raw.get("generator"), gen_default)
    g = raw.get("guard") or {}
    guard = Guard(**{k: g[k] for k in g if k in Guard.__dataclass_fields__})
    cfg = Config(
        servers=servers,
        model=model,
        generator=generator,
        tasks_file=raw.get("tasks_file", "tasks.json"),
        out_dir=raw.get("out_dir", "runs"),
        cache_path=raw.get("cache_path", "runs/cache.sqlite"),
        reps=int(raw.get("reps", 5)),
        workers=int(raw.get("workers", 8)),
        dev_fraction=float(raw.get("dev_fraction", 0.5)),
        max_rewrites=int(raw.get("max_rewrites", 8)),
        rewrite_max_chars=int(raw.get("rewrite_max_chars", 220)),
        remove_unused=bool(raw.get("remove_unused", True)),
        guard=guard,
        load_timeout=float(raw.get("load_timeout", 90)),
        base_dir=str(p.resolve().parent),
    )
    return cfg


TEMPLATE = """\
# Ablate config. Paths are relative to this file.
servers:
  # A live stdio MCP server (Ablate starts it, lists its tools, stops it):
  - name: notes
    command: ${PYTHON}
    args: [examples/servers/notes_server.py]
  - name: calc
    command: ${PYTHON}
    args: [examples/servers/calc_server.py]
  # A remote MCP server (e.g. found on Wellknown):
  # - name: remote
  #   url: https://example.com/mcp
  #   headers: {Authorization: "Bearer ${REMOTE_TOKEN}"}
  # A saved tool manifest - no server needed:
  # - name: static
  #   manifest: bench/suite.json

model:                  # the AGENT being measured (use a cheap, fast model)
  provider: anthropic   # anthropic | openai (any OpenAI-compatible endpoint) | mock (offline test)
  name: claude-haiku-5-5
  temperature: 0.7
# For Gemini / Groq / OpenRouter use provider: openai plus base_url and api_key_env, e.g.
#   provider: openai
#   name: gemini-flash-latest
#   base_url: https://generativelanguage.googleapis.com/v1beta/openai/
#   api_key_env: GEMINI_API_KEY

generator:              # writes test tasks and rewrites. Use a DIFFERENT, stronger model than the agent.
  provider: anthropic
  name: claude-sonnet-5-5

tasks_file: tasks.json  # your own tasks, or let `ablate gen-tasks` write them
reps: 5                 # repeats per task, so you get ranges instead of single guesses
workers: 8
out_dir: runs
cache_path: runs/cache.sqlite
"""
