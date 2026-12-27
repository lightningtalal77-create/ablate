"""Command line interface: `ablate <command>`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import __version__
from .config import TEMPLATE, Config, ModelSpec, load_config
from .core import Task, Tool, menu_tokens
from .lint import lint
from .loader import load_tools, save_manifest
from .pipeline import estimate_calls, run_pipeline
from .providers import make_provider
from .taskgen import generate_tasks, load_tasks, save_tasks


def _cfg(args) -> Config:
    p = Path(args.config)
    if not p.exists():
        sys.exit(f"config not found: {p}  (create one with `ablate init`)")
    return load_config(p)


def cmd_init(args):
    p = Path(args.config)
    if p.exists() and not args.force:
        sys.exit(f"{p} already exists (use --force to overwrite)")
    p.write_text(TEMPLATE, encoding="utf-8")
    print(f"wrote {p}. Edit it, then: ablate tools -c {p}")


def cmd_tools(args):
    cfg = _cfg(args)
    tools, errors = load_tools(cfg, skip_failed=args.skip_failed)
    print(f"{'tool':45} {'est.tokens':>10}  description")
    for t in tools:
        print(f"{t.qname:45} {t.tokens():>10}  {t.description[:70]!r}")
    print(f"\n{len(tools)} tools across {len({t.server for t in tools})} server(s); estimated menu size {menu_tokens(tools)} tokens")
    for s, e in errors.items():
        print(f"! could not load {s}: {e}")
    if args.save:
        save_manifest(tools, args.save)
        print(f"saved manifest -> {args.save}")


def cmd_lint(args):
    cfg = _cfg(args)
    tools, _ = load_tools(cfg, skip_failed=True)
    findings = lint(tools)
    for f in findings:
        print(f"{f.qname:45} {f.rule:28} {f.detail}")
    print(f"\n{len(findings)} static finding(s) on {len(tools)} tools. (Static only - `ablate run` measures what the agent actually does.)")


def cmd_gen_tasks(args):
    cfg = _cfg(args)
    out = cfg.path(args.out or cfg.tasks_file)
    if out.exists() and not args.force:
        sys.exit(f"{out} exists (use --force to overwrite, or edit it by hand)")
    tools, _ = load_tools(cfg, skip_failed=args.skip_failed)
    skip = set(filter(None, (args.skip or "").split(",")))
    gen = make_provider(cfg.generator)
    print(f"generating {args.per_tool} task(s) per tool with {gen.name}:{gen.model} ...")
    tasks = generate_tasks(gen, tools, args.per_tool, skip)
    save_tasks(tasks, out)
    print(f"wrote {len(tasks)} tasks -> {out}\nReview them! Add your own real requests - they matter more than generated ones.")


def cmd_plan(args):
    cfg = _cfg(args)
    tools, errors = load_tools(cfg, skip_failed=True)
    tpath = cfg.path(cfg.tasks_file)
    n = len(load_tasks(tpath)) if tpath.exists() else 0
    print(f"tools: {len(tools)} | servers: {len({t.server for t in tools})} | menu: ~{menu_tokens(tools)} tokens | tasks: {n}")
    for s, e in errors.items():
        print(f"! could not load {s}: {e}")
    if n:
        est = estimate_calls(cfg, len(tools), len({t.server for t in tools}), n)
        print(json.dumps(est, indent=2))
        print(f"approx. input tokens at the upper bound: {est['total_max'] * (menu_tokens(tools) + 120):,}")
    else:
        print("no tasks yet - run `ablate gen-tasks` or write your own tasks file")


def cmd_doctor(args):
    cfg = _cfg(args)
    print(f"agent model: {cfg.model.provider}:{cfg.model.name}")
    prov = make_provider(cfg.model)
    tools = [
        Tool("demo", "add_numbers", "Add two numbers together.", {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}),
        Tool("demo", "get_weather", "Get the weather for a city.", {"type": "object", "properties": {"city": {"type": "string"}}}),
    ]
    from .providers import SYSTEM_PROMPT

    c = prov.choose(SYSTEM_PROMPT, "What is 17 plus 25?", tools, 1)
    if c.error:
        sys.exit(f"agent call FAILED: {c.error}")
    ok = c.api_name and c.api_name.endswith("add_numbers")
    print(f"agent call ok -> picked {c.api_name!r} ({'correct' if ok else 'unexpected'}), input tokens: {c.input_tokens}")
    gen = make_provider(cfg.generator)
    print(f"generator model: {gen.name}:{gen.model}")
    try:
        text = gen.complete("Reply with one word.", "Say OK", 20)
        print(f"generator call ok -> {text.strip()[:40]!r}")
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"generator call FAILED: {type(exc).__name__}: {str(exc)[:200]}")
    print("doctor: all good")


def _confirm_cost(cfg, tools, tasks, args, provider):
    est = estimate_calls(cfg, len(tools), len({t.server for t in tools}), len(tasks))
    print(f"upper bound ~{est['total_max']:,} model calls (cached calls are free; baseline alone = {est['baseline']:,})")
    if provider.is_mock or provider.name == "ollama" or args.yes:
        return
    if not sys.stdin.isatty():
        sys.exit("refusing to spend model calls non-interactively without --yes")
    if input("continue? [y/N] ").strip().lower() != "y":
        sys.exit("aborted")


def cmd_run(args):
    cfg = _cfg(args)
    if args.reps:
        cfg.reps = args.reps
    agent = make_provider(cfg.model)
    tools, _ = load_tools(cfg, skip_failed=args.skip_failed)
    tpath = cfg.path(cfg.tasks_file)
    if not tpath.exists():
        sys.exit(f"{tpath} not found - run `ablate gen-tasks` or write your own tasks file")
    tasks = load_tasks(tpath)
    _confirm_cost(cfg, tools, tasks, args, agent)
    s = run_pipeline(cfg, agent, None, tools, tasks, run_name=args.name)
    print(f"\nreport: {Path(s['out_dir']) / 'report.html'}")
    print(f"slim tool list: {Path(s['out_dir']) / 'slim_manifest.json'}")
    if args.open:
        import webbrowser

        webbrowser.open((Path(s["out_dir"]) / "report.html").resolve().as_uri())


def cmd_report(args):
    from .report import regenerate

    regenerate(args.run_dir)
    p = Path(args.run_dir) / "report.html"
    print(f"regenerated {p}")
    if args.open:
        import webbrowser

        webbrowser.open(p.resolve().as_uri())


def cmd_bench(args):
    from .bench import run_bench

    model = ModelSpec(provider=args.provider, name=args.model or ("mock" if args.provider == "mock" else "claude-haiku-5-5"),
                      base_url=args.base_url, api_key_env=args.api_key_env, temperature=0.7)
    gen = None
    if args.generator_model:
        gen = ModelSpec(provider=args.provider, name=args.generator_model, base_url=args.base_url, api_key_env=args.api_key_env)
    if args.provider not in ("mock", "ollama") and not args.yes:
        print("The benchmark makes a few thousand model calls with your key. Re-run with --yes to proceed.")
        return
    r = run_bench(args.dir, model, gen, reps=args.reps, workers=args.workers)
    print("\n" + (Path(r["out_dir"]) / "bench_report.md").read_text(encoding="utf-8"))
    print(f"full report: {Path(r['out_dir']) / 'report.html'}")


def cmd_proxy(args):
    cfg = _cfg(args)
    from .loader import load_manifest_tools
    from .proxy import serve_stdio

    tools = load_manifest_tools(args.manifest)
    asyncio.run(serve_stdio(cfg.servers, tools))


def cmd_serve(args):
    from .mcp_server import main as serve

    serve()


def cmd_wellknown(args):
    from . import wellknown

    try:
        hits, raw = wellknown.search(args.query, args.limit)
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Wellknown search failed: {type(exc).__name__}: {exc}")
    if args.raw:
        print(json.dumps(raw, indent=2)[:6000])
    for h in hits:
        print(f"{str(h['handle']):32} {str(h['status']):10} {str(h['endpoint'])[:70]}")
    if not hits:
        print("no hits parsed (try --raw to see the response)")
    if args.add and hits:
        added = wellknown.add_to_config(args.add, hits)
        print(f"added {len(added)} server(s) to {args.add}: {', '.join(added) or '-'}\n"
              "(Ablate only lists their tools; some remote servers need auth - use `--skip-failed`.)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ablate", description="Measure which MCP tools help, hurt, or are dead weight for an agent.")
    ap.add_argument("--version", action="version", version=f"ablate {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_, config=True):
        p = sub.add_parser(name, help=help_)
        if config:
            p.add_argument("-c", "--config", default="ablate.yaml")
        p.set_defaults(fn=fn)
        return p

    p = add("init", cmd_init, "write a starter ablate.yaml")
    p.add_argument("--force", action="store_true")
    p = add("tools", cmd_tools, "list the tools Ablate can see and their menu size")
    p.add_argument("--save"), p.add_argument("--skip-failed", action="store_true")
    add("lint", cmd_lint, "free static checks (no model calls)")
    p = add("gen-tasks", cmd_gen_tasks, "generate test tasks with the generator model")
    p.add_argument("--per-tool", type=int, default=4), p.add_argument("--skip", help="comma list of server.tool to give no tasks")
    p.add_argument("--out"), p.add_argument("--force", action="store_true"), p.add_argument("--skip-failed", action="store_true")
    add("plan", cmd_plan, "show size and upper-bound model calls (no calls made)")
    add("doctor", cmd_doctor, "smoke-test your API key and model names with 2 tiny calls")
    p = add("run", cmd_run, "run the full measured audit")
    p.add_argument("--name", default="latest"), p.add_argument("--reps", type=int), p.add_argument("--yes", action="store_true")
    p.add_argument("--open", action="store_true"), p.add_argument("--skip-failed", action="store_true")
    p = add("report", cmd_report, "regenerate report files from a finished run", config=False)
    p.add_argument("run_dir"), p.add_argument("--open", action="store_true")
    p = add("bench", cmd_bench, "run the planted-flaw benchmark", config=False)
    p.add_argument("--provider", default="mock", choices=["mock", "anthropic", "openai", "ollama"])
    p.add_argument("--model"), p.add_argument("--generator-model"), p.add_argument("--base-url"), p.add_argument("--api-key-env")
    p.add_argument("--dir", default="bench"), p.add_argument("--reps", type=int, default=6), p.add_argument("--workers", type=int, default=8)
    p.add_argument("--yes", action="store_true")
    p = add("proxy", cmd_proxy, "serve the slimmed tool list as an MCP server (stdio)")
    p.add_argument("--manifest", required=True, help="slim_manifest.json from a run")
    add("serve", cmd_serve, "run Ablate itself as an MCP server (stdio)", config=False)
    p = add("wellknown", cmd_wellknown, "search the Wellknown index for MCP servers", config=False)
    p.add_argument("query"), p.add_argument("--limit", type=int, default=8), p.add_argument("--raw", action="store_true")
    p.add_argument("--add", metavar="CONFIG", help="append found servers to this config")

    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
