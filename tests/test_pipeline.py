import json
import sys
from pathlib import Path

import pytest

from ablate.analysis import analyze
from ablate.bench import build_suite, run_bench, score
from ablate.config import Config, Guard, ModelSpec, ServerSpec, load_config
from ablate.core import Choice, Task, Tool, menu_names
from ablate.engine import run_condition, split_tasks
from ablate.cache import Cache
from ablate.loader import load_tools
from ablate.providers import Provider, make_provider
from ablate.report import build_html, build_markdown

ROOT = Path(__file__).resolve().parent.parent


class Scripted(Provider):
    """Deterministic fake model: picks by a rule, so analysis labels are exactly checkable."""
    name, model, is_mock = "scripted", "scripted-1", True

    def __init__(self, rule):
        self.rule = rule
        self.calls = 0

    def choose(self, system, task_text, tools, seed):
        self.calls += 1
        names = menu_names(tools)
        want = self.rule(task_text, [t.qname for t in tools])
        for t in tools:
            if t.qname == want:
                return Choice(names[t.qname], {}, 100, None)
        return Choice(None, {}, 100, "none")


def mk(n, desc="Does something useful for the user."):
    return Tool("s", n, desc, {"type": "object", "properties": {}})


def test_cache_makes_rerun_free(tmp_path):
    tools = [mk("a"), mk("b")]
    tasks = [Task(id=f"t{i}", text="a" if i % 2 else "b", expected=["s.a" if i % 2 else "s.b"]) for i in range(6)]
    prov = Scripted(lambda text, qs: f"s.{text}")
    cache = Cache(tmp_path / "c.sqlite")
    run_condition(prov, tools, tasks, 3, cache, 1, None)
    first = prov.calls
    run_condition(prov, tools, tasks, 3, cache, 1, None)
    assert first == 18 and prov.calls == 18


def test_analysis_labels(tmp_path):
    tools = [mk("good"), mk("twinA"), mk("twinB"), mk("dead"), mk("hog")]
    tasks = ([Task(id=f"g{i}", text="good", expected=["s.good"]) for i in range(8)]
             + [Task(id=f"a{i}", text="twinA", expected=["s.twinA"]) for i in range(8)]
             + [Task(id=f"b{i}", text="twinB", expected=["s.twinB"]) for i in range(8)])
    # 'hog' steals every twinA task; nothing ever needs 'dead'
    prov = Scripted(lambda text, qs: {"good": "s.good", "twinA": "s.hog", "twinB": "s.twinB"}[text])
    cache = Cache(tmp_path / "c.sqlite")
    trials = run_condition(prov, tools, tasks, 3, cache, 1, None)
    stats, conf = analyze(tools, tasks, trials, Guard(), {t.expected[0] for t in tasks})
    lab = {s.qname: s for s in stats}
    assert lab["s.good"].label == "ok"
    assert lab["s.twinA"].label in ("unreachable", "shadowed")
    assert lab["s.dead"].label == "unused"
    assert lab["s.hog"].steals
    assert conf[0]["expected"] == "s.twinA" and conf[0]["picked"] == "s.hog"


def test_suite_ground_truth_consistent():
    tools, tasks, truth = build_suite()
    assert len(tools) == 26 and len(tasks) == 60
    assert {t.qname for t in tools} == set(truth)
    assert all(e in truth for t in tasks for e in t.expected)


def test_mock_bench_runs_and_is_labelled(tmp_path):
    r = run_bench(tmp_path / "b", ModelSpec(provider="mock", name="mock"), reps=3, workers=1, progress=None)
    assert r["meta"]["mock"] is True
    out = Path(r["out_dir"])
    assert "MOCK" in (out / "report.md").read_text(encoding="utf-8")
    assert "MOCK" in (out / "report.html").read_text(encoding="utf-8")
    assert (out / "slim_manifest.json").exists()
    # never-needed bloat tools must be found without any model smarts
    assert r["score"]["bloat_tools_found"]["ablate"] == 1.0


def test_report_escapes_html():
    from ablate.report import build_html
    s = json.loads(json.dumps({"x": 1}))
    summary = {"meta": {"mock": False, "model": "<script>", "n_tools": 1, "n_servers": 1, "n_tasks": 1, "tasks_user": 1,
                        "tasks_generated": 0, "reps": 1, "model_calls_made": 1, "cache_hits": 0},
               "slim": {"heldout": True, "changed": True, "rewrites": [], "removed": [], "notes": [], "test": None},
               "tools": [], "confusion": [], "ablations": [], "lint": []}
    out = build_html(summary)
    assert "<script>" not in out.replace("<style>", "")


@pytest.fixture
def demo_cfg(tmp_path):
    servers = [ServerSpec(name=n, command=sys.executable, args=[str(ROOT / "examples" / "servers" / f"{n}_server.py")])
               for n in ("notes", "calc", "weather")]
    return Config(servers=servers, model=ModelSpec(provider="mock", name="mock"), generator=ModelSpec(provider="mock", name="mock"),
                  base_dir=str(tmp_path))


def test_loader_reads_real_stdio_servers(demo_cfg):
    tools, errors = load_tools(demo_cfg)
    names = {t.qname for t in tools}
    assert not errors
    assert {"notes.add_note", "calc.add", "weather.get_forecast"} <= names


def test_proxy_forwards_calls(demo_cfg):
    import asyncio
    from contextlib import AsyncExitStack
    from ablate.loader import open_session
    from ablate.proxy import build_gateway, exposed_names

    tools, _ = load_tools(demo_cfg)
    keep = [t for t in tools if t.qname != "calc.multiply"]

    async def go():
        async with AsyncExitStack() as stack:
            sessions = {s.name: await open_session(stack, s) for s in demo_cfg.servers}
            gw = build_gateway(sessions, keep)
            from mcp.types import ListToolsRequest, CallToolRequest, CallToolRequestParams
            lst = await gw.request_handlers[ListToolsRequest](ListToolsRequest(method="tools/list"))
            listed = {t.name for t in lst.root.tools}
            res = await gw.request_handlers[CallToolRequest](CallToolRequest(method="tools/call", params=CallToolRequestParams(name="add", arguments={"a": 2, "b": 3})))
            return listed, res.root

    listed, res = asyncio.run(go())
    assert "multiply" not in listed and "add" in listed
    assert "5" in res.content[0].text


def test_config_template_loads(tmp_path):
    from ablate.config import TEMPLATE
    p = tmp_path / "ablate.yaml"
    p.write_text(TEMPLATE, encoding="utf-8")
    cfg = load_config(p)
    assert cfg.reps >= 3 and cfg.servers


def test_cli_smoke(tmp_path, monkeypatch, capsys):
    from ablate.cli import main
    monkeypatch.chdir(tmp_path)
    main(["init"])
    assert (tmp_path / "ablate.yaml").exists()
    main(["bench", "--provider", "mock", "--dir", "b", "--reps", "2", "--workers", "1"])
    assert "MOCK" in capsys.readouterr().out
