from ablate.core import Task, Tool, menu_names, menu_tokens, sanitize_name
from ablate.stats import accuracy, paired_delta, verdict, wilson
from ablate.core import Trial
from ablate.cache import Cache
from ablate.lint import lint
from ablate.engine import split_tasks


def T(server, name, desc="Does a thing for the user in detail.", props=("a",)):
    return Tool(server, name, desc, {"type": "object", "properties": {p: {"type": "string", "description": "x"} for p in props}})


def test_menu_names_unique_and_short():
    tools = [T("s1", "search"), T("s2", "search"), T("s" * 40, "x" * 60)]
    names = menu_names(tools)
    assert len(set(names.values())) == 3
    assert all(len(n) <= 64 for n in names.values())


def test_sanitize():
    assert sanitize_name("a b/c") == "a_b_c"


def test_wilson_bounds():
    lo, hi = wilson(8, 10)
    assert 0 < lo < 0.8 < hi < 1
    assert wilson(0, 0) == (0.0, 1.0)


def test_verdicts():
    assert verdict({"n_tasks": 3, "mean": 0.5, "lo": 0.1, "hi": 0.9}, 0.02) == "inconclusive"
    assert verdict({"n_tasks": 20, "mean": 0.1, "lo": 0.02, "hi": 0.2}, 0.02) == "improved"
    assert verdict({"n_tasks": 20, "mean": -0.1, "lo": -0.2, "hi": -0.01}, 0.02) == "regression"
    assert verdict({"n_tasks": 20, "mean": 0.0, "lo": -0.05, "hi": 0.05}, 0.02) == "no_regression"


def test_paired_delta_identical_is_zero():
    ps = {f"t{i}": 1.0 for i in range(10)}
    d = paired_delta(ps, dict(ps), list(ps))
    assert d["mean"] == 0 and d["lo"] == 0 and d["hi"] == 0


def test_cache_roundtrip(tmp_path):
    c = Cache(tmp_path / "c.sqlite")
    k = c.key("p", "m", "sig", "task", 0)
    assert c.get(k) is None
    c.put(k, {"picked": "x"})
    assert c.get(k) == {"picked": "x"}
    assert c.hits == 1 and c.misses == 1


def test_split_stratified_and_deterministic():
    tasks = [Task(id=f"{t}-{i}", text="q", expected=[t]) for t in "abcdef" for i in range(4)]
    d1, t1, ok = split_tasks(tasks)
    d2, t2, _ = split_tasks(tasks)
    assert ok and [x.id for x in d1] == [x.id for x in d2]
    assert {x.expected[0] for x in d1} == {x.expected[0] for x in t1} == set("abcdef")
    assert not ({x.id for x in d1} & {x.id for x in t1})


def test_split_too_small_not_heldout():
    tasks = [Task(id=str(i), text="q", expected=["a"]) for i in range(4)]
    d, t, ok = split_tasks(tasks)
    assert not ok and len(d) == len(t) == 4


def test_lint_flags_vague_and_twins():
    tools = [T("s", "a", "Gets data."), T("s", "b", "Search documents by keyword and return matching files"),
             T("s", "c", "Search documents by keyword and return matching file paths")]
    flagged = {f.qname for f in lint(tools)}
    assert "s.a" in flagged and {"s.b", "s.c"} <= flagged
