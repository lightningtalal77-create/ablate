# Ablate

**Your agent has too many tools. Ablate measures which ones actually help.**

Give an AI agent 40 MCP tools and it gets slower, costlier and *worse* at picking the right one:
tools with near-identical descriptions steal each other's calls, vague descriptions never get picked,
and tools nobody needs still cost tokens on every request. Linters can only guess from the text.
Ablate **measures** it: it runs your agent's model against realistic requests, removes tools one at a time,
re-measures everything else, and ships a smaller tool list only if it **provably does not get worse**.

```
ablate run  ->  per-tool verdicts  ->  ablation table  ->  slim_manifest.json  ->  ablate proxy
```

## What you get

| Output | What it is |
|---|---|
| `report.html` / `report.md` | per-tool status (`ok / weak / shadowed / unreachable / unused`), who steals from whom, ablation results, before/after |
| `slim_manifest.json` | the reduced tool list with rewritten descriptions that passed the guard |
| `ablate proxy` | an MCP server that serves the slim list and forwards calls to your real servers - drop-in |
| `ablate serve` | Ablate as an MCP server (`ablate_lint`, `ablate_plan`, `ablate_audit`, `ablate_get_report`) so agents can audit themselves |

## How it stays honest

- **Measured, not guessed.** Forced single-tool-choice trials, repeated (default 5x), with 95% Wilson intervals; deltas use a paired bootstrap over tasks.
- **Never-make-it-worse guard.** A change is kept only if accuracy shows no significant drop *and* it saves tokens (or measurably improves). Decisions use a **dev split**; the headline is on a **held-out test split**. If the final candidate regresses on held-out tasks, **nothing is changed** and the report says so.
- **Ablation, not correlation.** "Remove tool X, what happens to everyone else?" is measured directly.
- **Inconclusive is a valid answer.** Too few trials -> `inconclusive`, never a guess.
- **Cached and resumable.** Every model call is cached in SQLite; re-runs cost nothing and are reproducible.
- **Mock results are labelled.** The offline `mock` model exists only to test the pipeline; every report built from it carries a red MOCK banner.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .

# 1. offline pipeline check (no API key, numbers are NOT results)
ablate bench --provider mock --reps 3 --workers 1
ablate run -c ablate.example.yaml --name demo --open

# 2. real measurements
$env:ANTHROPIC_API_KEY = "..."          # never commit this
copy ablate.example.yaml ablate.yaml     # then set provider: anthropic in `model` and `generator`
ablate doctor                            # 2 tiny calls: checks key + model names
ablate plan                              # tool count, menu tokens, upper-bound model calls
ablate run --open
```

Free and local: set `provider: ollama` with a tool-capable model (no API key). Ollama cannot force a tool call, so a text answer counts as a miss.

Other providers: set `provider: openai` with `base_url` and `api_key_env` (works with Gemini, Groq, OpenRouter, local servers).

## Commands

`init` `tools` `lint` `gen-tasks` `plan` `doctor` `run` `report` `bench` `proxy` `serve` `wellknown`

- `ablate lint` - free static checks, no model calls.
- `ablate gen-tasks` - a *different* generator model writes tasks; **review them and add your own real requests**.
- `ablate bench` - planted-flaw benchmark: 26 tools with known defects (twin tools, vague, misleading descriptions, never-needed bloat, clean decoys) and 60 fixed tasks. The suite and tasks were written by the AI assistant that built Ablate, so treat it as a self-test, not an independent benchmark. Scores Ablate against the static linter.
- `ablate wellknown <query> [--add ablate.yaml]` - find real MCP servers in the Wellknown index (response format unverified - use `--raw`).
- `ablate proxy -c ablate.yaml --manifest runs/latest/slim_manifest.json` - serve the slim list over stdio.

## Limits (read these)

- Measures **single-turn tool selection** with a forced tool call - not multi-step success or tool execution quality.
- Tasks matter: tasks written from a tool's own description flatter it. Use real requests; use a different generator model.
- "Unused" means unused **by your task set**. Check that your tasks cover what users really do.
- Token counts are estimates (~4 chars/token) unless labelled provider-reported.
- Results are for the model you measured; re-run when you change models.

See [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Tests

```powershell
pip install pytest
pytest -q
```
Covers stats, caching, splitting, label logic (with a scripted model), the guard and rollback, reports, real stdio MCP servers, the proxy, Ablate's own MCP server, CLI, and the Anthropic/OpenAI client paths against a local fake API.
