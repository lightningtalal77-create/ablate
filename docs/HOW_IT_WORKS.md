# How Ablate works

## 1. Inputs
MCP servers (stdio, HTTP, or a saved manifest), a task file (`user request -> expected tool(s)`), and the cheap agent model you want to measure.

## 2. Baseline
Each task is shown to the agent with the full tool menu and a **forced tool call** (`tool_choice=any/required`), `reps` times. Output: which tool was picked, and provider-reported input tokens.

## 3. Per-tool labels (measured on dev tasks)
| Label | Meaning |
|---|---|
| ok | picked when it should be |
| weak | picked less often than the agent's typical accuracy (95% interval entirely below it, accuracy < 70%) |
| shadowed | mostly loses to one specific other tool |
| unreachable | almost never picked when needed |
| unused | no task needs it - menu weight for this workload |
| inconclusive | too few trials |
Separately, a tool is flagged **steals** when it is picked on other tools' tasks repeatedly.

## 4. Ablation
Remove each server (if more than one) and each stealing tool, re-run the *other* tasks, and report the paired change with a bootstrap interval: does removing it help the others, hurt them, or do nothing?

## 5. Guarded slimming
1. Propose compact rewrites (generator model) for weak/shadowed/stealing tools; propose removing `unused` tools.
2. Evaluate the batch on **dev** tasks: keep only if verdict is `improved`, or `no_regression` **and** fewer tokens.
3. If the batch fails, evaluate changes one by one, then removals only.
4. Evaluate the final candidate on **held-out test** tasks. If it regresses there, roll back everything.

## 6. Statistics
Wilson interval for proportions; per-task success averaged over reps; paired bootstrap (2000 resamples) over tasks for deltas. Verdict: `improved` (lower bound > 0), `regression` (upper bound < 0 or mean below -2 pts), `inconclusive` (< 5 tasks), else `no_regression`.

## 7. What it cannot tell you
Whether the *answers* are good, multi-step planning, or behaviour of models you did not measure. It is a tool-menu audit, not an agent benchmark.
