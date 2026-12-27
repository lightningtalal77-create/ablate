# Ablate report
Agent model: `huihui_ai/qwen3-vl-abliterated:8b-instruct` | tools: 26 across 7 server(s) | tasks: 60 (60 from a task file, 0 generated) | repeats: 3 | model calls this run: 823 (cache hits 257)

## Headline (held-out test tasks)
- Accuracy of picking the right tool: **100.0% -> 100.0%** (change +0.0 pts, 95% range +0.0 pts to +0.0 pts)
- Verdict: **No regression (no significant drop, accuracy did not fall)**
- Tool-menu size (estimated tokens): **4787 -> 1462** (69.5% saved)
- Measured input tokens per call (provider-reported): 4555 -> 1849
- Removed 6 unused tool(s); accepted 0 of 0 proposed rewrites


## Tool findings (measured on dev tasks)
| Tool | Status | Own-task accuracy (95% range) | Wrongly picked | Est. tokens | Note |
|---|---|---|---|---|---|
| `legacy_admin.export_billing_ledger` | unused | - | 0 | 554 |  |
| `legacy_admin.purge_cache_region` | unused | - | 0 | 556 |  |
| `legacy_admin.rebalance_partitions` | unused | - | 0 | 554 |  |
| `legacy_admin.reindex_shard` | unused | - | 0 | 553 |  |
| `legacy_admin.rotate_audit_keys` | unused | - | 0 | 559 |  |
| `legacy_admin.sync_ldap_directory` | unused | - | 0 | 549 |  |
| `calendar.create_event` | ok | 100% (61%-100%) over 6 | 0 | 132 |  |
| `calendar.delete_event` | ok | 100% (61%-100%) over 6 | 0 | 61 |  |
| `calendar.find_free_slot` | ok | 100% (61%-100%) over 6 | 0 | 95 |  |
| `calendar.list_events` | ok | 100% (61%-100%) over 6 | 0 | 81 |  |
| `email.draft_reply` | ok | 100% (61%-100%) over 6 | 0 | 81 |  |
| `email.search_inbox` | ok | 100% (61%-100%) over 6 | 0 | 50 |  |
| `email.send_email` | ok | 100% (61%-100%) over 6 | 0 | 86 |  |
| `files.find_documents` | ok | 100% (61%-100%) over 6 | 0 | 73 |  |
| `files.list_directory` | ok | 100% (61%-100%) over 6 | 0 | 55 |  |
| `files.read_file` | ok | 100% (61%-100%) over 6 | 0 | 58 |  |
| `files.search_files` | ok | 100% (61%-100%) over 6 | 0 | 70 |  |
| `files.write_file` | ok | 100% (61%-100%) over 6 | 0 | 76 |  |
| `finance.calculate_loan_payment` | ok | 100% (61%-100%) over 6 | 0 | 108 |  |
| `finance.convert_currency` | ok | 100% (61%-100%) over 6 | 0 | 99 |  |
| `finance.get_stock_quote` | ok | 100% (61%-100%) over 6 | 0 | 62 |  |
| `notes.add_note` | ok | 100% (61%-100%) over 6 | 0 | 46 |  |
| `notes.search_notes` | ok | 100% (61%-100%) over 6 | 0 | 49 |  |
| `weather.get_air_quality` | ok | 100% (61%-100%) over 6 | 0 | 38 |  |
| `weather.get_current_weather` | ok | 100% (61%-100%) over 6 | 0 | 62 |  |
| `weather.get_forecast` | ok | 100% (61%-100%) over 6 | 0 | 80 |  |

## Ablation: what happens to everyone else if this is removed?
| Removed | Kind | Other tasks | Change in their accuracy (95% range) | Est. tokens saved | Reading |
|---|---|---|---|---|---|
| `calendar` | server | 32 | +0.0 pts (+0.0 pts to +0.0 pts) | 369 | no measurable effect on others |
| `email` | server | 34 | +0.0 pts (+0.0 pts to +0.0 pts) | 217 | no measurable effect on others |
| `files` | server | 30 | +0.0 pts (+0.0 pts to +0.0 pts) | 332 | no measurable effect on others |
| `finance` | server | 34 | +0.0 pts (+0.0 pts to +0.0 pts) | 269 | no measurable effect on others |
| `legacy_admin` | server | 40 | +0.0 pts (+0.0 pts to +0.0 pts) | 3325 | no measurable effect on others |
| `notes` | server | 36 | +0.0 pts (+0.0 pts to +0.0 pts) | 95 | no measurable effect on others |
| `weather` | server | 34 | +0.0 pts (+0.0 pts to +0.0 pts) | 180 | no measurable effect on others |

## Versus a static linter
A rule-based linter flags 2 tool(s); Ablate's measurements flag 6; 0 in common. The linter cannot see which tools the agent actually confuses or never uses.

## How to read this (limits)
- This measures single-turn *tool selection* with a forced tool call, not whole multi-step tasks or tool execution.
- Tasks written from a tool's own description can flatter it. Use real user requests and a different generator model.
- Results depend on the agent model and on your task mix; 'unused' means unused *by these tasks*.
- Token counts are estimates (about 4 characters per token) unless marked provider-reported.
- Changes were chosen on dev tasks; headline numbers are on held-out test tasks.
