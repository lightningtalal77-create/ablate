# Ablate planted-flaw benchmark
Agent model: `huihui_ai/qwen3-vl-abliterated:8b-instruct` | 26 tools (20 needed, 6 never needed) | 60 fixed tasks (AI-written, not from real users) | 3 repeats

| | Ablate (measured) | Static linter |
|---|---|---|
| Planted defects found (twins, vague, misleading) | 0% | 25% |
| Never-needed bloat tools found | 100% | 0% |
| False alarms on fine tools (of 16) | 0 | 1 |

## Per defect type (recall)
- **twin** (files.search_files, files.find_documents): Ablate 0%, linter 0%
- **vague** (weather.get_air_quality): Ablate 0%, linter 100%
- **misleading** (email.search_inbox): Ablate 0%, linter 0%

False alarms - Ablate: none; linter: ['notes.add_note']

## After slimming (held-out tasks)
Accuracy 100% -> 100% (verdict: no_regression); menu tokens (est.) 4787 -> 1462 (69.5% saved).

Note: a planted defect that a given model happens to handle fine is correctly NOT flagged by a measurement-based tool; a static linter flags it regardless. That is the point of measuring.
