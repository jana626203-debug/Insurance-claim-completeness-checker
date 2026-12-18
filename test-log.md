# Test log

## Part A: automated tests (run with `pytest -v`)

Run on 2026-12-18: **30 tests, 30 passed**. These cover the rule engine, the safety checks on AI output
(using a fake Groq client, so no network is needed) and an app smoke test. Required edge cases are T03 (claim filed before the incident date)
and T01 / T17 (a claim with every document present).

| ID | Type | Test | Result |
|---|---|---|---|
| T28 | App smoke | app starts without data | PASS |
| T29 | App smoke | sample data renders summary and tabs | PASS |
| T30 | App smoke | batch ai run with fake client stores results | PASS |
| T01 | Rule-based | all documents present is complete | PASS |
| T02 | Rule-based | missing documents come from rules table | PASS |
| T03 | Rule-based | filed before incident needs attention | PASS |
| T04 | Rule-based | every policy type uses its own rules | PASS |
| T05 | Rule-based | document aliases and case are matched | PASS |
| T06 | Rule-based | high value claim requires pan card | PASS |
| T07 | Rule-based | unknown policy type needs attention not guessed | PASS |
| T08 | Rule-based | late filing is flagged for review | PASS |
| T09 | Rule-based | bad amount and dates are flagged not crashed | PASS |
| T10 | Rule-based | date formats iso and day first | PASS |
| T11 | Rule-based | rupee symbols and commas in amount | PASS |
| T12 | Rule-based | empty file gives clear error | PASS |
| T13 | Rule-based | wrong columns give clear error | PASS |
| T14 | Rule-based | header only file gives clear error | PASS |
| T15 | Rule-based | duplicate claim ids flagged | PASS |
| T16 | Rule-based | summary numbers computed with pandas | PASS |
| T17 | Rule-based | sample csv has required edge cases | PASS |
| T18 | Rule-based | status never contains decision words | PASS |
| T19 | AI layer (fake Groq client) | redaction removes identifiers | PASS |
| T20 | AI layer (fake Groq client) | only needed fields are sent and redacted | PASS |
| T21 | AI layer (fake Groq client) | valid analysis is accepted and questions kept | PASS |
| T22 | AI layer (fake Groq client) | accusatory or non question items are dropped | PASS |
| T23 | AI layer (fake Groq client) | decision language in summary is rejected | PASS |
| T24 | AI layer (fake Groq client) | invalid json gives clear error | PASS |
| T25 | AI layer (fake Groq client) | message lists all missing docs and fills claim id | PASS |
| T26 | AI layer (fake Groq client) | unsafe or incomplete ai message falls back to template | PASS |
| T27 | AI layer (fake Groq client) | template contains every document and no decision words | PASS |

## Part B: live LLM tests and the ONE prompt change

The only change between prompt versions is `prompts/claim_analysis_v1.txt` (baseline) to `prompts/claim_analysis_v2.txt` (adds explicit
rules: only ask when a timing detail conflicts with the dates, point to the exact detail, allow an empty list, never force a question).

These need a real Groq key, so run them yourself: `python scripts/run_llm_tests.py`. The script fills the table below with real results
(11 inputs, both versions). Then read `tests/llm_outputs_v1.json` / `_v2.json` and write your honest conclusion, including if v2 did not help.

<!-- LLM-RESULTS-START -->
_Not run yet. Run `python scripts/run_llm_tests.py` with `GROQ_API_KEY` set._
<!-- LLM-RESULTS-END -->

### Conclusion (write after running)

_TODO: did v2 help? Which cases changed? Any regressions or false alarms?_
