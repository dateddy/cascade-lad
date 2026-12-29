# Wrong decisions of the LLM on new BGL templates, by cause

Written by `scripts/error_causes.py`. Rule: Qwen's first answer alone. Runs: `2026-12-29_bgl_errors_folds`, `2026-12-29_bgl_errors_val`, `2026-12-29_bgl_errors_test`.

| Cause | 7 folds: false alarms / misses | cleared by severity | windows | Validation: false alarms / misses | cleared by severity | windows | Test: false alarms / misses | cleared by severity | windows |
|---|---|---|---|---|---|---|---|---|---|
| Line of a dump | 38 / 0 | 0 | 2 | 14 / 0 | 0 | 9 | 22 / 1 | 0 | 26 |
| User's job or file | 3 / 1 | 2 | 16 | 0 / 0 | 0 | 0 | 4 / 0 | 3 | 329 |
| Retried or corrected | 2 / 0 | 2 | 35 | 1 / 0 | 1 | 0 | 3 / 0 | 3 | 585 |
| Status report | 2 / 0 | 2 | 60 | 4 / 0 | 4 | 35 | 1 / 0 | 1 | 56 |
| Too little context | 4 / 0 | 4 | 66 | 0 / 0 | 0 | 0 | 0 / 0 | 0 | 0 |
| Reads as a fault, label says normal | 41 / 0 | 26 | 440 | 5 / 0 | 2 | 14 | 21 / 0 | 3 | 161 |
| Other | 0 / 0 | 0 | 0 | 0 / 0 | 0 | 0 | 1 / 0 | 1 | 25 |
| **All** | 90 / 1 | 36 | 560 | 24 / 0 | 7 | 56 | 52 / 1 | 11 | 1136 |

False alarms, misses: templates, counted once per fold. Cleared by severity: false alarms that v0.4 removes because the line is not FATAL or FAILURE. Windows: windows that are wrong in the same way and hold such a template; one window can count for several causes.

- **Line of a dump:** A register, counter or heading printed as part of a dump; another line reports the fault.
- **User's job or file:** The line is about a program, file or debugger session of a user.
- **Retried or corrected:** The line itself says that the system retries, corrects or only counts the problem.
- **Status report:** A report of the state of several parts, with alert words in it; no event is reported.
- **Too little context:** The line alone does not say which part failed or whether that matters.
- **Reads as a fault, label says normal:** The line states that a part or service failed, and the administrators did not label it.
- **Other:** None of the above.
