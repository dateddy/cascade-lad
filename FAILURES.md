# Failure log

Every agent mistake the user corrects gets an entry here, newest last, no ids (so two branches can both add entries and merge cleanly). An entry must name a **control**.
Prefer a computational control (script, hook, check that always runs) over a new line of instruction.

Entry format:

```
## <YYYY-MM-DD> · <short title>
- What happened: <observable facts>
- Root cause: <why it was possible>
- Control: <what now prevents it; file or script names>
```

## 2026-12-01 · printed test metrics while choosing the threshold tie rule (D-f7a6)
- What happened: during the full-HDFS PCA run for D-a195 the console output was redirected to a scratch file, but the follow-up check grepped `^OK:`, and the `ex` summary line carries `test.tp/fp/fn/tn/precision/recall/f1`. Test numbers reached the agent's view, against invariant 5 and the task brief. They were not used to pick the rule, which rests on the val-only table.
- Root cause: `ex run` echoes test metrics in its final `OK:` line, so any read of that line leaks them; the check was written by pattern, not by what the line contains.
- Control: none computational yet. Interim rule for any label-sensitive analysis: read only the exit code and the E-id (regex `E-[0-9a-f]{4}`), never the `OK:` line. A wrapper that prints only those two (or an `ex run --quiet-metrics` option) is still to be built.
