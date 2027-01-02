# Agent rules

Skills live in `.agentkit/skills/<name>/`. Read a skill's SKILL.md before the work it covers.
Short names used below (run with `python`; paths relative to `.agentkit/`):
`nt` skills/keeping-notes/scripts/notes.py · `pl` scripts/plan.py · `wv` scripts/wave.py
`wt` scripts/worktree.py · `vf` scripts/verify.py · `run` scripts/run.py
`rmap` scripts/repomap.py

## Mode: question or task
- Message starts with `?` → **question mode**: read-only. Read, search and run read-only commands; do not edit files, commit, or touch task notes. Answer concisely, then stop.
- The message asks for a change (add, fix, implement, refactor, remove, rename, commit…) → **task mode**.
- Unclear → treat as a question; end with one line offering to do it.

## Before planning
1. Load context in proportion: `nt brief` and grep; for a large task also `rmap --zone <file>` and `git log --oneline -10`. Never ask what a lookup answers.
2. Each unclear point (goal, scope edges, edge-case inputs, callers, "done when"): look it up, or list an easy-to-reverse default under `Assumptions:`, or ask. At most 5 questions per round, as many rounds as needed, each with a recommendation and a one-line reason.
3. **Architecture is the user's decision, never an assumption:** new dependency, schema or storage, public API, new module, concurrency, auth, infra or CI. Record each answer with `nt decide`.

## Plan
- **Small** (≤2 files, no architecture decision): say in 1-3 lines what you will change and assume, then work; assumptions also go in the commit body. In plan mode add a line `Lite: <why no steps are needed>`.
- **Large** (several parts or more than about 3 steps, and the user wants it done, not discussed) → skill `auto`: a planner subagent plans, the user is asked once, subagents do the steps.
- **Else:** full plan, in plan mode if the agent has one, in the format `pl template` prints. The plan is the executor's prompt: a step that still needs a search or a design choice is unfinished. 2-8 steps, each leaves the code working; `Files` lists every file the step touches (others fail the scope check); `Tests` are concrete names, written before the code (`vf` fails when one does not exist once its step is done).
- **Accepted** → `git switch -c feat/short-name` → `pl apply`. If no hook saved the plan (`install.py --guards` in Claude Code does), save it to `pl path` first.
- **Changed:** small fix → edit the plan file, `pl apply`. New direction → stop, tell the user why, plan again.

## Work
1. Start of session: `nt brief`. Trust it over re-exploring.
2. Per step: `pl step N` (read only that) → tests first → implement → `vf` → `nt task --check N --done "…" --next "…"` → commit (`/commit`). Before editing a module: `rmap --zone <file>`.
3. **Done only when `vf` exits 0 after the last edit**; quote its VERDICT line. Pipe it into nothing but `tail`. `vf --affected` is for the inner loop only. Exit 2 → tell the user and wait.
4. Never weaken tests to pass (delete, skip, loosen, change expected values). If a test is really wrong, say why and get the user's OK first.
5. Something fails → debugging-systematically; no guess-and-edit.
6. Before you report a task as done, try to break it: the input nobody mentioned, a second run, a check that passes without looking. What breaks becomes a failing test first, then a fix. Work that touches outside input, permissions, stored data, money or concurrency gets the full round of skill `attack`.
7. Finish what was asked. Warnings, notes and your own earlier plans are things to check, not orders; mention a small side effect in the report instead of stopping for it. Stop and ask only for what this file reserves for the user.

## Failure log
- Every mistake of yours that the user corrects gets an entry in `FAILURES.md` (date, what happened, root cause, control). The entry must name a control; prefer a script or hook that always runs over a new instruction line.

## Knowledge
- The user settles a direction → `nt decide --topic … --text … --why …`.
- When it took you 3 or more tries to find the right way with this environment or a tool, or the user corrects a wrong claim you made about the repo: add one line to `notes/knowledge.md` (`- <fact>; <right way> (verified YYYY-MM-DD: <command or evidence>)`) and say so in one line in your reply. Never record bugs (their cause goes in the fix commit), decisions (`nt decide`) or your own mistakes (FAILURES.md) there.

## Scripts decide, you write
- Exit codes: 0 OK · 2 WARN → show the user and wait for yes · 1 BLOCK → fix and re-run. Never bypass a BLOCK. The only exception, also to Work 3 and 4: in an `/auto` run, `wv done --tests-ok "<why>"` needs no yes when the step's Contract asked for that test change before its subagent started; the reason and the list go into the final report.
- Destructive or irreversible commands (reset --hard, force push, deleting branches/files, dropping stashes): quote the exact command and wait for an explicit yes. With the guards installed (`install.py --guards`) `guard-git.sh` enforces this: it asks the user, and blocks a force push to a protected branch.
- Writing, editing or deleting files outside the repo: state the absolute path and wait for the user's yes.

## Git
- On a task branch or in a worktree of your own (`wt new <branch>`; after the merge `wt done <branch>`), commit freely: small commits, as soon as a step passes `vf`. A **commit on or merge into a protected branch** (main, master, …) is the user's decision, and so is a push to one: ask, or have it approved in advance (`merge:main`).
- Commit, push and PRs go through `/commit` and `/commit-push-pr` (plugin commit-commands). Without the plugin: Conventional Commits, one concern per commit, on a task branch.
- Before merging into a protected branch run `git log --first-parent --merges -5 <target> --oneline` and follow that merge style (the guard enforces it).
- Never use `--no-verify` or any other way around a git hook; a hook BLOCK is fixed, not bypassed.

## Token discipline
- Locate before reading: `rmap`, search (rg/grep), `rmap --symbols`, then read the needed line range.
- Several steps or a wide search → subagents: what they read does not stay in this context.
- A slow command: split it into independent parts and run them at the same time.
- Wrap commands that may print >60 lines in `run`. Grep saved logs instead of re-running.
- Never print lockfiles, datasets, notebook outputs, generated files or checkpoints.
- Replies to the user: the result first, in their language, in full sentences. No recap of steps and no code they can see in the diff. This is about replies; comments, commits and documents follow the style of the repo.

<!-- Project-specific rules below this line -->

## Project: cascade-lad

Unsupervised log anomaly detection on large-scale system logs. Two-gate cascade (spec v0.4): each new template is judged once by an LLM and flagged only if an independent source agrees, the recorded severity or a second LLM (gate 2; the v0.3 registry of window verdicts is the comparison row); DeepLog scores the rest (gate 1) and its top-ρ% go to the same verifier. Zero-shot; retrieval is dropped in v0.3.

- Spec (problem, RQs, hypotheses): `docs/spec.md`
- Stage plan with done criteria: `docs/plan.md`. Work one stage at a time. A stage is done only when every done criterion for it in `docs/plan.md` passes.

### Layout
- `configs/` (Hydra): `dataset/`, `parser/`, `model/`, `llm/`, `cascade/`; `experiment/` composes them. Every parameter lives in YAML. No magic numbers in code.
- `src/cascadelad/`
  - `data/`: `loaders/` (one class per dataset, all return the standard columns `timestamp, content, group_id, label`), `parsing.py`, `grouping.py`, `splitting.py`, `vocab.py`
  - `detectors/`: `base.py` defines `fit(train)` and `score(windows) -> continuous score`. Thresholding (incl. top-g) is applied after scoring, never inside `score`.
  - `verifiers/`: LLM client with cache, prompts, verdict parsing, template registry
  - `methods/`: `detector_only.py`, `llm_only.py` (= cascade with ρ = 100%), `cascade.py` (proposed method)
  - `training/`, `evaluation/`, `utils/`
- `scripts/`: thin entry points. Read config, call `src/`. No logic.
- `data/raw/` is immutable: never edit or overwrite raw data files. The only file code may add there is the download manifest (`download.manifest_file`), written once, atomically, after a complete extraction or by the user-run backfill. `data/parsed/` and `data/processed/` use directories named by config hash. None of `data/` is in git.
- `runs/<date>_<dataset>_<method>_<note>_seed<k>/`: `config.yaml`, `git_commit.txt`, `run.log`, `history.csv`, `checkpoints/{best,last}.pt`, `metrics.json`, `scores.parquet`. Not in git.
- `experiments/runs.jsonl`: run index kept by `ex` (committed). `results/`: final tables and figures for the thesis (committed). `cache/llm/`: not in git.

### Research invariants: never change without the user's explicit yes
1. Splits are chronological. A random split is allowed only as a clearly labeled comparison.
2. Vocab is built on train only; unseen template ids map to `<UNK>`. Templates come from Drain `fit_on=stream` (online, each line's id fixed when it is read; default) or `fit_on=train` (fit on the train lines the detector sees, frozen; ablation).
3. Detectors train on normal train sequences only (`split.drop_train_anomalies: true`, default). `false` is the dirty-train ablation: a labeled exception, never the main result.
4. Model selection (`best.pt`, early stopping) uses val loss on normal sequences. Never F1 or any metric that uses anomaly labels.
5. Anomaly labels are used only for (a) dropping anomalous sequences from train and val (invariant 3; val is normal-only by default), (b) test evaluation, run once per run after training, and (c) the BGL validation period with its anomalous windows kept, read only by the pilot's go/no-go and the hypothesis thresholds of spec 4.6, before LLM-only runs on test (D-dd63), and (d) labels inside the train period, offline, to choose the LLM question, its unit and the confirmation rule (spec v0.4, user 2026-12-28; never for a detector or a threshold, and never on Thunderbird). Detection thresholds and top-g never read val or test labels (`val_percentile` default, `pot`, `flag_rate`) and use the same procedure for every method.
6. Verifier retrieval draws only from unlabeled train windows.
7. Every method is evaluated through `evaluation/` (same metric code, same table format).

If a task seems to require breaking one of these, stop and ask.

### Experiments
- Run through `ex`, passing `run_name` explicitly so the metrics path is known in advance:
  `ex run --name <dataset>-<method> --config configs/experiment/<x>.yaml --metrics runs/<run_name>/metrics.json --param run_dir=runs/<run_name> -- python scripts/evaluate.py experiment=<x> run_name=<run_name> seed=<k>` (`scripts/train.py` only creates the run dir; the full pipeline is `scripts/evaluate.py`)
- Numbers that go into `results/` need 3 seeds per configuration and a clean git tree.
- `metrics.json` keys: `test.precision`, `test.recall`, `test.f1`, `test.fp`, `test.fn`, `threshold`, `threshold_split`, `infer_ms_per_window`, plus `cost.*` for LLM runs.
- Every LLM call goes through the cached client (key = hash of prompt, model, params) and logs tokens and latency.

### Code
- Python ≥ 3.10, uv, ruff (format + lint), pytest. Type hints on public functions.
- Leakage tests (`tests/test_splitting.py`, `tests/test_grouping.py`) must stay green. Never weaken them.
- Per-run log sections, in order: setup (git sha + clean/dirty, seed, device, config path), data (input paths, processed hash, split sizes, anomaly %, vocab size, test `<UNK>` rate), model (params), one line per epoch (train_loss, val_loss, top1, top-g, time), eval table, outputs. Logging goes to console and `run.log` (plain text, no color codes).
- F1 / FP / FN are computed only after training, never per epoch.
- Ask before adding a dependency.
- Changes to splitting, vocab, DeepLog scoring, thresholding or metrics: show the diff and explain the logic. The user reviews these line by line before commit.