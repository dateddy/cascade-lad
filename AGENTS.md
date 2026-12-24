# Agent rules

Skills live in `.agentkit/skills/<name>/` — read a skill's SKILL.md before the work it covers.
Short names used below (run with `python`; paths relative to `.agentkit/skills/`):
`nt` keeping-notes/scripts/notes.py · `pl` writing-plans/scripts/plan.py · `vf` verifying-changes/scripts/verify.py
`run` economizing-context/scripts/run.py · `rmap` economizing-context/scripts/repomap.py · `dbg` debugging-systematically/scripts/dbg.py

## Mode: question or task
- Message starts with `?` → **question mode**: read-only. Read, search and run read-only commands; do not edit files, commit, or touch task notes. Answer concisely, then stop.
- Starts with `/task` or `task:` → follow **writing-plans** (Frame first).
- No prefix and the message asks for a change (add, fix, implement, refactor, remove, rename, commit…) → **task mode**.
- No prefix and unclear → treat as a question; end with one line offering to do it.

## Task lifecycle
1. Start of session: `nt brief`. Trust it over re-exploring; read only what it points to.
2. Task → writing-plans: its Frame always runs and asks only about gaps that a lookup cannot close. ≤2 files and no architecture decision → lite path: no plan file, assumptions go in the commit body under `Assumptions:`. Otherwise plan first; after it is accepted: branch (`git switch -c feat/short-name`), save plan, `pl check`, `pl apply`.
3. Per step: `pl step N` → implement → `vf` → `nt task --check N --done "…" --next "…"` → commit (`/commit`). Before editing a module: `rmap --zone <file>`. Inner loop: `vf --affected`; the full `vf` is still required before commit.
4. Done only when `vf` exits 0 after the last edit (never pipe it; the VERDICT line is authoritative). If the guards are installed (`install.py --guards`), their `verify.sh` must exit 0 too. Never weaken tests to pass.
5. Decision settled by the user → `nt decide --topic … --text … --why …`.
6. Something fails → debugging-systematically: `dbg open --layer code|data|llm …`, no guess-and-edit.

## Failure log
- Every mistake of yours that the user corrects gets an entry in `FAILURES.md` (date, what happened, root cause, control). The entry must name a control; prefer a script or hook that always runs over a new instruction line.

## Knowledge
- When it took you 3 or more tries to find the right way with this environment or a tool, or the user corrects a wrong claim you made about the repo: add one line to `notes/knowledge.md` (`- <fact>; <right way> (verified YYYY-MM-DD: <command or evidence>)`) and say so in one line in your reply. Never record bugs (dbg), decisions (`nt decide`) or your own mistakes (FAILURES.md) there.

## Scripts decide, you write
- Exit codes: 0 OK · 2 WARN → show the user and wait for yes · 1 BLOCK → fix and re-run. Never bypass a BLOCK.
- Destructive or irreversible commands (reset --hard, force push, deleting branches/files, dropping stashes): quote the exact command and wait for an explicit yes. With the guards installed (`install.py --guards`) `guard-git.sh` enforces this: it asks the user, and blocks a force push to a protected branch.
- Writing, editing or deleting files outside the repo: state the absolute path and wait for the user's yes.

## Git
- Commit, push and PRs go through `/commit` and `/commit-push-pr` (plugin commit-commands). Without the plugin: Conventional Commits, one concern per commit, on a task branch.
- Before merging into a protected branch run `git log --first-parent --merges -5 <target> --oneline` and follow that merge style (the guard enforces it).
- Never use `--no-verify` or any other way around a git hook; a hook BLOCK is fixed, not bypassed.

## Token discipline
- Locate before reading: `rmap`, search (rg/grep), `rmap --symbols`, then read the needed line range.
- Wrap commands that may print >60 lines in `run`. Grep saved logs instead of re-running.
- Never print lockfiles, datasets, notebook outputs, generated files or checkpoints.
- Replies: lead with the result. No recap of steps, no restating code you just wrote, no filler.
- Reply in the user's language.

<!-- Project-specific rules below this line -->

## Project: cascade-lad

Unsupervised log anomaly detection on large-scale system logs. Two-gate cascade (spec v0.3): a template registry sends windows with an unsettled new template to an LLM verifier (gate 2); DeepLog scores the rest (gate 1) and its top-ρ% go to the same verifier. Zero-shot; retrieval is dropped in v0.3.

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
5. Anomaly labels are used only for (a) dropping anomalous sequences from train and val (invariant 3; val is normal-only by default), (b) test evaluation, run once per run after training, and (c) the BGL validation period with its anomalous windows kept, read only by the pilot's go/no-go and the hypothesis thresholds of spec 4.6, before LLM-only runs on test (D-dd63). Detection thresholds and top-g never read val or test labels (`val_percentile` default, `pot`, `flag_rate`) and use the same procedure for every method.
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