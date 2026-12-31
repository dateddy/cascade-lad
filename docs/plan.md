# Implementation plan

One branch per stage (`feat/stage-N-<slug>`). Merge into `main` only when every done criterion for the stage passes and `vf` reports PASS. Do not start a stage before the previous one is merged.

Order rule: follow the data flow, and get one thin end-to-end slice working (PCA) before adding DeepLog or a second dataset.

Stages 1–3 are already merged. Their protocol changes go on one branch, `fix/stage-1-3-protocol`, listed under **Follow-up** in each stage. Merge that branch before starting Stage 5.

---

## Evaluation protocol (applies to every stage)

These decisions come from the literature review (Le & Zhang 2022, LogLLM 2025, RAPID 2023, LogPrompt 2023, LogGPT 2023). They keep our numbers comparable with published tables and keep the "no labels" claim defensible.

| Topic | Decision |
|---|---|
| Datasets | HDFS_v1 (session), BGL (main benchmark), Thunderbird first 10M lines (gate 2 only, spec v0.4) |
| Grouping | HDFS: session by `block_id`. BGL / Thunderbird: fixed 100-line, non-overlapping windows |
| Window label | Anomalous if it contains at least one anomalous line; per-line labels are kept |
| Split | Chronological train / val / test. Test = last 20%, so BGL test matches Le & Zhang and LogLLM (≈ 9,427 windows, 817 anomalies). HDFS also runs in `random` mode for comparison with published numbers |
| Train | Anomalous sequences dropped by default (`drop_train_anomalies: true`); `false` is the dirty-train ablation |
| Val | Normal-only by default. The validation period with its anomalous windows kept (`drop_val_anomalies: false`) is a separate dataset, read only by the pilot and the hypothesis thresholds (D-dd63) |
| Thresholds | Detection thresholds never read val or test labels: `val_percentile` (default), `pot`, or `flag_rate`. Hypothesis thresholds (spec 4.6) are set from val labels before LLM-only runs on test (D-dd63) |
| Parser | Drain with `fit_on: stream` (default, template ids assigned online) or `train` (ablation) |
| Metrics | TP/FP/FN/TN, precision, recall, F1, specificity, MCC, AU-PR, flag rate, recall at flag rate 10% / 20%, Spec_flag, Rec_flag and J (table "Symbols and metrics" in spec 2, D-6dfb), bootstrap 95% CI (by calendar day on BGL, D-76fa) |
| Seeds | 3 per configuration, reported as mean ± std. On BGL replicate i of the cascade pairs detector seed i with LLM run i (D-205e) |
| Baselines | always-anomaly, unseen-sequence, keyword on a new template, PCA, DeepLog, detector + filter, routing-only (D-53d4). Published numbers are added as rows marked "reported", with source |

---

## Stage 0: Repo skeleton and run infrastructure
**Files:** `pyproject.toml` (uv), `.gitignore` (`data/`, `runs/`, `cache/`), `README.md` (`uv run` commands for test, lint, format, data), `src/cascadelad/__init__.py`, `src/cascadelad/utils/seed.py`, `src/cascadelad/utils/run.py` (create run dir, save config snapshot + git sha with clean/dirty flag, set up logging to console + `run.log`), `src/cascadelad/detectors/base.py` (interface only), `configs/` Hydra skeleton, `scripts/train.py` (minimal).

**Done when:**
- `python scripts/train.py experiment=dummy run_name=dummy` creates `runs/dummy/` with `config.yaml`, `git_commit.txt`, `run.log`, and the log prints the `[setup]` section.
- `vf` passes (ruff + an empty pytest suite).
- `detectors/base.py` interface is fixed so the DeepLog model can be written in parallel.

## Stage 1: Download and load data
**Files:** `scripts/download_data.py` (Zenodo record 8196385, checksum, unzip to `data/raw/<dataset>/`), `src/cascadelad/data/loaders/base.py` (interface + registry), `data/loaders/hdfs.py`, `configs/dataset/hdfs.yaml` (includes `max_lines`, default `null` = all lines; the 100000-line development slice is `configs/experiment/prepare_hdfs_dev.yaml`, D-346d). `[data]` prints `max_lines`; slice metrics are never main results (D-c83f).

**Dataset:** HDFS_v1 only.

**Done when:**
- The loader returns a DataFrame with exactly `timestamp, content, group_id, label`.
- Block labels from `anomaly_label.csv` are joined correctly (test with a few known block ids).

**Follow-up (`fix/stage-1-3-protocol`):**
- Each loader declares `label_granularity: "line" | "group"`. `label` holds the per-line label where the dataset provides one (BGL, Thunderbird) and the block label broadcast to every line otherwise (HDFS).
- `content` keeps the raw message with parameter values; no templating or masking happens in the loader.

**Follow-up done when:**
- **S1-1** HDFS loader output: columns exactly `timestamp, content, group_id, label`; dtypes `datetime64`, `str`, `str`, `int8` with values in {0, 1}.
- **S1-2** `HDFSLoader.label_granularity == "group"`; every line of a block carries that block's label (checked on a sample of blocks).
- **S1-3** Fixture line `Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106` → `content` still contains the block id and the IP.
- **S1-4** Output is sorted by `timestamp` (stable, so lines with equal timestamps keep file order); the number of raw file lines read is `<= max_lines`. A line with several block ids gives one row per block id, so `len(df)` can exceed `max_lines`; the number of extra rows is logged.

## Stage 2: Log parsing
**Files:** `src/cascadelad/data/parsing.py` (Drain wrapper, cache to `data/parsed/<hash>/`), `configs/parser/drain.yaml`.

**Done when:**
- On `HDFS_2k.log` (loghub repo), output templates agree with `HDFS_2k.log_structured.csv` for a high share of lines (report the share).
- A second run reports a cache hit and does not re-parse.

**Follow-up (`fix/stage-1-3-protocol`):**
- `configs/parser/drain.yaml` gets `fit_on: stream | train`.
  - `stream` (default, D-fc1a): one Drain instance reads all lines in time order, without deduplicating first. Each line's `template_id` is the cluster id returned by `add_log_message()` for that line, recorded at that moment and never recomputed, so later lines cannot change the ids of earlier ones.
  - `train` (RQ4 parser ablation, D-fc1a): Drain learns on the normal train lines only, then is frozen; val/test lines are matched without changing the tree (`match()` in drain3), and unmatched lines get `<UNK>`.
  - The vocab is built from train only in both modes, so a template first seen in val/test maps to the vocab `<UNK>` either way.
- Parsing adds `template_id` and `template` columns; `content` stays unchanged.
- The choice of `fit_on` is printed in the `[data]` log section.
- Processed outputs keep `group_id` and each line's position in the stream, so a `stream` run and a `train` run on the same split can be joined line by line. RQ4 uses this to count test lines that are `<UNK>` under `train` but in-vocab under `stream` (anomalies stream absorbs into known templates), and windows flagged only under `train` (extra windows sent to the LLM).

**Follow-up done when:**
- **S2-1** Parsing adds `template_id` and `template`; `content` is byte-identical before and after parsing.
- **S2-2** The `[data]` log prints `fit_on`.
- **S2-3** `fit_on=stream`: on `HDFS_2k` split 70/30 in time order, the `template_id` of every train line is the same whether Drain parses the train part alone or the full stream.
- **S2-4** `fit_on=train`: the number of clusters after parsing val/test equals the number after train; unmatched lines get `template_id = "<UNK>"` (string, the `unk_token`). Template ids stay strings (`"E<cluster_id>"`), separate from the integer vocab ids.
- **S2-5** The cache key includes `fit_on` and the Drain parameters; with `fit_on=train` it also includes the fit mask, i.e. which lines Drain is fitted on (D-6f30, D-6c03). Changing any key part gives a cache miss; with `fit_on=stream`, changing only the split ratios gives a parse cache hit.
- **S2-6** For the same split, the `stream` and `train` outputs join one-to-one on (`group_id`, line position); on `HDFS_2k` the join covers every test line and the count of lines `<UNK>` under `train` but in-vocab under `stream` is printed.

## Stage 3: Grouping, splitting, vocab
**Files:** `data/grouping.py`, `data/splitting.py`, `data/vocab.py`, `scripts/prepare_data.py`, `tests/test_splitting.py`, `tests/test_grouping.py`. Write the tests first.

**Done when:**
- `data/processed/<hash>/{train,val,test}.parquet` and `vocab.json` exist.
- Leakage tests pass: every test timestamp is later than every train timestamp; vocab is built from train only; train contains no anomalous sequence.
- The `[data]` log section prints split sizes, anomaly %, vocab size and test `<UNK>` rate.

**Follow-up (`fix/stage-1-3-protocol`):**
- `split.mode: chronological | random`. For session data (HDFS), chronological order uses each session's start time, and the leakage test checks `max(train session start) < min(test session start)` instead of comparing every timestamp. `random` exists only to compare HDFS against published numbers.
- `split.drop_train_anomalies: true` (default). With `false`, train keeps anomalous sequences; the `[data]` section reports how many.
- Val is the chronological slice right after train, with anomalies dropped by default (normal-only). Thresholds never read val or test labels.
- Window datasets (BGL, Thunderbird) use fixed 100-line, non-overlapping windows (step 100). A window is anomalous if it contains at least one anomalous line; per-line labels are stored with each window.
- The `[data]` section prints anomaly counts as well as percentages for every split.

**Follow-up done when:**
- **S3-1** `split.mode=chronological`: for window data, every val/test line timestamp ≥ the last train timestamp; for session data, `max(train session start) < min(val session start)` and the same for val → test.
- **S3-2** `split.mode=random`: the same seed gives the same split; a different seed gives a different split.
- **S3-3** `drop_train_anomalies=true` → train has 0 anomalous sequences; `false` → no rows are removed and the `[data]` section reports the train anomaly count.
- **S3-4** Val is normal-only by default (0 anomalies); test keeps its natural anomaly ratio.
- **S3-5** Windows: every window has exactly 100 lines (the incomplete last window is dropped and its count is logged); window label = max of its line labels; the stored per-line label list has length 100; no window crosses a split boundary.
- **S3-6** Vocab is built from train only; ids for `<PAD>` and `<UNK>` are reserved; the test `<UNK>` rate printed in `[data]` matches a direct recount.
- **S3-7** The `[data]` section prints absolute counts and percentages for every split.

## Stage 4: Evaluation module
**Files:** `evaluation/metrics.py`, `evaluation/report.py` (shared metric table), `evaluation/cost.py` (timers; token counting later), `tests/test_metrics.py`.

**Metrics:** TP/FP/FN/TN, precision, recall, F1, specificity, MCC, AU-PR (from scores), flag rate, recall at flag rate 10% and 20%, circular block bootstrap 95% CI for F1 and recall (1,000 resamples, fixed seed, block length ceil(n^(1/3)) by default), shown in a separate CI table.

**Done when:**
- **S4-1** On hand-made arrays, TP/FP/FN/TN, precision, recall, F1, specificity and MCC match hand-computed values to 1e-9; TP+FP+FN+TN = n.
- **S4-2** Edge cases do not raise: no positive predictions → precision = 0, recall = 0; all-positive predictions → specificity = 0.
- **S4-3** AU-PR equals `sklearn.metrics.average_precision_score` on random scores.
- **S4-4** `flag_rate` = predicted positives / n; `recall_at_flag_rate` uses tie-aware expected recall over the top `ceil(rate * n)` scores, so it does not depend on row order and constant scores give recall = rate.
- **S4-5** Bootstrap CI with a fixed seed is deterministic and satisfies lower ≤ point estimate ≤ upper.
- **S4-6** The metric table matches a stored snapshot and prints in the agreed format.

**Decisions (Stage 4):** AU-PR in numpy, sklearn dev-only (D-f043); table format (D-c59c); parameters in `configs/evaluation/default.yaml` (D-9318); percentile bootstrap CI without clamping (D-bd43), resampled in circular blocks over the chronological test order (D-b6c5); `recall_at_flag_rate` is the tie-aware expected recall over `ceil(rate * n)` windows (D-09bd, replaces D-a7b6); CI keys in `evaluate()` and a separate CI table (D-5a19); the paired bootstrap of the F1 difference (spec 4.4) is implemented here in `metrics.py` (D-e726); multi-seed std uses ddof=1 (D-e411).

## Stage 5: Detector interface + PCA (first number)
**Files:**
- Detectors: `detectors/registry.py` (`register_detector`, `get_detector`), `detectors/pca.py`, `detectors/always_anomaly.py`, `detectors/unseen_sequence.py`.
- Thresholds: `evaluation/thresholds.py` (`val_percentile`, `flag_rate`, `compute_threshold`, `compute_decision` with the tie rule D-f7a6, `apply_threshold`), `evaluation/pot.py` (registers itself in `thresholds.py`).
- Methods: `methods/detector_only.py` (score, then threshold, then evaluate), `methods/outputs.py` (`metrics.json` dict and `scores.parquet` frame), `methods/pipeline.py` (baselines + PCA in one table; writes the run outputs).
- Configs: `configs/threshold/{val_percentile,flag_rate,pot}.yaml`, `configs/model/pca.yaml`, `configs/baselines/trivial.yaml`, `configs/experiment/baseline_hdfs_pca.yaml`, `configs/experiment/baseline_hdfs_pca_dev.yaml` (100k-line smoke slice).
- Entry point: `scripts/evaluate.py` (thin: config, `prepare`, `load_split`, `run_pipeline`).

**Threshold policy:** `val_percentile` (default, on normal-only val), `pot`, or `flag_rate`. Threshold functions see scores only, never labels. The method and value are saved in `metrics.json`.

**Trivial baselines:** `always_anomaly` flags every window. `unseen_sequence` flags a window if its template sequence never occurs in train. Both appear in the same metric table as PCA.

**Note:** PCA trained on anomaly-free train is reported as normal-only, not fully unsupervised.

**Done when:**
- **S5-1** Threshold functions accept only scores and config; a test asserts that their signature has no label argument.
- **S5-2** `val_percentile=99` flags 1% ± 0.2% of val on synthetic scores; `flag_rate=0.1` flags 10% ± 1% of a test set drawn from the same distribution; `pot` returns a finite threshold above the val median.
- **S5-3** `always_anomaly`: recall = 1 and specificity = 0 on any test set.
- **S5-4** `unseen_sequence`: a window identical to a train window scores 0; a window with an unseen template sequence scores 1 (fixture).
- **S5-5** PCA scores are identical across two runs.
- **S5-6** One `ex run …` command runs the whole pipeline on the 100k-line slice and writes `metrics.json` (with threshold method and value), `scores.parquet`, the metric table in the `[eval]` section of `run.log` (followed by `[outputs]`), and appends exactly one line to `experiments/runs.jsonl`.

**Decisions (Stage 5):** evaluation unit is the group (D-6141); trivial baselines decide by a fixed rule `score > 0.5`, `threshold_method: rule` (D-47fc); PCA input is the TF-IDF count vector, score SPE (D-58a7); POT by method of moments in numpy (D-a3c4); one `ex run` evaluates PCA plus the trivial baselines in one table, baselines under `baselines.<name>` in `metrics.json` (D-d181).

## Stage 6: DeepLog
**Files:** `detectors/deeplog.py` (model + continuous score from the probability of the actual next key), `training/trainer.py` (loop, early stopping on val loss, `best.pt` / `last.pt`, `history.csv`, resume), `configs/model/deeplog.yaml` (defaults from the paper: h=10, g=9, 2 layers, 64 units), `detectors/base.py` (optional hooks `attach_run_dir` and `diagnostics`, which feed `n_outside_topg` / `n_unk` to `scores.parquet`).

**Window score:** `deeplog.window_score: min_prob | count_outside_topg`. The binary decision goes through the threshold policy from Stage 5, not a hard-coded top-g, so the later ρ sweep can reuse it.

**Diagnostics:** `scores.parquet` stores, per window, how many keys fell outside top-g (`n_outside_topg`) and how many were `<UNK>` (`n_unk`). This is needed later to count windows flagged only because of unseen templates.

**Done when:**
- **S6-1** Training overfits a tiny batch (loss falls below 0.05 within 200 steps).
- **S6-2** Early stopping stops after `patience` epochs without val-loss improvement.
- **S6-3** Resuming from `last.pt` gives the same next-epoch val loss as an uninterrupted seeded run, within 1e-4.
- **S6-4** Both `window_score` modes give a higher score to a window with one key replaced by `<UNK>` than to its unmodified copy.
- **S6-5** `<UNK>` is never inside top-g; `scores.parquet` has `n_outside_topg` and `n_unk`, with `n_unk <= n_outside_topg`.
- **S6-6** (Recorded check, not a unit test) Reproduction check (spec Section 4.4, D-0a1b): full HDFS with `split.mode=random`, top-g rule with g chosen by test F1 over g = 2…10 as in LogADEmpirical: F1 within ±0.05 of the published 0.908 (P 0.835, R 0.994; Le & Zhang 2022, Table 4). Diagnostic only, never in `results/` tables. The label-free result (default threshold) and the chronological result are logged next to it.
- Val top-g accuracy on normal sequences is close to what the DeepLog paper reports.
- The user has reviewed the model and scoring code line by line. (done 2026-12-10, D-7d60)

## Stage 7: Scale up
- Full HDFS_v1 in both split modes; record parse and train time.
- BGL: only `data/loaders/bgl.py` + `configs/dataset/bgl.yaml`, using fixed 100-line windows. If anything outside the loader and config must change, revisit stages 1–3. Reference: DeepLog P 0.166 / R 0.988 / F1 0.285 (LogLLM), F1 0.426 (Le & Zhang).
- ~~Thunderbird (optional, if time allows): first 10M lines, same windowing; only `data/loaders/thunderbird.py` + config.~~ Dropped in spec v0.3 (D-086d).
- 3 seeds per configuration; `scripts/aggregate_results.py` writes mean ± std tables to `results/tables/`.
- Baseline table rows: always-anomaly, unseen-sequence, PCA, DeepLog. Published numbers (LogLLM, NeuralLog, LogRobust, RAPID) are added as rows marked "reported", with source.

**Done when:**
- **S7-1** BGL loader: `label_granularity == "line"`; lines whose first field is `-` get label 0, others 1 (checked on fixture lines).
- **S7-2** BGL test split ≈ 9,427 windows and ≈ 817 anomalies (±2%), with actual values logged. The tolerance is there because the papers do not say how they handle the last incomplete window.
- **S7-3** `aggregate_results.py` writes mean ± std and fails if any configuration has fewer than 3 seeds.
- **S7-4** "Reported" rows carry a source column and are never averaged with our own runs.
- **S7-5** (If Thunderbird is added) Same checks as S7-1; the test anomaly count is printed and the table shows a bootstrap CI.
- A baseline table (always-anomaly, unseen-sequence, PCA, DeepLog × HDFS, BGL, chronological split, 3 seeds) exists in `results/tables/`. Target: end of November 2026. **Done 2026-12-10** (`results/tables/{hdfs,bgl}.md`; runs, timings and findings in `docs/stage7_baselines.md`). Reported rows are the numbers LogLLM publishes in its Table II (D-41ad). Thunderbird (S7-5) was not done.

---

## Stage 7 follow-up: gate-1 diagnostics (D-8206)
The three DeepLog BGL runs already hold `scores.parquet` with val and test rows and the columns `n_outside_topg` and `n_unk`, so a first look needs no model run. Those runs trained with `end_token=true`, against D-a402, so DeepLog BGL was retrained with `end_token=false` (3 seeds, `2026-12-22_bgl_deeplog_noend_seed{0,1,2}`, D-85ea). The logged D7-1 rows score the new checkpoints through the score-only path of D7-0.

**Files:** `scripts/evaluate.py` and `methods/pipeline.py` (option to load `checkpoints/best.pt` from an earlier run and score without training).

**Done when:**
- **D7-0** Score-only path: on each BGL DeepLog run (Stage 7 and the retrained runs of D-85ea), loading its `best.pt` and scoring reproduces that run's `scores.parquet` exactly. Gate 1 in Stage 9 uses the same path (spec 6.1). **Done 2026-12-22**: identical on all 6 runs (E-4f04, E-4c02, E-0feb; E-2186, E-646c, E-a72f).
- **D7-1** DeepLog BGL with `window_score=count_outside_topg` (3 seeds) is a logged run through `ex` and an added row in `results/tables/bgl.md`; the Stage 7 `min_prob` row is unchanged (D-3500) and the retrained runs are an added row, `deeplog_noend` (D-85ea). **Done 2026-12-22**: E-e66d, E-cfcc, E-daa5; the table only gained rows.
- **D7-2** Detector-only P, R, F1 and realized test flag rate on BGL for val flag-rate targets 1, 2, 3, 5 and 10% are written as a diagnostic table, with the tie-rule comparison (`>` or `>=`) chosen for each target. Diagnostic only, never a main row. **Done 2026-12-22**: `results/diagnostics/bgl_deeplog_flag_rate_sweep.md`. The same sweep on windows without `<UNK>` (D-700e) is in `results/diagnostics/bgl_deeplog_gate1_known_windows.md`; findings are in `docs/stage7_baselines.md`.

## Stage 8: LLM verifier, smoke test and pilot
**Files:** `src/cascadelad/verifiers/client.py` (cached client: key = hash of provider, model, prompt and params; stores the raw response, tokens, latency and time; API key read from the environment only), `verifiers/prompt.py` (window → numbered content lines, timestamps and headers removed, consecutive repeats collapsed to `[×n]`; one neutral prompt for gate 1, gate 2 and LLM-only, D-280c), `verifiers/verdict.py` (JSON parsing, one retry with a format reminder, then `format_error = true` with the window flagged), `configs/llm/qwen3_5_9b_openrouter.yaml` (main), `configs/llm/qwen3_5_9b.yaml` (DeepInfra without the gateway), `configs/llm/llama3_1_8b.yaml` (fallback), `verifiers/windows.py` (window selection and prompts, without labels), `verifiers/runner.py` (runs the verifier on a list of windows; `verdicts.jsonl`, `metrics.json`), `scripts/verify_windows.py` (thin entry point: probe, smoke; later pilot and LLM-only), `verifiers/contamination.py` and `scripts/contamination_check.py` (S8-5).

**Model (D-0d09, D-1e64, D-b744):** `Qwen/Qwen3.5-9B` on DeepInfra, called through OpenRouter pinned to DeepInfra's bfloat16 endpoints with fallbacks off; a response from another provider raises an error and is not cached; thinking off, temperature 0, JSON output mode, `max_tokens` 512. If the provider fails: Together, same model, and the whole experiment is rerun (never mix providers). Fallback model: Llama 3.1 8B Instruct, only when Qwen itself fails K2 (spec 10.2). The API key lives in an environment variable or the gitignored `.env`, never in configs, logs, run directories, cache keys or cache records.

**Done when:**
- **S8-1** Client: a second call with the same provider, model, prompt and params is served from `cache/llm/` with no API call (test with a fake transport), and a change in any of the four is a cache miss; each record holds the raw response, tokens, latency and time; neither key nor record holds a secret (D-21ca); tokens and latency are logged per call; a missing API key fails with a clear error before any call; a network or HTTP error is retried, is not a verdict and is not cached (D-f18d); a response that still contains reasoning raises an error (D-1e64).
- **S8-2** Prompt: on fixture windows, lines are numbered, timestamps and header fields are removed, parameter values are kept, and consecutive identical lines become one line with `[×n]`.
- **S8-3** Verdict: valid JSON with `verdict` in {normal, anomalous, uncertain} is accepted; invalid output gets exactly one retry with a format reminder; after a second failure the window is flagged with `format_error = true`, distinguishable from an LLM answer of `uncertain` (D-f18d).
- **S8-4** (Recorded check) Smoke test (D-5c2b) on 150 windows of 100 lines from the first 100,000 lines of BGL: the 50 with the longest prompts and 100 random ones with a fixed seed; no label is read. Prompt tokens, output tokens, latency and format errors logged; thinking confirmed off. The model, provider, precision and date go to the decision log. Thinking cannot be turned off, or more than 3 of 150 format errors → K2, switch to the fallback model. **Done 2026-12-23** (E-a4ed, D-675c): 0 of 150 format errors, 0 reasoning tokens, no K2.
- **S8-5** (Recorded check) Contamination check: 200 lines per dataset, first half given, exact-match rate of the completion reported (spec 4.4). **Done 2026-12-23** (E-d1f5, E-279d, D-1054): 0 of 133 BGL lines and 0 of 200 HDFS lines with a new number match, so R7 is not triggered (limit 5%, D-8b3f).
- **S8-6** New-template rule (spec 3.5, D-d13b): one function returns N(S) for a window from the template ids, the template texts and the train texts T(e). Unit tests: an id not in V is new; a known id whose text was seen in train is not; a known id with a text not seen in train is new and is keyed by (id, text). Ids and texts come from `data/parsed/`, joined on `line_pos`; the code lives in `verifiers/`, not `data/` (D-fc18). On BGL it gives 902 windows on the validation period and 4,941 on test (recorded check). **Done 2026-12-25** (E-4a81, E-d6a1): 902 (842 new ids, 60 widened only) and 4,941 (4,897 + 44), enforced by `expected` in the configs; HDFS test has 726 of 115,013 (E-35d9).
- **S8-7** Pilot dataset (D-55cc, D-dd63): the BGL validation period with `drop_val_anomalies: false`, under its own processed key. A test asserts that no detector, detection threshold or prompt reads it. **Done 2026-12-25** (E-4401, D-b897): processed key `5b2a87e4694e0126`, vocab byte-identical to the main split; `run_pipeline` refuses to train on it.
- **S8-8** Interval by day (D-76fa): `bootstrap_ci` and `paired_bootstrap_diff` accept a cluster label per window (the calendar day of its first line) and resample whole clusters. With one window per cluster it reduces to the iid bootstrap. J gets the same interval. Stage 7 interval columns stay and are marked as block intervals. **Done 2026-12-25** (D-8981): resamples in which J is undefined are left out and counted.
- **S8-9** Baselines without an LLM (D-53d4): the keyword rule of spec 4.3 on line content, detector + filter, and routing-only, each a logged run on the validation period and on test for BGL, and on test for HDFS. They replace the exploratory figures of spec v0.3.5. **Done 2026-12-25** (E-4a81, E-d6a1, E-35d9; one run covers seeds 0, 1, 2): F1 on BGL validation / BGL test / HDFS test is 0.8443 / 0.6110 / 0.5073 for the keyword rule, 0 / 0 / 0.8400 for detector + filter (on BGL DeepLog's threshold is 1.0 and flags nothing), 0.7994 / 0.2783 / 0.8400 for routing-only. Full tables (precision, recall, F1, intervals): `results/tables/{hdfs,bgl}.md`.
- **S8-10** (Recorded check) Pilot (D-55cc, replaces the sample of D-77c2): the verifier runs on all 902 new-template windows of the BGL validation period. The neutral prompt v2 is committed and logged before the run (D-0f41); window labels are joined only by the evaluation step, after every verdict is written. Reported: false positives cleared and true positives lost (counts and shares), J with its 95% CI by day, J with each of the five largest groups of equal N(S) left out, F1 against routing-only and the keyword rule on the same windows, verdict shares, format errors, calls and tokens. K3 (D-5d8a as changed by D-55cc), recorded in the decision log on 2027-01-04: go if the lower CI bound of J > 0; no-go if J ≤ 0; otherwise LLM-only runs on the full BGL test split, after the hypothesis thresholds are fixed, and the same rule decides on its new-template windows, where a CI of J that still contains 0 is a no-go. After the pilot the prompt changes only for output format. **Run 2026-12-25** (E-7db6, evaluation E-313c), K3 = go with caveats (D-30a9): 896 of 902 verdicts are anomalous; 5 of 275 false positives cleared, 1 of 627 true positives lost; J = 0.0166, 95% CI by day [0.0006, 0.0767], so the rule's outcome is go. The lower bound is within bootstrap noise of 0: over bootstrap seeds 0 to 19 it runs from -0.0002 to 0.0016 and is not above 0 for 9 of them (check after the result, not part of the rule), and it is below 0 with the largest group left out. F1 0.8221, against routing-only +0.0019 [-0.0009, 0.0060], against the keyword rule -0.0228 [-0.0495, -0.0032]. 0 format errors, 902 calls (750 sent, 152 from the cache), 2.31M prompt tokens, 0.19 USD.

## Stage 9: Two-gate cascade
**Files:** `src/cascadelad/verifiers/registry.py` (template states and counters, keyed by the Drain id, or by (Drain id, text) for a widened template, D-d13b), `verifiers/judgements.py` (stored verdicts → cited lines as window offsets), `methods/cascade.py` (routing, gate 1 with ALLOWED events deleted, causal replay), `methods/cascade_run.py` with `scripts/replay_cascade.py` (replays every policy and seed, reads no label), `evaluation/cascade_eval.py` with `scripts/evaluate_cascade.py` (the only place that joins labels, D-225d), `methods/llm_only.py`, `configs/cascade/two_gate.yaml` (K = 3, A = 3, U = 3, cited templates only, and the policy grid), `configs/experiment/replay_bgl_val.yaml` and `evaluate_replay_bgl_val.yaml` (replay on the pilot's verdicts), `verify_bgl_test.yaml` (LLM-only on BGL), the cascade and the policy grid on BGL, and the cascade on HDFS. Gate 1 loads trained checkpoints through the score-only path (D7-0): on BGL the `end_token=false` runs `2026-12-22_bgl_deeplog_noend_seed{0,1,2}` (D-85ea), on HDFS the Stage 7 runs. Spec 3.5 is the reference for every rule.

**Done when:**
- **S9-1** Registry (unit tests, D-f17c as changed by D-b2fe and D-3d01, D-f18d): K normal verdicts on K different normalized windows → ALLOWED; A anomalous verdicts on A different normalized windows that cite a line of the template → FLAGGED; the same normalized window counted twice counts once, for all three counters; an anomalous verdict that cites no line of the template leaves it unchanged; the counter that reaches its limit first settles the template; U uncertain verdicts on U different normalized windows → ESCALATED; uncertain counts toward neither K nor FLAGGED; a format error changes no counter and no state, the uncertain counter included. **Tests:** `test_s9_1_*` in `tests/test_registry.py`, `test_judgements.py`, `test_cascade.py`.
- **S9-2** Causality (D-12a4): the registry starts empty at the test start; a verdict changes only windows that start later; decisions are identical when LLM calls complete in a shuffled order. **Tests:** `test_s9_2_*` in `tests/test_cascade.py` (later verdicts change no earlier decision), `test_llm_parallel.py` (records in window order) and `test_cascade_e2e.py` (the whole chain with shuffled calls).
- **S9-3** Routing (D-8083, D-d13b): one fixture per route, a widened template included — FLAGGED or ESCALATED template → flagged with no call; NEW or PENDING template → LLM decides the window; only known or ALLOWED templates → gate 1. **Tests:** `test_s9_3_*` in `tests/test_cascade.py`.
- **S9-4** Gate 1 (D-c442): the score of a window equals DeepLog's score on the same window with ALLOWED events deleted; an emptied window scores 0 and is not flagged; events of an ALLOWED widened template are kept; emptied and shortened windows are counted in the `[eval]` section. **Tests:** `test_s9_4_*` in `tests/test_cascade.py`, `test_cascade_run.py`, `test_cascade_eval.py`; the counts on BGL need a logged run.
- **S9-5** Gate-1 threshold (D-700e): the quantile reads only val windows without a new template (test asserts it); the threshold function still takes no label argument (S5-1). **Tests:** `test_s9_5_*` in `tests/test_cascade_run.py`; every replay also stops unless its threshold equals the S8-9 run's.
- **S9-6** Cost (D-3500): `metrics.json` holds `cost.*` with LLM calls and tokens with and without the registry and cache; LLM-only counts one call per window before the cache; tokens per log line and verdicts that updated no counter are reported (D-d589). **Tests:** `test_s9_6_*` in `tests/test_llm_cost.py`, `test_cascade_run.py`, `test_cascade_e2e.py`; a gate-1 window without a stored verdict counts as a call without tokens (D-2124). The tokens of LLM-only need the LLM-only run on test (S9-8).
- **S9-7** Metrics: stage-2 counts (false positives cleared, true positives lost), verdict shares, format-error rate, evidence precision and Hit@k on BGL, templates per final state, templates wrongly allowed and wrongly flagged and the windows they decide wrongly (evaluation only), the trivial explainer next to evidence precision and Hit@k (D-8f35), routing-only and no-registry control rows, results with the five largest groups left out (D-76fa), and the sensitivity row with uncertain read as normal. **Tests:** `test_s9_7_*` in `tests/test_cascade_eval.py` (hand values), `test_cascade.py` and `test_cascade_e2e.py` (fake verifiers); the values need a logged run.
- **S9-8** (Recorded checks, in this order) The policy grid replayed on the pilot's verdicts; the hypothesis thresholds Δc, Δr, k and Δ₄ (spec 4.6) recorded in the decision log (D-dd63); LLM-only on the full BGL test split; runs 2 and 3 on its new-template windows, with the run index in the cache key, and the agreement between runs (D-205e). **Changed 2026-12-28 (D-2dfb):** LLM run 1 only; runs 2 and 3 and the agreement are dropped. **Scored 2026-12-29** (E-0aa8): H4 fails (spec 2, RQ4).
- **S9-9** (Recorded checks) Cascade on BGL over the 3 replicates at the main setting; the policy grid of spec 4.4 (replay, no new call; **scored 2026-12-29**, E-0aa8); the gate-1 ρ grid as a diagnostic; the cascade on HDFS on every gate-1 flagged session that the filter leaves, against detector + filter (D-102f; dropped if K4 triggers).
- **S9-10** (Recorded check, required) A2′ on BGL (D-c7a2, scope changed by D-f188): gate 2 of v0.4 with every earlier window as known history (`template_gate.drop_known_anomalies: false`), on the folds, validation and test. DeepLog is not retrained and the v0.3 cascade is not run under A2′. Reported as an ablation, never as the main result. **Done 2026-12-29** (E-5772, E-b042, E-978f): v0.4 F1 0.591 / 0.166 / 0.877, against 0.958 / 0.970 / 0.972 under A2; `results/tables/v04_a2prime.md`.
- The user has reviewed `registry.py` and the routing and replay code in `cascade.py` line by line.

## Stage 11: Template-level gate 2 (spec v0.4) and Thunderbird
Runs before Stage 10; its results are the main results of the thesis, and Stage 9 provides the comparison row. Spec 3.5.1 is the reference for every rule.

**Files:** `verifiers/severity.py` (severity per line, read outside `data/` so that no processed cache key changes), `verifiers/template_judge.py` and a new prompt version (three classes, one token, log-probabilities), `methods/template_gate.py` (confirmation rules and window labels), the severity rule in `methods/gate_baselines.py`, `evaluation/rolling.py` (rolling folds), `data/loaders/thunderbird.py` with `.tar.gz` download and a 10M-line slice, configs for the two local models.

**Done when:**
- **S11-1** Severity: the reader returns one value per line of the standard frame, in its order (test with lines out of time order and equal timestamps); a dataset without the field is an error, never an empty column.
- **S11-2** Severity rule: unit tests for FATAL, FAILURE, ERROR and a widened template; the row is written by the same code as the keyword row.
- **S11-3** Judge: each new template causes exactly one call, on its first line; the prompt holds neither the severity nor a hint that the template is new; probabilities are rescaled over A, B and C; ties go to A; an answer without A, B or C is a format error and flags the template.
- **S11-4** Confirmation rules (none, own confidence, same model again, second model, severity, both): one fixture per rule; no rule takes a label argument.
- **S11-5** Causality: the label of a window does not change when any later line changes (test by truncating the log).
- **S11-6** Local model: a weight file with another SHA-256 stops the run; 50 templates asked twice give the same answer. Checked 2026-12-28 on 40 lines per model, asked in two orders: equal probabilities.
- **S11-7** Rolling folds: known templates of a part come only from normal windows of earlier parts (leakage test).
- **S11-8** Thunderbird: archive checked by md5; the slice holds the first 10,000,000 lines; the line count matches spec 5.2; no BGL or HDFS cache key changes.
- **S11-9** (Recorded checks) Training folds and validation re-run through `ex`; they replace the exploratory table in spec 4.3. Then prompt, models, rules and code are frozen in one commit. **Runs done 2026-12-28** (E-f6a3, E-3463, E-b31d, E-51bc; E-51bc repeated as E-6055 on a clean git tree, equal results); frozen at a06d466 after the user merged PR 6.
- **S11-10** (Recorded checks) Answers for BGL test and Thunderbird stored before a label is joined; then tables G and H, once. BGL test labels only with the user's explicit yes (D-2dfb); the v0.3 row uses LLM run 1 only. **Thunderbird, first 10M lines, done 2026-12-28** (E-67f8): two models 0.002, same model again 0.018, so H4-T fails there (spec 4.3). **BGL test answers stored 2026-12-28** (E-9f5e, 663 templates, no test label read); lines 160M–170M of Thunderbird done 2026-12-28 (E-8c4a, D-48c6): two models 0.237, same model again 0.078, own confidence 0.361. **BGL test labels opened 2026-12-28** (E-3e7d for table G, E-3645 for the counts per template, same stored predictions, D-ad4d): v0.4 0.972, severity 0.949, v0.3 0.500; H1-T, H1-S and the BGL part of H4-T hold, H2-T fails on LLM calls. **Second part of table H, 70/10/20 split of Thunderbird, done 2026-12-29** (E-310a, E-4005): two models 0.026 on the first 10M lines and 0.122 on lines 160M–170M (spec 4.3).
- **S11-11** Ablation of the source of confirmation (spec 4.5): `results/tables/v04_confirmation.md`, written by `scripts/gate_tables.py` from the stored runs; a run that differs from `experiments/runs.jsonl` stops the script.
- **S11-12** Damage of wrong answers per template (spec 4.2): `results/tables/v04_damage.md`, written by the same script from the same runs. The share of the five worst templates is an upper bound, because the runs do not store the windows of each template.
- **S11-13** Ablation of the model (spec 4.5): `results/tables/v04_models.md`, written by `scripts/gate_model_table.py` from the stored runs of Qwen and Llama on the folds and on validation; runs with another prompt, another second model or other windows stop the script.
- The user has reviewed the diff of the confirmation rules, the rolling folds and the severity rule line by line.

## Stage 10: Analysis and demo
- RQ4 table: new-template windows per registry policy (false positives cleared, anomalies lost, J); registry statistics; windows decided wrongly by a settled state. **Done 2026-12-29** for the v0.3 cascade (`results/tables/v03_registry.md`, runs E-d7a5 and E-0aa8), written by `scripts/registry_table.py`; it goes to the appendix.
- Error analysis of LLM decisions (spec 9.2, item 3). Template label purity is computed here, after all runs, never used to design anything. **BGL done 2026-12-29** (new templates, `results/tables/bgl_llm_errors.md`, spec 4.3).
- Demo (spec 11), replay mode on the frozen BGL outputs. **Page built 2026-12-29** (`scripts/build_demo.py`); the rehearsal is open.

**Done when:** the RQ4 table and the demo exist and every number in them comes from a logged run (spec 10.3).

---

## Later or dropped
1. ~~Retrieval of normal context (RQ3).~~ Dropped in spec v0.3 (D-086d).
2. ~~Robustness by injection (LogRobust-style edits).~~ Dropped in spec v0.3; RQ4 uses natural drift on BGL.
3. ~~LLM size ablation; LLM-only on HDFS.~~ Dropped in spec v0.3. Thunderbird returned in spec v0.4 (Stage 11).
4. **Baselines under our protocol:** LogPrompt (spec Q12); RAPID with a label-free threshold, or cite its reported 0.548 on BGL.
5. **LogBERT:** cite from LogLLM instead of running, unless time remains.
6. **Ablations if time allows:** Drain `fit_on=train`, second parser (Spell or IPLoM), OR routing rule, verifier input, reasoning.
7. **Future work, not planned:** serving the LLM on a local GPU (D-d589); retraining DeepLog on templates the LLM allowed (would build LLM errors into the weights, spec 6.1); a rate check for allowed templates that flood the log.
