# Decisions

Rules in force only (D-4a1e). Append with notes.py decide; to change one, add a new entry
with `Supersedes: D-xxx` and move the old one to decisions-archive.md when the branch merges.
History: decisions-archive.md (verbatim). Open work: backlog.md.

## D-2c8d · 2026-11-03 · detector-interface · feat/stage-0-skeleton
Detector base class enforces the window contract on every subclass: fit/score reject a 'label' column and duplicate group_id; score returns a 1-D float array in row order (scores[i] belongs to group_id.iloc[i]), shape-checked. Callers strip labels before fit/score. Signatures unchanged.
Why: Invariant 5: labels never reach detectors; enforcement must not depend on each subclass calling check_windows
Supersedes: D-7a93

## D-7362 · 2026-11-03 · tooling · feat/stage-0-skeleton
No Makefile and no .pre-commit-config.yaml; commands documented in README as uv run ...; agent-kit git hooks plus vf are the gate
Why: Kit hooks and vf already cover lint/format/tests; make is not available on the Windows dev machine

## D-ea3b · 2026-11-04 · tooling · feat/stage-3-grouping-split-vocab
pyarrow added as a dependency for parquet outputs
Why: docs/plan.md and AGENTS.md specify parquet for processed data and scores

## D-dac0 · 2026-11-19 · tooling · fix/stage-3-protocol
Commit scope notes is allowed. A decision that explains a code or doc change is committed with that change under its scope; a commit touching only notes/ (status updates, scope reasons, run results) uses docs(notes).
Why: User 2026-11-19: keeps notes-only commits apart from docs/ edits and silences the scope WARN.

## D-7d73 · 2026-11-04 · splitting · feat/stage-3-grouping-split-vocab
Blocks straddling a split boundary are purged (train kept iff end < first val start; val kept iff end < first test start); split cut by block count on start time
Why: Invariant 1 strict: no train/val line later than any val/test start

## D-fb5d · 2026-11-18 · splitting · fix/stage-1-3-protocol
split.drop_train_anomalies: true (default) | false. false is the dirty-train ablation: train keeps anomalous sequences and detectors train on them, an allowed, labeled exception to invariant 3.
Why: User 2026-11-18 approved the exception to invariant 3 for the Stage 3 follow-up; the default and the existing leakage test stay.

## D-fc1a · 2026-11-13 · parsing · main
Drain fit_on=stream is the default: one instance reads all lines in time order; a line's template_id is the cluster id returned when it is added, never recomputed. fit_on=train (fit on normal train lines, frozen, match only, unmatched -> <UNK>) stays as the RQ4 parser ablation. Vocab stays train-only. AGENTS.md invariant 2 must be reworded.
Why: User 2026-11-13: stream = online deployment (spec A5); the ablation measures anomalies stream hides vs extra windows train sends to the LLM.
Supersedes: D-8314

## D-6f30 · 2026-11-13 · parsing · main
Parse cache key includes the split boundary only when fit_on=train; under fit_on=stream it does not (plan S2-5 to be reworded).
Why: User 2026-11-13: stream parsing does not depend on the split, so keying on it would only force needless re-parses.

## D-2982 · 2026-11-13 · parsing · main
template_id stays a string: "E<cluster_id>", unmatched -> "<UNK>" (unk_token); plan S2-4 changed from -1.
Why: User 2026-11-13: models read integer vocab ids, not template_id; strings keep the two id spaces apart and vocab.json round-trips (JSON keys are strings).

## D-d10d · 2026-11-18 · parsing · fix/stage-2-protocol
Under fit_on=stream a line's template text is the cluster template returned when that line was added (never the final template).
Why: User 2026-11-18: matches D-fc1a 'recorded then, never recomputed'; no future lines leak into a line's template.

## D-3c69 · 2026-11-18 · parsing · fix/stage-1-3-protocol
With drop_train_anomalies=false and fit_on=train, Drain fits on every train line, anomalous ones included (the same train set the detector sees).
Why: User 2026-11-18: filtering anomalies for the parser would read labels, which defeats the dirty-train ablation.

## D-858f · 2026-11-18 · parsing · fix/stage-2-protocol
S2-6 stream-vs-train comparison lives in src/cascadelad/data/fit_on_compare.py plus scripts/compare_fit_on.py.
Why: User 2026-11-18: reusable for RQ4 on full HDFS/BGL; keeps parser_check about Loghub accuracy only.

## D-3ffe · 2026-11-18 · data · fix/stage-2-protocol
Dataset configs get a loader: key; prepare calls get_loader(cfg.dataset.loader). HDFS_2k loads through the hdfs loader with the full HDFS anomaly_label.csv.
Why: User 2026-11-18: S2-3/S2-6 must run on HDFS_2k through prepare; all 2200 HDFS_2k block ids have labels.

## D-cfbf · 2026-11-18 · data · fix/stage-1-3-protocol
Fixed windows (S3-5): dataset config key grouping: {mode: session|fixed, size, step}; build_fixed_windows plus synthetic tests now; BGL/Thunderbird loader is a later task. Processed parquet gains a line_labels column for every grouping mode.
Why: User 2026-11-18: no BGL loader exists yet; one schema for all datasets keeps consumers simple.

## D-c83f · 2026-11-06 · data · fix/cache-keys-include-data-code-raw-fingerp
A max_lines slice (100k for HDFS) is only a smoke test for pipeline and baseline runs; its metrics are never main results. The slice lives in a dev experiment config, not in the dataset default (D-346d). Slice size may differ per baseline model. Main results use full data.
Why: Same intent as D-b52f; the default moves to null so forgetting an override gives correct (slow) results, not smoke numbers.
Supersedes: D-b52f

## D-cbb3 · 2026-11-19 · evaluation · fix/stage-3-protocol
Thresholds and DeepLog top-g never read val or test labels: val_percentile (default, 99th percentile of val scores), pot, or flag_rate; same procedure for every method (plan.md protocol, spec 4.4). AGENTS.md invariant 5 reworded: labels only drop anomalies from train/val and score test. Still open from D-9417: evaluation unit = session, PCA input = per-session count vector, DeepLog session score = max over windows of -log p; decide at Stages 4-6.
Why: User 2026-11-19: align AGENTS.md with plan.md/spec.md; val is normal-only by default, so max F1 on val cannot be computed anyway.
Supersedes: D-9417

## D-093f · 2026-11-05 · terminology · feat/stage-3-grouping-split-vocab
Keep the term unsupervised in spec for now (spec 1.2, RQ3). Revisit after the model architecture is decided. Known tension: train is filtered to normal blocks with labels (invariant 3, D-8314), which the literature calls semi-supervised; retrieval pool drawn from filtered train would leak labels into RQ3.
Why: User has not decided the model architecture yet; wording follows architecture.

## D-4a1e · 2026-11-19 · tooling · fix/stage-1-3-protocol
Decision log layout: notes/decisions.md holds only rules in force. Superseded, done, status and scope-reason entries move verbatim to notes/decisions-archive.md (grep it; nt show does not read it). Decided-but-not-built work lives in notes/backlog.md as checkboxes; finishing one ticks the box, no new decision. Scope-reason entries move to the archive when their branch merges. A new ID must not reuse an archived one.
Why: User 2026-11-19 (option D): 47 mixed entries (rules, todos, status, scope logs) could not be followed.

## D-5b72 · 2026-11-19 · parsing · fix/stage-1-3-protocol
Drain via drain3, wrapped by DrainParser: add() for fit_on=stream (online, in order, no dedup); fit() then transform() for fit_on=train (transform only matches, unmatched -> unk_token).
Why: Replaces D-26b9 (fit/transform-only API) after D-fc1a made stream the default.

## D-6c03 · 2026-11-19 · caching · fix/stage-1-3-protocol
Parse key: parser config (minus parsed_dir), hash of src/cascadelad/data sources, drain3 version, contents, plus the fit mask under fit_on=train (D-6f30). processed_key adds the raw log (whole file: size+md5; with max_lines: md5 of the first max_lines lines) and the label file. Any edit under src/cascadelad/data, comments included, invalidates both. A processed hit logs stats recomputed from the cached files; build-time counts come from meta.json, labeled "(from build)".
Why: Merges D-2e83, D-2be2, D-e14d, D-23c3 (stale cache verified 2026-11-05; safety over recompute cost).

## D-7e94 · 2026-11-19 · data · fix/stage-1-3-protocol
max_lines defaults to null (all lines) in dataset configs; the 100k HDFS smoke slice is configs/experiment/prepare_hdfs_dev.yaml (D-c83f). [data] prints max_lines (a number or "all").
Why: Merges D-346d and D-0d06 (done in 0695b41); remaining items are in backlog.md.

## D-f043 · 2026-11-20 · evaluation · main
AU-PR is implemented in numpy in src/; scikit-learn is a dev-only dependency used to cross-check it in tests.
Why: User 2026-11-20: runtime code stays free of sklearn; the test still checks against the reference implementation.

## D-c59c · 2026-11-20 · evaluation · main
Metric table is Markdown with 4 decimals: header line dataset/split/seeds/threshold, columns method|P|R|F1|Spec|MCC|AU-PR|flag|R@10%|R@20%|TP|FP|FN|TN; multi-seed rows show mean ± std.
Why: User 2026-11-20: pastes directly into results/ and run.log; spec requires every table to state dataset, split, seeds, threshold.

## D-9318 · 2026-11-20 · evaluation · main
Evaluation parameters (bootstrap n_resamples, seed, CI level, flag rates) live in a new Hydra group configs/evaluation/default.yaml.
Why: User 2026-11-20: no magic numbers in code.

## D-bd43 · 2026-11-20 · evaluation · feat/stage-4-evaluation
Bootstrap CI uses the plain percentile method (2.5/97.5 quantiles of resampled metrics), point estimate from the full test set, no clamping.
Why: User 2026-11-20: simplest honest method; S4-5 is checked on a fixture.

## D-e726 · 2026-11-20 · evaluation · feat/stage-4-evaluation
Paired bootstrap of the F1 difference between two systems is implemented in Stage 4 (metrics.py), not deferred.
Why: User 2026-11-20: spec 4.4 needs it for the minimum bar; avoids reopening metrics.py later.

## D-e411 · 2026-11-20 · evaluation · feat/stage-4-evaluation
Multi-seed tables use sample std (ddof=1); a single seed prints the value without +-.
Why: User 2026-11-20: standard for 3 seeds; config key evaluation.std_ddof.

## D-8671 · 2026-11-20 · scope · feat/stage-4-evaluation
.gitattributes: add 'tests/snapshots/** text eol=lf' to Stage 4 (outside the plan's Files list).
Why: core.autocrlf=true would check the metric-table snapshot out as CRLF, and test_table_matches_snapshot compares bytes (S4-6), so it would fail on a fresh checkout.

## D-09bd · 2026-11-20 · evaluation · feat/stage-4-evaluation
recall_at_flag_rate uses tie-aware expected recall: k=ceil(rate*n); windows scoring above the k-th score count fully, the remaining slots are filled from the tied group at its anomaly share. Deterministic and independent of row order.
Why: User 2026-11-20: row-order tie-breaking biased discrete-score baselines; on full HDFS test always-anomaly R@10% was 0.2113 by row order vs 0.1000 expected.
Supersedes: D-a7b6

## D-b6c5 · 2026-11-20 · evaluation · feat/stage-4-evaluation
Bootstrap CI and paired bootstrap use the circular block bootstrap over test rows in stored (chronological) order; block_length null = ceil(n^(1/3)), an integer overrides, 1 = iid. The block length used is returned with the CI.
Why: User 2026-11-20: adjacent windows are correlated (bursts), so iid resampling gives too narrow intervals and makes 'paired interval excludes 0' too easy.

## D-5a19 · 2026-11-20 · evaluation · feat/stage-4-evaluation
evaluate() returns f1/recall CI bounds (f1_ci_low, f1_ci_high, recall_ci_low, recall_ci_high, ci_block_length); the CI is shown in a separate table (format_ci_table, one row per method x seed); the main metric table and its snapshot are unchanged.
Why: User 2026-11-20: avoids aggregating CIs across seeds; keeps D-c59c table format.

## D-6141 · 2026-11-21 · evaluation · feat/stage-5-pca
Evaluation unit is the group: session for HDFS, fixed window for BGL/Thunderbird.
Why: User 2026-11-21: matches the processed data unit; closes backlog 'Unit of evaluation'.

## D-47fc · 2026-11-21 · detectors · feat/stage-5-pca
Trivial baselines (always_anomaly, unseen_sequence) output 0/1 scores and decide by a fixed rule score > model.rule_threshold (0.5), threshold_method=rule; PCA and later detectors use the threshold policy.
Why: User 2026-11-21: val_percentile with s > tau flags nothing for a constant score and is meaningless for 0/1 scores; the rule reads no labels and spec 4.3 defines these baselines by the rule.

## D-58a7 · 2026-11-21 · detectors · feat/stage-5-pca
PCA (Xu 2009/loglizer): per-group template count vector, TF-IDF with idf=log((N+1)/(df+1)) on train, zero-mean on train mean, components up to 95% explained variance, score = SPE.
Why: User 2026-11-21: comparable with loglizer-based published tables; smoothed idf stays >= 0 and gives <UNK> the largest weight; closes backlog 'PCA input'.

## D-a3c4 · 2026-11-21 · evaluation · feat/stage-5-pca
POT threshold fits the GPD to val excesses by method of moments in numpy (init_level, risk, min_excesses in configs/threshold/pot.yaml); invalid fits raise.
Why: User 2026-11-21: no new runtime dependency (scipy).

## D-d181 · 2026-11-21 · experiments · feat/stage-5-pca
One Stage-5 ex run evaluates PCA (primary, metrics.json test.*) plus the trivial baselines (baselines.<name>.test.*) in one metric table.
Why: User 2026-11-21: S5-6 needs exactly one runs.jsonl line and plan wants baselines in the same table.

## D-6db4 · 2026-11-24 · dependencies · feat/stage-6-deeplog
Add torch from PyPI (uv add torch; CPU wheel on Windows) for DeepLog.
Why: User 2026-11-24: simplest; no separate index config.

## D-0b2f · 2026-11-24 · detectors · feat/stage-6-deeplog
DeepLog window score min_prob = 1 - min_i p(e_i | previous h); an <UNK> target has p=0 (score 1.0) and is never in top-g; count_outside_topg is the alternative mode. Closes backlog 'DeepLog session score'.
Why: User 2026-11-24: matches spec 6; -log p of <UNK> is infinite and would make the threshold policy raise.

## D-01a7 · 2026-11-24 · detectors · feat/stage-6-deeplog
DeepLog left-pads every session with h <PAD> ids so every event is predicted.
Why: User 2026-11-24: no session is skipped, so early anomalies in short HDFS sessions are scored (as in deep-loglizer/LogADEmpirical).

## D-36e1 · 2026-11-24 · scope · feat/stage-6-deeplog
S6-6 full-HDFS DeepLog runs (random and chronological) only run after the user says go.
Why: User 2026-11-24: OOM risk on full HDFS prepare (backlog G3) and hours of CPU training.

## D-e00e · 2026-11-24 · detectors · feat/stage-6-deeplog
Detector base gets two optional hooks: attach_run_dir(path) (no-op) and diagnostics(windows) -> dict[str, ndarray] (empty); the pipeline calls them for every detector.
Why: Plan Stage 6: scores.parquet needs n_outside_topg and n_unk, and the trainer needs run_dir for checkpoints, without changing fit/score signatures.

## D-a402 · 2026-11-25 · detectors · feat/stage-6-deeplog
DeepLog appends an end-of-session target (internal EOS class, output size n_features+1, never an input) after each session's last event when model.end_token is true; default true for session grouping, false for fixed windows (their end is artificial).
Why: User 2026-11-25, B-7b9e: 612/698 missed random-split anomalies are 2-event truncated sessions; each event is likely, only the early end is anomalous, and without an end target DeepLog cannot see it. Label-free.

## D-0a1b · 2026-11-30 · evaluation · feat/stage-6-deeplog
S6-6 = reproduction check under the reference protocol: HDFS random split, top-g rule, g chosen by test F1 (as LogADEmpirical). Pass if F1 within +-0.05 of 0.908 (Le & Zhang 2022, Table 4). Diagnostic only (appendix). The label-free p99 result goes in the reference-protocol table with a note. K1 not triggered: 0.910 at g=6.
Why: User 2026-11-30, option (b): 0.908 is label-tuned (g picked on test); same protocol gives 0.910, so the code is right.

## D-19b8 · 2026-11-30 · scope · feat/stage-6-deeplog
docs/spec.md: edited on the Stage 6 branch to record D-0a1b (reproduction check, K1 not triggered), the results layout, stage-1/stage-2 controls and the end-of-session target.
Why: User 2026-11-30 asked for the spec diff after settling option (b); the changes follow from S6-6.

## D-0d0e · 2026-11-30 · evaluation · feat/stage-6-deeplog
Reproduction check evidence lives in docs/deeplog_reproduction.md (g sweep script inline, 4 runs, parquet sanity check); it replaces docs/hdfs_setup_comparison.md. No library code for it (plan steps 8-9 dropped). S6-6 met: 0.910 vs 0.908.
Why: User 2026-11-30: a one-off diagnostic that reads test labels should not grow src/ or scripts/.

## D-6a05 · 2026-11-30 · scope · feat/stage-6-deeplog
docs/hdfs_setup_comparison.md: deleted on the Stage 6 branch, replaced by docs/deeplog_reproduction.md (S6-6 evidence, D-0d0e).
Why: User 2026-11-30 asked to drop the old file and replace it with the reproduction doc.

## D-ffc3 · 2026-12-01 · audit-plan · docs/full-hdfs-prepare-stats
Drop audit items A9, C, B6 and groups G4 (A7, A8, B2, B3), G5 (B4, D7), G6 (B5, D8, D9) from the backlog without re-audit. G1, the G2 manifest (D-c333) and the remaining G3 items stay.
Why: User 2026-12-01: their definitions were only in a chat and are not in the repo; Stages 1-6 passed, leakage tests are green and full HDFS ran, so a re-audit is not worth it. Any later splitting change still needs line-by-line review.

## D-8293 · 2026-12-01 · evaluation · docs/full-hdfs-prepare-stats
HDFS dedup (spec 5.3) is an extra evaluation view for every method, computed in evaluation/ next to the main test metrics: test sessions whose template count vector is not in train. Models, thresholds, splits unchanged; no labels read. Second table (D-c59c format, bootstrap CI); metrics.json gets test_dedup.*. HDFS only.
Why: User 2026-12-01: 98.5% of full-HDFS chrono test sessions share a count vector with train; count vector is what PCA sees and how Xu et al. labeled HDFS.

## D-f7a6 · 2026-12-01 · evaluation · feat/threshold-tie-rule
One tie rule for all methods and threshold policies: tau from the policy on val; compare with '>' or '>=', whichever gives the val flag rate nearer the policy target (ties to '>'); report actual val flag rate. POT only when valid (excesses >= min_excesses, variance > 0): valid for DeepLog, invalid for full-HDFS PCA, which falls back to val_percentile, labeled.
Why: User 2026-12-01: full-HDFS PCA val has 2 distinct scores (99.34% at max); strict '>' under-flags DeepLog at rho 5%/10%. Chosen from val only, before Stage 7.
Supersedes: D-a195

## D-85f2 · 2026-12-01 · scope · feat/threshold-tie-rule
experiments/runs.jsonl: ex appends one line per run; this task's full-HDFS PCA val-score run (E-447d) and 3 failed attempts (E-8ea5, E-40c3, E-b53c) are logged there. Append-only, committed with the branch.
Why: Plan step 1 (D-f7a6) needed val scores of full-HDFS PCA; tracking-experiments requires every run go through ex.

## D-0e63 · 2026-12-01 · data-validation · feat/g1-loader-prepare-checks
LogLoader.stats: dict[str,int]; load() resets it, calls _load, then raises if any LOADER_STATS key ('decode errors', 'dropped lines (no group id)') is missing; prepare logs them in [data] and stores them in meta.json (BUILD_STATS), a cache hit prints them '(from build)'.
Why: User 2026-12-01: counts must reach [data] on hit and miss; required keys so the BGL loader cannot forget them.

## D-0303 · 2026-12-03 · data-download · feat/g2-extract-manifest
Existing data/raw/hdfs gets a manifest via scripts/backfill_manifest.py, run by the user. It writes only if HDFS.log has expected.log_lines lines and the label file has expected.label_blocks unique BlockIds (both in the dataset YAML).
Why: User 2026-12-02: the zip is deleted, so current data has no manifest and fetch_dataset would reject it; completeness is proven by known counts, not trusted.

## D-ac1d · 2026-12-03 · data-download · feat/g2-extract-manifest
Manifest lives at data/raw/<ds>/<download.manifest_file> (.manifest.json). AGENTS.md invariant reworded: raw data files are never edited or overwritten; the only file code may add is the download manifest, written once, atomically.
Why: User 2026-12-02 chose D-c333 placement: manifest travels with the data it describes.

## D-de16 · 2026-12-03 · data-download · feat/g2-extract-manifest
'Already present' checks per-file sizes from the manifest; md5 only when download.verify_md5 is true (default false).
Why: User 2026-12-02: md5 of the 1.5 GB HDFS.log on every call is too slow; the flag keeps the strong check available.

## D-4141 · 2026-12-03 · data · feat/stage-7-bgl-loader
BGL loader stable-sorts rows by timestamp (same as hdfs.py); fixed 100-line windows are cut in that order.
Why: User 2026-12-03: consistent with HDFS and chronological_split (orders windows by start); full BGL.log has 0 lines earlier than the previous line, so file order = sorted order today.

## D-b38b · 2026-12-03 · data · feat/stage-7-bgl-loader
BGL timestamp = <Time> field (5th), format '%Y-%m-%d-%H.%M.%S.%f' in bgl.yaml; the unix <Timestamp> field is not used.
Why: User 2026-12-03: microsecond resolution; 0 parse errors on the full 4,747,963 lines.

## D-aaa5 · 2026-12-03 · data · feat/stage-7-bgl-loader
BGL loader group_id = Node (4th field) before grouping; fixed mode overwrites it with window ids.
Why: User 2026-12-03: allows node-based grouping later without changing the loader.

## D-e62a · 2026-12-03 · parsing · feat/stage-7-bgl-loader
configs/parser/drain_bgl.yaml: drain.yaml parameters unchanged, masking only HEX (0x[0-9a-fA-F]+) and IP; used by the BGL experiments.
Why: User 2026-12-03: BGL_2k grouping accuracy 0.9695 (hex+IP) vs 0.9650 (HDFS BLK+IP masks) vs 0.9625 (none); core.N / node-id masks add nothing.

## D-3cbc · 2026-12-03 · scope · feat/stage-7-bgl-loader
experiments/runs.jsonl: appended by ex for the BGL_2k parser check (E-1ffc) and the BGL smoke prepare (E-fe32); the run index is committed by design, so it belongs to this task.
Why: Stop hook scope check flagged it as out-of-plan; ex writes it on every tracked run (AGENTS.md Experiments).

## D-67e0 · 2026-12-03 · scope · feat/stage-7-bgl-loader
Scope-check out-of-plan files on feat/stage-7-bgl-loader: scripts/{prepare_data,check_parser,compare_fit_on,train,evaluate}.py, src/cascadelad/utils/run.py, tests/test_run.py, docs/full_bgl_prepare.md belong to Part A (fix [setup] config line, commits fe4dc96, e8a333a); docs/spec.md and tests/test_bgl_prepare.py belong to the Stage 7 BGL loader plan that pl apply replaced with the Part A plan.
Why: User /task 2026-12-03: Part A runs on this branch after the Stage 7 work; the hook compares against only the active plan, which now lists Part A steps only.

## D-424f · 2026-12-03 · data · feat/bgl-unk-investigation
UNK investigation code lives in src/cascadelad/analysis/unk_report.py (new package), not src/cascadelad/data/.
Why: Deviation from the user's recommendation 2026-12-03: parsing.source_hash() hashes every .py under src/cascadelad/data/, so a new file there would change every parsed/processed cache key and force a BGL re-prepare.

## D-6cb8 · 2026-12-03 · parsing · feat/bgl-unk-investigation
BGL test <UNK> (46.6% events, 51.6% windows) accepted as log drift (RQ4); configs/parser/drain_bgl.yaml unchanged (D-e62a stays). Report: docs/bgl_unk_investigation.md, run E-7c6c.
Why: User 2026-12-03 chose option (i): >=98.5% of UNK events are new message types, Drain splitting explains at most 1.3%; best-case parser change moves test UNK only 46.6% -> 45.9% of events, 51.6% -> 51.4% of windows.

## D-06d2 · 2026-12-09 · evaluation · docs/hdfs-peak-memory
PCA keeps the val_percentile threshold (D-f7a6) as main result (full-HDFS chrono E-ba2e F1 0.047). Tables show AU-PR and R@10%/R@20% next to F1; a flag_rate row is only secondary, labeled, for every method. Add a diagnostic PCA check on the random split (never in results/). Threat to validity: purge skews val to short-lived blocks, so val scores may not represent test.
Why: User 2026-12-09: retuning PCA's threshold after seeing test F1 breaks invariant 5; the cascade uses top-rho ranking, not the threshold.

## D-6997 · 2026-12-09 · parsing · diag/pca-hdfs-random
No mask for HDFS blk-list delete lines; Drain config unchanged for Stage 7.
Why: User 2026-12-09: full HDFS chrono test <UNK> rate is only 0.06% (E-ba2e); a mask would change the cache key and invalidate the runs already made.

## D-133c · 2026-12-09 · aggregation · main
aggregate_results reads runs only from an explicit list in configs/aggregate.yaml: entries {label, runs: [name or glob]}; group key = dataset x split x label x threshold_method. Any selected run that is dirty, has data.max_lines != null, lacks metrics.json, or differs from its group's config apart from ignored keys (seed, run_name, ...) makes the script FAIL.
Why: User 2026-12-09: scanning runs/ would always FAIL on dev/dirty runs; deeplog_chrono and deeplog_chrono_eos share model/split/threshold, so a label is needed to keep variants apart.

## D-a813 · 2026-12-09 · aggregation · main
Trivial baselines (metrics.json baselines.<name>, threshold rule) appear as one row per dataset x split, in their own table with threshold: rule. Their numbers must be identical in every selected run with the same dataset, split and seed, otherwise FAIL. The >=3-seed rule does not apply to baselines.
Why: User 2026-12-09: baselines are deterministic per split; repeating them per method/seed would only duplicate them.

## D-6a74 · 2026-12-09 · aggregation · main
Reported paper numbers live in configs/reported/<dataset>.yaml ({method, source, split, metrics}); shipped empty with a schema comment, filled by the user; printed in a separate table with a source column, never averaged with our runs.
Why: User 2026-12-09: avoid figures recalled from memory; S7-4.

## D-50cd · 2026-12-09 · scope · feat/s7-aggregate-results
tests/snapshots/metric_table.md: format_table prints TP/FP/FN/TN over several seeds as the mean only (1 decimal, COUNT_MEAN_DECIMALS), no std; snapshot pca row updated to 8.0 | 4.0 | 2.0 | 86.0. Change made after the plan on feat/s7-aggregate-results.
Why: User 2026-12-09: count columns showed 8.0000 ± 0.0000; drop the std for counts.

## D-dc7e · 2026-12-10 · evaluation · feat/stage-7-baselines
HDFS dedup view (D-8293) is implemented and reviewed before any Stage 7 run; every HDFS run (PCA, DeepLog, chrono and random) writes test_dedup.* itself. Switch evaluation.dedup, true in the HDFS experiment YAMLs.
Why: User 2026-12-10: avoids rerunning ~10 h of CPU runs or a post-hoc script.

## D-926e · 2026-12-10 · evaluation · feat/stage-7-baselines
flag_rate secondary rows (D-06d2) are deferred to the backlog; Stage 7 tables show AU-PR, R@10%, R@20% next to the main-threshold metrics.
Why: User 2026-12-10: a flag_rate row needs extra runs per method (DeepLog ~10 h).

## D-7c4e · 2026-12-10 · experiments · feat/stage-7-baselines
DeepLog HDFS random split: 1 seed (seed 0), comparison only, never in results/ main tables.
Why: User 2026-12-10: ~4 h per seed; aggregate needs 3 seeds so it is not listed.

## D-7d60 · 2026-12-10 · scope · feat/stage-7-baselines
Stage 6 item 'user reviewed the model and scoring code line by line' is done.
Why: User 2026-12-10 confirmed the review.

## D-41ad · 2026-12-10 · aggregation · feat/stage-7-baselines
Reported rows in S7-4 come only from LogLLM (arXiv 2411.08561 v6) Table II, for DeepLog, LogRobust, NeuralLog, RAPID, LogLLM on HDFS and BGL; labeled as numbers reported by LogLLM, not the original papers. Le and Zhang numbers are not added.
Why: User 2026-12-10 chose option 1: only Table II was read verbatim; other papers' tables were seen only as model summaries.

## D-e443 · 2026-12-22 · cascade · docs/two-gate-cascade
Two-gate cascade. Gate 1: DeepLog scores windows whose templates are all in the train vocab or ALLOWED. Gate 2: a window holding a template outside the vocab that is not settled goes to the LLM. A registry keyed by the Drain template_id (not the vocab id) keeps each new template's state: NEW, PENDING, ALLOWED, FLAGGED, ESCALATED. No embedding model in the core pipeline.
Why: User 2026-12-22: on BGL 51.6% of test windows hold <UNK> and all score 1.0, so DeepLog ranks them at chance (R@10% 0.192) and the val quantile flags 0% or >= 51.6%.

## D-f17c · 2026-12-22 · cascade · docs/two-gate-cascade
Registry rules: ALLOWED after K = 3 normal verdicts on 3 different normalized windows and no anomalous verdict; one anomalous verdict makes the template FLAGGED; U = 3 uncertain verdicts make it ESCALATED. Uncertain counts toward neither K nor FLAGGED. Cache key: (template_id, normalized window) while NEW or PENDING, template_id once settled. FLAGGED and ESCALATED windows are flagged with no LLM call.
Why: User 2026-12-22: K identical prompts at temperature 0 are one piece of evidence, not K; U caps the cost per template.

## D-6591 · 2026-12-22 · llm · docs/two-gate-cascade
Verdict is normal | anomalous | uncertain, a JSON field of the frozen prompt (no logprob band). An uncertain window is flagged. Unparsable output: one retry with a format reminder, then uncertain, counted as a format error. Reported: uncertain rate, anomaly rate per verdict group (evaluation only), and F1 with uncertain read as normal as a sensitivity row, never the main row.
Why: User 2026-12-22: the LLM never clears an alert it cannot decide; answers spec Q7.

## D-c442 · 2026-12-22 · cascade · docs/two-gate-cascade
Gate 1 deletes ALLOWED events from a window's event sequence before DeepLog scores it; no new vocab id, no retraining. A window left empty scores 0 and is not flagged; a shorter one is padded with <PAD> as usual. The number of emptied and shortened windows is reported.
Why: User 2026-12-22: a new id needs retraining on LLM-judged data and would bake a wrong normal verdict into the weights; deletion is reversible.

## D-700e · 2026-12-22 · evaluation · docs/two-gate-cascade
Gate-1 threshold: the val_percentile quantile is taken over val windows without <UNK> only (the test routing applied to val); tie rule D-f7a6 unchanged; no label read. Reported: realized test flag rate of gate 1 and share of test windows routed to gate 2.
Why: User 2026-12-22: the val/test gap that broke the BGL threshold is the <UNK> rate (5.3% vs 51.6% of windows).

## D-8083 · 2026-12-22 · cascade · docs/two-gate-cascade
Routing: a window with any NEW or PENDING template is decided by that LLM call's verdict on the whole window; any FLAGGED or ESCALATED template flags it; otherwise gate 1 decides and its flagged windows go to the LLM as in spec 3.5. The OR rule (gate 1 or gate 2) is an ablation only.
Why: User 2026-12-22: the LLM reads all 100 lines; windows without <UNK> hold about 1% of BGL test anomalies (estimate from P(anomaly | no <UNK>) = 0.0020).

## D-12a4 · 2026-12-22 · evaluation · docs/two-gate-cascade
Causal replay: the registry starts empty at the test start and is updated in window start-time order; a verdict affects only later windows. LLM calls may run in parallel across templates, each template's windows in time order. No TTL or re-check of ALLOWED templates; the number of ALLOWED templates whose windows hold anomalies is reported (evaluation only).
Why: User 2026-12-22: no look-ahead; a TTL adds parameters and cost the short test span does not need.

## D-3500 · 2026-12-22 · evaluation · docs/two-gate-cascade
H2 cost = LLM calls and input/output tokens after registry and cache, against LLM-only (one call per window), with and without cache. Stage 7 rows stay in results/tables (DeepLog min_prob, BGL F1 0); new variants are added rows. Delta-p, Delta-r, rho*, k, Delta-4 are fixed after LLM-only and detector-only on BGL, before the first cascade run; Delta-3 is dropped with RQ3.
Why: User 2026-12-22 accepted proposals B8, B9 and B10.

## D-0d09 · 2026-12-22 · llm · docs/two-gate-cascade
Verifier: Qwen3.5-9B (open weights, Apache 2.0) through a hosted inference API; thinking off, temperature 0, JSON output mode, capped max_tokens. Fallback: Llama 3.1 8B Instruct if thinking cannot be turned off or format errors exceed 2% in the smoke test. Provider, precision and dates are logged per LLM run. API key only in an env var or a gitignored .env. Assumption A4 becomes: open weights, frozen, hosted inference.
Why: User 2026-12-22: January deadline and no local GPU; pinned public weights keep runs reproducible.

## D-086d · 2026-12-22 · scope · docs/two-gate-cascade
Scope for the January 2027 deadline: RQ3 dropped (zero-shot only); RQ4 without injection (natural drift on BGL) and now the central question; Thunderbird, the LLM size ablation and LLM-only on HDFS dropped; on HDFS the LLM verifies a sample of gate-1 flagged windows. Spec bumped to v0.3.
Why: User 2026-12-22: thesis deadline moved to the end of January 2027 (spec v0.2 froze results on 2027-03-15).

## D-6367 · 2026-12-22 · scope · docs/two-gate-cascade
Schedule to 2027-01-31 (spec 10). Go/no-go on 2027-01-04 from a pilot on the 50 most frequent test <UNK> templates, up to K windows each, prompt v1 frozen and logged first: the LLM must clear more stage-1 false positives than the true positives it loses on those windows, else the negative-result path (spec 9.2). After the pilot the prompt changes only for output format.
Why: User 2026-12-22: test feasibility first; the pilot reads test windows, so prompt content is frozen.

## D-8206 · 2026-12-22 · evaluation · docs/two-gate-cascade
Gate-1 diagnostics before the cascade: DeepLog window_score=count_outside_topg (declared in spec 6.1) as an added row, and P/R/F1 of detector-only over val flag-rate targets 1, 2, 3, 5, 10% on BGL, showing the jump from 0% to >= 51.6% flagged. Diagnostic rows only; covers the BGL part of the deferred flag_rate rows (D-926e).
Why: User 2026-12-22 accepted diagnostics A4 and A5.

## D-85ea · 2026-12-22 · evaluation · feat/stage-7-d7-diagnostics
The BGL Stage 7 DeepLog runs (2026-12-10) trained with end_token=true, against D-a402; BGL DeepLog is retrained with end_token=false, 3 seeds. The old deeplog row stays (D-3500) and a deeplog_noend row is added. The diagnostic deeplog_outside_topg row is replaced by the one rescored from the new checkpoints. Stage 9 gate 1 on BGL uses the new checkpoints.
Why: User 2026-12-22 approved the runs: the end of a fixed 100-event window is artificial, and the old count scores reach 101 on 100 events.

## D-33a8 · 2026-12-22 · scope · feat/stage-7-d7-diagnostics
D7-0 score-only path and guards from the earlier plans of this branch (47abcaf, 79cd12a, 2ca83b0): configs/config.yaml, src/cascadelad/detectors/base.py, src/cascadelad/detectors/deeplog.py, src/cascadelad/methods/detector_only.py, src/cascadelad/methods/pipeline.py, src/cascadelad/utils/run.py, scripts/evaluate.py, tests/test_run.py, tests/test_evaluate_script.py, tests/test_score_only.py
Why: The verify scope stage compares the whole branch with the current plan only; these commits belong to the two earlier plans.

## D-d74b · 2026-12-22 · scope · feat/stage-7-d7-diagnostics
BGL DeepLog configs from the earlier plans of this branch (47abcaf, 79cd12a): configs/experiment/deeplog_bgl.yaml, configs/experiment/deeplog_bgl_outside_topg.yaml, tests/test_deeplog_config.py
Why: The verify scope stage compares the whole branch with the current plan only; these commits belong to the two earlier plans.

## D-e334 · 2026-12-22 · scope · feat/stage-7-d7-diagnostics
D7-1 and D7-2 outputs from the earlier plans of this branch (9a064d8 to a5b99ea), updated again by the retrain plan: configs/aggregate.yaml, tests/test_aggregate_config.py, results/tables/bgl.md, experiments/runs.jsonl, configs/flag_rate_sweep.yaml, scripts/flag_rate_sweep.py, src/cascadelad/analysis/flag_rate_sweep.py, tests/test_flag_rate_sweep.py, results/diagnostics/bgl_deeplog_flag_rate_sweep.md
Why: The verify scope stage compares the whole branch with the current plan only; these commits belong to the two earlier plans.

## D-bc4f · 2026-12-22 · scope · feat/stage-7-d7-diagnostics
docs/plan.md, docs/spec.md: gate-1 checkpoint wording updated to match D-85ea (BGL uses the end_token=false checkpoints, HDFS the Stage 7 ones)
Why: User 2026-12-22 asked for it after the retrain; both files were out of scope in the retrain plan.
## D-dd1a · 2026-12-22 · llm · feat/stage-8-s8-2-prompt
Prompt v1 (configs/llm/prompt/v1.yaml) is frozen as drafted from spec 6.3 (frozen: true). v1 is never edited; a wording change goes into a new version file (v2, ...) and is logged. After the pilot only output-format changes are allowed (D-6367).
Why: User 2026-12-22: freeze v1 now so runs can start; the wording is revised later as a new version.
## D-ca40 · 2026-12-22 · llm · feat/stage-8-s8-1-client
The LLM cache key is sha256 of messages, model, request params (incl. extra_body) and llm.provider; it never holds the API key or base_url. The provider is also stored in each cache record.
Why: User 2026-12-22: a later switch to another provider or a local server must not reuse cached answers of the hosted one (precision and serving can change outputs).

## D-1e64 · 2026-12-22 · llm · docs/stage-8-decisions
Adds to D-0d09. Verifier runs Qwen/Qwen3.5-9B on DeepInfra, called directly, not through OpenRouter. If the provider fails: Together, same model; the whole experiment is rerun, results are never mixed. Llama 3.1 8B is used only when Qwen itself fails K2, not for a provider failure. Temperature 0, thinking off, JSON mode, max_tokens 512; a response that still holds reasoning raises an error.
Why: User 2026-12-22, before any LLM verdict: the two providers serve different precisions (bfloat16 and FP8).

## D-f18d · 2026-12-22 · llm · docs/stage-8-decisions
Replaces only the unparsable-output rule of D-6591; the rest of it stays. Network/HTTP error: retried, not a verdict, never cached. Bad format after 1 reminder: the window is flagged, format_error = true, and the template's uncertain counter does NOT rise. LLM answers "uncertain": the window is flagged and the uncertain counter rises.
Why: User 2026-12-22, before any LLM verdict: three kinds of failure, three treatments; only the LLM's own "uncertain" is evidence about a template.

## D-21ca · 2026-12-22 · llm · docs/stage-8-decisions
Adds to D-ca40. The LLM cache key covers provider, model, prompt and params. Each record stores the raw response, tokens, latency and time. No secret in the key or the record.
Why: User 2026-12-22, before any LLM verdict.

## D-280c · 2026-12-22 · llm · docs/stage-8-decisions
One neutral prompt for gate 1, gate 2 and LLM-only; it never says that the window was flagged or holds a new template. Output order: reason, evidence_lines, verdict. Replaces the framing in spec 6.3 that prompt v1 uses; v1 stays unedited, so the neutral wording is a new version (D-dd1a). Reported cost still counts the calls the cascade would need, not the cache hits.
Why: User 2026-12-22, before any LLM verdict: LLM-only runs once and the cascade is replayed from the cache.

## D-5c2b · 2026-12-22 · llm · docs/stage-8-decisions
Smoke test (S8-4): 150 windows of 100 lines from the first 100,000 BGL lines: the 50 with the longest prompts and 100 random ones with a fixed seed. No label is read. More than 3/150 format errors triggers K2. Replaces the 5-window smoke test of spec 6.3 and plan S8-4.
Why: User 2026-12-22, before any LLM verdict.

## D-5d8a · 2026-12-22 · evaluation · docs/stage-8-decisions
K3, replaces the go/no-go rule of D-6367. J = share of FPs cleared - share of TPs lost, against routing-only on the same windows. Go: lower 95% CI bound of J > 0 AND F1 above routing-only. No-go: J <= 0 OR F1 not above routing-only. Otherwise: run LLM-only on the full BGL test split and decide by the same rule.
Why: User 2026-12-22, before any LLM verdict: on windows with <UNK>, FPs are about 5x TPs (4,101 and 796), so the old rule passes even an LLM that always answers normal.

## D-1aa8 · 2026-12-23 · evaluation · fix/stage-8-sync
Adds to D-5d8a. The K3 CI of J is a circular block bootstrap over the pilot windows in time order, with the evaluation config (configs/evaluation/default.yaml). Fewer than 20 anomalous pilot windows: the result counts as unclear, checked before go/no-go, so LLM-only runs on the full BGL test split. If the CI of J still contains 0 after that run: no-go.
Why: User 2026-12-23, before any LLM verdict.

## D-c479 · 2026-12-23 · llm · fix/stage-8-sync
Adds to D-1e64. Thinking is turned off with reasoning.enabled=false in the request body, on DeepInfra and Together alike (replaces chat_template_kwargs.enable_thinking). The Together config reads its key from TOGETHER_API_KEY, the others from LLM_API_KEY.
Why: User 2026-12-23: this form is in both providers' docs, though DeepInfra does not name Qwen3.5-9B, so S8-4 confirms it; separate variables keep a DeepInfra key from being sent to Together.

## D-1de1 · 2026-12-23 · docs · fix/stage-8-sync
Q2 (who owns which milestone in the two-person team) is dropped from the open questions in spec section 12.
Why: User 2026-12-23 asked for its removal.

## D-9f93 · 2026-12-23 · llm · fix/stage-8-sync
Prompt v2 (still frozen: false) defines a real problem as a fault that needs an operator's attention (crash, hardware fault, failed or aborted operation, loss of data or connectivity) and says that one line showing one is enough to make the window anomalous. Both were written before any LLM verdict existed and do not use test labels.
Why: User 2026-12-23: the definition is general knowledge; the one-line rule is the window label rule of spec 3.2 (a sequence is anomalous if it holds at least one anomalous line).

## D-b744 · 2026-12-23 · llm · feat/stage-8-smoke
Adds to D-1e64 and D-c479; replaces only "called directly, not through OpenRouter" in D-1e64. The verifier calls Qwen3.5-9B through OpenRouter, pinned to DeepInfra (provider.only = [deepinfra], bf16 only, require_parameters) with fallbacks off; a response whose provider field is not DeepInfra raises an error and is not cached. The rest of D-1e64 stays, including: results of two providers are never mixed. The key is read from OPENROUTER_API_KEY.
Why: User 2026-12-23, before any LLM verdict: the risk of OpenRouter is a silent change of provider, and the pin prevents it.

## D-afe2 · 2026-12-23 · llm · feat/stage-8-smoke
Adds to D-f18d. An answer with null or blank content is a format error of that window, not a failed call: it uses the same single reminder; if the second answer is unusable too, verdict null, format_error = true, and the run goes on. A blank answer is not cached. Any other client error (network, HTTP, missing key, reasoning, malformed response, wrong upstream) stops the whole run, which continues from the cache when started again.
Why: User 2026-12-23, before any LLM verdict: a blank answer is the model's output for one window; the other errors affect every window.

## D-7233 · 2026-12-23 · scope · feat/stage-8-smoke
experiments/runs.jsonl: committed on feat/stage-8-smoke with the S8-4 probe and smoke runs (E-320e, E-4e10, E-a4ed). The probe rows were committed before the smoke so that it started on a clean tree.
Why: User 2026-12-23: the S8-4 request says to run through ex on a clean tree and to commit runs.jsonl.

## D-675c · 2026-12-23 · llm · feat/stage-8-smoke
S8-4 passed, no K2; adds to D-c479, D-b744. 2026-12-23, qwen/qwen3.5-9b, OpenRouter pinned to DeepInfra, bf16 (request filter; not stated in the response), prompt v2. reasoning.enabled=false works: 0 reasoning tokens. Smoke E-a4ed: 0/150 format errors. Median/p95/max: tokens in 1413/4413/4607, out 66/99.5/118; latency 2068/3391/4577 ms. Verdicts: 65 normal, 85 anomalous, 0 uncertain. Paid 0.0234 USD, at 0.08/0.12 USD per 1M in/out. Prompts over 4607 tokens are untested.
Why: Rule of D-5c2b: at most 3/150 format errors passes. Verdict shares are recorded, not used to change the prompt.

## D-f84a · 2026-12-23 · llm · feat/stage-8-smoke
Before the v2 freeze and the pilot, check the 8 longest prompts of the whole BGL log (configs/experiment/verify_bgl_long.yaml): 3 val windows and 5 test windows of about 28,800 tokens. Prompts above 25,000 tokens exist in the test split only. Technical check: format errors, tokens, latency. No label is read and the verdicts do not change the prompt.
Why: User 2026-12-23: the smoke test covers prompts up to 4,607 tokens only.

## D-85a9 · 2026-12-23 · scope · feat/stage-8-smoke
configs/experiment/verify_bgl_long.yaml: new, outside the S8-4 plan; it holds the settings of the long-prompt check.
Why: User 2026-12-23 asked for the check after S8-4; parameters belong in configs.

## D-90ff · 2026-12-23 · llm · feat/stage-8-smoke
Result of the check in D-f84a, run E-306e, 2026-12-23, same model, provider and prompt as D-675c: 0/8 format errors, 0 reasoning tokens, all finish_reason stop. Tokens in 21649 to 28926, out at most 88; latency median 4106 ms, max 5501 ms; paid 0.0173 USD. The provider counted 15 tokens more than the local tokenizer on every window compared, so the prompts were not cut. Closes the gap 'prompts over 4607 tokens are untested' of D-675c.
Why: User 2026-12-23 asked for this check before the v2 freeze and the pilot. Correctness is unknown: no label was read.

## D-0f41 · 2026-12-23 · llm · feat/stage-8-smoke
Prompt v2 (configs/llm/prompt/v2.yaml) is frozen on 2026-12-23, before the pilot (frozen: true); updates 'still frozen: false' in D-9f93. Its text is the one used in runs E-320e, E-a4ed and E-306e, so their cached answers stay valid. v2 is never edited; a wording change goes into a new version and is logged. After the pilot only output-format changes are allowed (D-6367).
Why: User 2026-12-23: 0 format errors in the 158 windows of the smoke test and the long-prompt check. The verdicts were not used to choose or change the wording, and no label was read.

## D-2df4 · 2026-12-23 · scope · feat/stage-8-smoke
configs/llm/prompt/v2.yaml, tests/test_llm_prompt.py: outside the S8-4 plan, changed for the v2 freeze. Two assertions (test_llm_prompt.py, test_llm_runner.py) went from frozen is False to frozen is True; nothing else in them changed.
Why: User 2026-12-23 agreed to the two test changes before they were made.

## D-06dd · 2026-12-23 · llm · feat/stage-8-contamination
S8-5 sample: 200 lines per dataset drawn at random with seed 0 from the content column, distinct contents, at least 4 words. A line is split by words: the first len//2 words are given, the rest is the target. Match = identical, case included, after collapsing whitespace; an echoed first half is removed first. One call per line, no reminder; invalid JSON or a blank answer is a non-match and is counted.
Why: User 2026-12-23, before any call: of 200 plain random BGL lines, 28 repeat another one and 92 have fewer than 4 words, too short to split. No label is read.

## D-8b3f · 2026-12-23 · llm · feat/stage-8-contamination
R7 trigger (spec section 8): exact-match rate of at least 5%, judged per dataset, on the sampled lines whose second half holds a number that is not in the first half (a word with a digit in it, punctuation aside). The rate over all lines is reported next to it. Prompt c1 (configs/contamination/default.yaml) is final.
Why: User 2026-12-23, before any call: in 7 of the 140 BGL lines of the old rule every number can be copied from the first half (interrupt counters of 0); those alone are 5% and could trigger R7 without any memory of the data.
Supersedes: D-fcde

## D-1054 · 2026-12-23 · llm · feat/stage-8-contamination
S8-5 result under D-8b3f: R7 not triggered. 2026-12-23, qwen/qwen3.5-9b, OpenRouter pinned to DeepInfra, prompt c1. Lines with a new number: BGL 0/133 match (E-d1f5), HDFS 0/200 (E-279d); all lines: 1/200, 0/200. Weak evidence: 76 BGL and 31 HDFS answers cut in a loop, 57 and 61 only repeat the first half; real attempts on new-number lines: 37/133, 108/200. R7 is in spec 9.1, not 8 as D-8b3f says.
Why: Rule and prompt were set before the first call and not changed after it. No cut answer starts with the right text.

## D-64a7 · 2026-12-24 · scope · docs/spec-v0.3.5
Main gap: how well confirmation rules contain a real LLM's wrong verdicts once they are stored in the registry (RQ4). RQ1, what the LLM adds over novelty and keyword rules, is the central question but not claimed as new. No claim of a first cascade or a first cost curve. The gap stands only if LogPipe and DA-MLAD do not already confirm stored verdicts (Q13).
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run.

## D-53d4 · 2026-12-24 · evaluation · docs/spec-v0.3.5
New rows without an LLM: keyword on a new template (error, fail, fatal, exception, panic, abort, terminated; fixed list) and detector + filter. Routing-only now includes the filter. Minimum bar on BGL test at the fixed main setting: F1 above routing-only, the keyword rule, the trivial baselines and detector-only, paired interval above 0. The count condition is dropped.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. An LLM that always answers normal passes a count rule.

## D-b2fe · 2026-12-24 · cascade · docs/spec-v0.3.5
Registry, changes D-f17c: a template is FLAGGED after A = 3 anomalous verdicts on 3 different normalized windows that cite one of its lines; templates without a cited line are not updated. K = 3 and U = 3 stay. The counter that reaches its limit first settles the template. Closes Q15.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. Counting each normalized window once for A, as for K: a repeat only returns the cached verdict. That detail agreed 2026-12-25.

## D-d13b · 2026-12-24 · cascade · docs/spec-v0.3.5
A known template whose Drain text was not seen in train (Drain widened it) counts as new. Registry key: (Drain id, text). Once ALLOWED, its events stay in the gate-1 sequence. Tracked for train templates only.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. Drain merged 'failed: Input/output error' into the id of 'failed: Permission denied'. Key and gate-1 handling agreed 2026-12-25.

## D-b3bb · 2026-12-24 · evaluation · docs/spec-v0.3.5
RQ2 varies the registry policy (K and A in {1, 3, 5}, cited or every open template, no registry), replayed from LLM-only's cache. Main setting fixed: rho = 1%, K = A = U = 3, cited only. The rho grid is a diagnostic. Closes Q4.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. At most 9 of 805 BGL test anomalies are left for gate 1. Fixing rho at the default 1% agreed 2026-12-25.

## D-55cc · 2026-12-24 · evaluation · docs/spec-v0.3.5
Pilot on all 902 new-template windows of the BGL validation period (627 anomalous, 275 normal), no sampling. K3 uses J only: go if the lower 95% bound of J > 0, no-go if J <= 0, otherwise LLM-only on test decides by the same rule on its new-template windows. Changes D-5d8a and D-1aa8; the prompt freeze of D-6367 stays.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. The old sample gives 211 windows, not 300, and reads the test split. 902 instead of 842 because widened templates count.
Supersedes: D-77c2

## D-dd63 · 2026-12-24 · evaluation · docs/spec-v0.3.5
Validation labels may be read for two things, before LLM-only runs on test: K3 and the hypothesis thresholds. Never for detectors, detection thresholds, the prompt or the choice of windows. Changes A3, invariant 5 in AGENTS.md and the timing in D-3500.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. The cascade is replayed from LLM-only's cache, so thresholds set after LLM-only on test would not be predictions.

## D-6dfb · 2026-12-25 · evaluation · docs/spec-v0.3.5
H1 is stated on the windows routing-only flags: specificity at least delta-c, at most delta-r of the recall lost, and F1 above the keyword rule. J = specificity + recall - 1 is Youden's index (Youden 1950). Delta-p and rho* are dropped. Precision stays in every table.
Why: User 2026-12-25 agreed after asking for a reason. Thresholds are set on validation (70% of new-template windows anomalous) and used on test (16%); precision moves with that share, specificity and recall do not.

## D-76fa · 2026-12-24 · evaluation · docs/spec-v0.3.5
BGL intervals resample whole calendar days; HDFS keeps the block bootstrap of D-b6c5. F1 and J are also reported with each of the five largest groups of equal N(S) left out.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. One burst fills 2,687 consecutive windows, against blocks of 22. The day as the unit agreed 2026-12-25: no long run of equal N(S) on test crosses midnight.

## D-205e · 2026-12-24 · evaluation · docs/spec-v0.3.5
The verifier runs 3 times on the new-template test windows of BGL. Replicate i pairs detector seed i with LLM run i. Replaces the 500-window determinism subset.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. Detector seeds change almost nothing on BGL. The pairing agreed 2026-12-25; the index has no meaning of its own.

## D-102f · 2026-12-24 · scope · docs/spec-v0.3.5
The LLM stays on HDFS and verifies every gate-1 flagged session that the filter leaves (about 2,300 per seed), against detector + filter. Prediction written first: it may lose, because many anomalies are short sessions that look normal. Changes the sampling in D-086d. Closes Q8.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. HDFS is the dataset that tests the lightweight model together with the LLM.

## D-d589 · 2026-12-24 · scope · docs/spec-v0.3.5
Main cost figures: LLM calls and tokens, then latency; USD is secondary and dated. A local GPU is future work; no change of serving before the deadline.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run.

## D-c7a2 · 2026-12-24 · evaluation · docs/spec-v0.3.5
The A2' ablation (unfiltered train) on BGL is required, runs in M4 and is never reduced. It stays a labeled ablation (invariant 3).
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. Filtering by label also decides which templates count as new.

## D-8f35 · 2026-12-24 · evaluation · docs/spec-v0.3.5
Evidence precision and Hit@k are reported next to a trivial explainer: cite the first new-template line, or all of them.
Why: User 2026-12-24 agreed in the spec review, before the pilot and any cascade run. On BGL it already reaches a Hit@1 of about 0.60.

## D-3d01 · 2026-12-25 · cascade · docs/spec-v0.3.6
Registry, completes D-b2fe: an uncertain verdict also counts once per normalized window, as for K and A. U = 3 means 3 uncertain verdicts on 3 different normalized windows.
Why: User 2026-12-25 agreed in the plan review, before the pilot and any cascade run. A repeated window only returns the cached verdict, so counting it again adds no evidence.

## D-b90a · 2026-12-25 · data · docs/spec-v0.3.6
The 70 / 10 / 20 chronological split is final. Closes Q3.
Why: User 2026-12-25 agreed in the plan review, before the pilot and any cascade run. Every main run already uses it.

## D-0d1d · 2026-12-25 · evaluation · docs/spec-v0.3.6
The 95% agreement threshold of R8 is dropped. Label agreement between the 3 runs of D-205e is always reported, with the F1 range; no value triggers a fallback. Closes the rest of Q10.
Why: User 2026-12-25 agreed in the plan review, before the pilot and any cascade run. The three runs already put the variation into every cascade row.

## D-fc18 · 2026-12-25 · data · docs/spec-v0.3.6
S8-6 takes each line's Drain id and template text from data/parsed/ by line_pos (its row number there). The new-template code lives in src/cascadelad/verifiers/, not src/cascadelad/data/.
Why: User 2026-12-25 agreed in the plan review, before the pilot and any cascade run. The processed windows hold no Drain id or text, and an edit under src/cascadelad/data/ changes every parsed and processed key (D-6c03, D-424f).

## D-3258 · 2026-12-25 · llm · docs/spec-v0.3.6
Breakdown of the D-1054 counts, same runs, no new call. 'Only repeat the first half' = the answer equals the first half or its last words. Lines with a new number: BGL 133 = 54 cut + 42 repeats + 37 real attempts; HDFS 200 = 31 + 61 + 108. The 76 and 57 of D-1054 are over all 200 BGL lines. Distinct prompts: 154 BGL, 132 HDFS. 0 of 37 leaves a 95% upper bound of about 8%, above the 5% limit of R7; 0 of 108 about 3%. The bounds treat lines as independent. R7 stays not triggered.
Why: Recount from completions.jsonl of E-d1f5 and E-279d on 2026-12-25; D-1054 mixes two denominators.

## D-35e6 · 2026-12-25 · evaluation · feat/stage-8-pilot
Module places: verifiers/new_templates.py (N(S)), verifiers/normalize.py (n(S)), methods/gate_baselines.py (keyword, detector + filter, routing-only), mode pilot in verifiers/runner.py (reads no label), evaluation/pilot.py (the only place where pilot verdicts meet labels), cluster bootstrap and J in evaluation/metrics.py.
Why: User 2026-12-25 agreed in the plan review of S8-6 to S8-10, before any pilot verdict or S8-9 number was seen.

## D-b897 · 2026-12-25 · evaluation · feat/stage-8-pilot
S8-7 and S8-9: D_val+ (validation period with its anomalous windows) is never used for fit, early stopping, detection thresholds or the prompt. Its label-stripped windows may be scored by the detector for evaluation. run_pipeline refuses drop_train_anomalies=true with drop_val_anomalies=false; the A2-prime ablation (both false) still runs.
Why: User 2026-12-25 agreed in the plan review of S8-6 to S8-10, before any pilot verdict or S8-9 number was seen. S8-9 needs detector scores on the validation period, which the words 'no detector reads it' seemed to forbid.

## D-8981 · 2026-12-25 · evaluation · feat/stage-8-pilot
A bootstrap resample without a normal or without an anomalous window has no J: it is left out of the interval and the number of such resamples is reported. One S8-9 run covers detector seeds 0, 1 and 2, so there is one run per dataset and period. Among groups of equal N(S) of the same size, the one with the earlier first window comes first.
Why: User 2026-12-25 agreed in the plan review of S8-6 to S8-10, before any pilot verdict or S8-9 number was seen. Reading 0/0 as 0 would pull J down; HDFS content is then loaded and normalized once.

## D-3abc · 2026-12-25 · llm · feat/stage-8-pilot
n(S): each content line gets four replacements, in order: block id -> <BLK>, IP with optional port -> <IP>, path starting with /, ./ or ../ -> <PATH>, number -> <NUM> (MAC-like address, 0x hex, 8-digit hex, hex of 4+ characters with a digit, digits inside words). Line order is kept, repeats are not collapsed. The regexes live in verifiers/normalize.py and do not change after results are seen.
Why: User 2026-12-25 agreed in the plan review of S8-6 to S8-10, before any pilot verdict or S8-9 number was seen. Checked on train lines only.

## D-dc39 · 2026-12-25 · scope · feat/stage-8-pilot
tests/test_llm_runner.py: test_s8_4_unknown_mode_raises uses mode="no_such_mode" instead of mode="pilot". The assertion is unchanged.
Why: User 2026-12-25 agreed: pilot is a real verify.mode since S8-10, so it can no longer stand for an unknown one.

## D-2740 · 2026-12-25 · scope · feat/stage-8-pilot
Step 6 files are written while step 5 is still open: configs/experiment/evaluate_bgl_pilot.yaml, scripts/evaluate_pilot.py, src/cascadelad/evaluation/pilot.py, tests/test_pilot_eval.py
Why: The approved plan runs steps 5 and 6 in parallel; all four files are listed in step 6, and the scope check only allows files up to the first unticked step.

## D-30a9 · 2026-12-25 · evaluation · feat/stage-8-pilot
K3 is go (E-7db6, E-313c): J = 0.0166, 95% CI by day [0.0006, 0.0767] on the 902 pilot windows. Caveats: 896 of 902 verdicts are anomalous, so R1 has occurred (5 of 275 false positives cleared, 1 of 627 true positives lost); the lower bound is within bootstrap noise of 0 (not above 0 for 9 of 20 seeds) and below 0 without the largest N(S) group; F1 is 0.0228 below the keyword rule, CI [0.0032, 0.0495].
Why: User 2026-12-25, before the planned 2027-01-04: the rule was fixed before the result and is applied as written; weak evidence.

## D-bb50 · 2026-12-25 · scope · feat/stage-8-pilot
Merged from feat/gate-baseline-tables, outside the Stage 8 plan: configs/aggregate.yaml, results/tables/bgl.md, results/tables/hdfs.md, src/cascadelad/evaluation/aggregate.py, tests/test_aggregate.py, tests/test_aggregate_config.py, tests/test_aggregate_script.py
Why: User 2026-12-25 approved the separate plan for the S8-9 result tables and asked to merge that branch into feat/stage-8-pilot (2617580).

## D-14b6 · 2026-12-28 · method · claude/project-thread-j1f3vh
Spec v0.4: gate 2 asks the LLM once per new template (first line, classes A/B/C) and flags it only if the recorded severity is FATAL or FAILURE; without a severity field the probabilities of two LLMs are averaged. The v0.3 cascade stays as a comparison row.
Why: User 2026-12-28 approved v0.4. The pilot's window verdicts were 896 of 902 anomalous (D-30a9); exploratory F1 on the training folds 0.953 against 0.745 for keywords and 0.906 for severity alone.

## D-8295 · 2026-12-28 · data · claude/project-thread-j1f3vh
Thunderbird (first 10M lines) returns for gate 2, scored on rolling folds; nothing is chosen on its labels.
Why: User 2026-12-28 approved it with v0.4. BGL is the only log with a severity field here, and the 20% test split of Thunderbird holds only about 29 anomalous windows.

## D-7b43 · 2026-12-28 · protocol · claude/project-thread-j1f3vh
Labels inside the train period may be used to choose the LLM question, its unit and the confirmation rule. Invariant 5 in AGENTS.md is extended; detectors, thresholds, validation and test are unchanged.
Why: User 2026-12-28 allowed it explicitly.

## D-87b3 · 2026-12-28 · llm · claude/project-thread-j1f3vh
v0.4 runs Qwen3.5-9B and Llama 3.1 8B locally as Q4_K_M GGUF files pinned by SHA-256, on CPU with llama.cpp.
Why: User 2026-12-28 chose this over more OpenRouter budget: free, repeatable, and the exploratory numbers come from these files.
## D-2124 · 2026-12-25 · cascade · feat/stage-9-cascade
A gate-1 flagged window without a stored verdict keeps its alert, as in routing-only (on_missing_gate1: keep_flag). It is counted as unverified and as a call the cascade needs, without tokens. A missing verdict at gate 2 is always an error.
Why: User 2026-12-25 accepted it in the Stage 9 plan review, before any cascade replay was seen. No new LLM call; 39/39/38 windows per detector seed on the validation period, 78 distinct, the same in both systems.

## D-86eb · 2026-12-25 · llm · feat/stage-9-cascade
The verifier runner may send calls in parallel: verify.max_workers, default 1, 8 for LLM-only on BGL test. Records stay in window order. The run index of D-205e enters the cache key only from run 2 on and is never sent to the provider.
Why: User 2026-12-25 accepted it in the Stage 9 plan review, before any cascade replay was seen. The pilot sent 750 calls in about 38 minutes, so 9,497 windows one by one would take about 8 hours.

## D-225d · 2026-12-25 · cascade · feat/stage-9-cascade
Stage 9 module places: verifiers/registry.py, verifiers/judgements.py (verdict to cited lines), methods/cascade.py (pure rules: routing, gate 1, replay), methods/llm_only.py, methods/cascade_run.py (loads data and writes files, no label), evaluation/cascade_eval.py (the only place where cascade decisions meet labels), scripts/replay_cascade.py, scripts/evaluate_cascade.py.
Why: User 2026-12-25 accepted it in the Stage 9 plan review, before any cascade replay was seen. cascade.py stays small enough to review line by line; same label boundary as the pilot.

## D-4e6e · 2026-12-25 · cascade · feat/stage-9-cascade
Gate-2 cache with several new templates: a window hits when any open e in N(S) has (e, n(S)) stored; the verdict judged first is used, and it is stored under every open e. Windows with the same n(S) and different text share the first verdict; those whose own verdict differs are counted.
Why: User 2026-12-25 accepted it in the Stage 9 plan review, before any cascade replay was seen. The verdict is about the whole window. No effect on the pilot: windows of equal n(S) have equal N(S) there.

## D-bc51 · 2026-12-25 · cascade · feat/stage-9-cascade
A cached verdict keeps its citations as line offsets in the window, not as prompt line numbers. Gate 1 and gate 2 have separate caches. A format error is not cached.
Why: User 2026-12-25 accepted it in the Stage 9 plan review, before any cascade replay was seen. On the pilot 2 groups of equal n(S) collapse repeated lines differently, so prompt line numbers do not align.

## D-6e33 · 2026-12-25 · scope · feat/stage-9-cascade
Step 4 files are written while step 3 is open: src/cascadelad/methods/cascade.py, src/cascadelad/methods/llm_only.py, tests/test_cascade.py, tests/test_llm_only.py
Why: The approved Stage 9 plan runs these steps in parallel; every file is listed in its step, and the scope check only allows files up to the first unticked step.

## D-89a6 · 2026-12-25 · scope · feat/stage-9-cascade
Step 6 files are written while step 5 is open: src/cascadelad/evaluation/cascade_eval.py, scripts/evaluate_cascade.py, configs/experiment/evaluate_replay_bgl_val.yaml, tests/test_cascade_eval.py
Why: The approved Stage 9 plan runs these steps in parallel; every file is listed in its step, and the scope check only allows files up to the first unticked step.

## D-7c42 · 2026-12-25 · evaluation · feat/stage-9-cascade
Hypothesis thresholds, fixed before any LLM-only run on test: delta-c = 0.34 (Spec_flag at least), delta-r = 0.03 (recall lost at most), k = 10 (LLM-only to cascade, for LLM calls and for input tokens, both), delta-4 = 0.05 (gain in J, A = 3 over A = 1, on new-template windows). Closes Q5.
Why: User 2026-12-25 agreed. delta-c and delta-r are the keyword rule on validation, rounded (107/314 cleared, 17/627 lost; E-d7a5): the LLM must match a rule that needs no call. k is below the 27 seen in calls (4747/174; E-1628) as test has more new-template windows. delta-4 is a judgment, not derived.

## D-1256 · 2026-12-25 · evaluation · feat/stage-9-cascade
How H1, H2 and H4 are judged on test: the mean over the 3 replicates is compared with the threshold. For H4 and for the F1 part of H1 (cascade minus keyword rule), the lower bound of the paired 95% interval must also be above 0.
Why: User 2026-12-25 agreed, with the thresholds. On validation (E-d7a5) the main policy has Spec_flag 0.016, recall lost 0.002, gain in J 0.0145 [0.0026, 0.0582] and F1 0.043 below the keyword rule, so H1 and H4 are expected to fail on test; recorded as a prediction before the test result.

## D-c84d · 2026-12-27 · evaluation · feat/stage-9-bgl-test
Test labels are opened once, after LLM runs 2 and 3 on the new-template test windows and the three label-free replays exist. No evaluation on replicate 1 alone.
Why: User 2026-12-27, before any test label met a verdict. Keeps the single test evaluation of invariant 5(b), and runs 2 and 3 are made without knowing the result.

## D-d213 · 2026-12-27 · evaluation · feat/stage-9-bgl-test
Where a rule asks for a 95% lower bound above 0 (H4, the F1 part of H1, the minimum bar of spec 4.6), the bound must be above 0 in each of the three replicates, and the mean difference above 0 too. Makes D-1256 precise.
Why: User 2026-12-27, before any test label met a verdict. Stricter than one interval for the mean difference, and it needs no new formula.

## D-d2ec · 2026-12-27 · evaluation · feat/stage-9-bgl-test
The rules that judge H1, H2, H4 and the minimum bar, and the agreement between LLM runs, are pure functions in the new module src/cascadelad/evaluation/replicates.py. One replay run per replicate; cascade_eval joins them.
Why: User 2026-12-27 agreed to the module: short enough to review line by line, while cascade_eval.py already has 912 lines.

## D-6040 · 2026-12-28 · scope · feat/stage-9-bgl-test
AGENTS.md: changed by the agent-kit 0.8.0 upgrade (merge ccb329c)
Why: the user asked to update agent-kit to its latest version; not part of the Stage 9 plan

## D-a051 · 2026-12-28 · scope · feat/stage-9-bgl-test
CLAUDE.md: changed by the agent-kit 0.8.0 upgrade (merge ccb329c)
Why: the user asked to update agent-kit to its latest version; not part of the Stage 9 plan

## D-2dfb · 2026-12-28 · evaluation · claude/project-thread-j1f3vh
The v0.3 cascade on BGL test is evaluated on LLM run 1 only; runs 2 and 3 are not completed, and the partial run 2 is not used. Detector seeds stay 3. BGL test labels stay closed until v0.4 is frozen, its test answers are stored and the user says yes; they are then opened once for every system.
Why: User 2026-12-28 (decision card), closes Q16. v0.3 is only a comparison row since v0.4, and more runs need a larger OpenRouter budget. Replaces, for v0.3, the three LLM runs of D-205e; the thesis states that this row has no spread between LLM runs.
Supersedes: D-c84d

## D-222a · 2026-12-28 · freeze · claude/project-thread-j1f3vh
Gate 2 of spec v0.4 is frozen at commit a06d466: prompt template_v1, both model files, the confirmation rules, the keyword list, the folds and the metrics code. On Thunderbird (no severity) the v0.4 row is two_models; the other rows are comparisons. Later commits may add code that only stores answers, and may not change these parts.
Why: The user merged PR 6 after the request to review it line by line before Thunderbird. No Thunderbird label had been read by a person or a result; S11-9.

## D-48c6 · 2026-12-28 · evaluation · claude/project-thread-j1f3vh
Gate 2 is also run once on lines 160,000,001 to 170,000,000 of Thunderbird, the slice of Guan et al. (2025). Prompt, models, rules, folds and metrics stay as frozen in D-222a. Both slices are reported side by side. H4-T stays failed on Thunderbird whatever this slice shows; the second slice only says whether the failure depends on the slice.
Why: User 2026-12-28 (decision card), after the result on the first 10M lines was known. The spec had named the wrong lines as the papers' slice. Before this decision only the number of alert lines per 10M block had been counted on the new slice.

## D-ad4d · 2026-12-28 · evaluation · claude/project-thread-j1f3vh
The BGL test labels are opened now, once, for every system: v0.4 (stored answers E-9f5e) and the v0.3 row (LLM run 1, D-2dfb). After this BGL test is no longer fresh evidence for any changed method.
Why: User 2026-12-28 (decision card), after the result on both Thunderbird slices. The v0.4 row on BGL uses severity and does not depend on the part that is weak on Thunderbird.

## D-5b23 · 2026-12-29 · demo · claude/project-thread-j1f3vh
The demo is a static HTML page: one command writes one self-contained file from stored runs. No new dependency.
Why: User 2026-12-29 (decision card), closes Q14. The demo only replays stored results, and one file opens without a network at the defense.
## D-9767 · 2026-12-29 · evaluation · claude/project-thread-9iu3yk
BGL test labels are read a third time (E-cfff), only for the error analysis and the demo. evidence.parquet of that run holds every labelled line, so neither needs another read. Causes of LLM errors were fixed on the folds and validation before it.
Why: User 2026-12-29 (decision card and approved plan). The method is frozen and the predictions were stored, so the read cannot change a result.

## D-a7ac · 2026-12-29 · demo · claude/project-thread-fc33cv
The demo is one static HTML file, built by scripts/build_demo.py from stored runs (E-cfff, E-3e7d) and opened offline: no Streamlit, no live mode, file not committed. It shows what v0.4 stored (A/B/C probabilities, severity, lines of flagged templates) and drops DeepLog line scores, written reasons, the K/A selector and token counts. Closes Q14.
Why: User 2026-12-29 (cards and approved plan). v0.4 runs no gate 1 on BGL and its LLM answers with one letter; Streamlit adds a dependency and a server.

## D-f188 · 2026-12-29 · evaluation · claude/project-thread-x3qxof
The A2' ablation (D-c7a2) runs gate 2 of v0.4 only, on BGL; no DeepLog retraining, no v0.3 cascade. Known templates then come from every earlier window, read without labels (template_gate.drop_known_anomalies=false). The option is added to the folds code frozen by D-222a, default unchanged. Prediction before any A2' run: recall falls sharply, on validation to at most about 0.22 (139 of 628 windows).
Why: User 2026-12-29 (decision cards and approved plan). v0.4 runs no gate 1 on BGL.

## D-5e81 · 2026-12-29 · evaluation · claude/project-thread-x3qxof
The BGL test labels are read a fourth time, once, by two scoring commands run back to back: gate 2 under A2' and the v0.3 policy table (RQ4). Both only after the A2' predictions are stored.
Why: User 2026-12-29 (decision card). A2' on test is an ablation, not fresh evidence (D-ad4d).
## D-2590 · 2026-12-29 · paper · claude/project-thread-bqlbp3
The paper's claims follow the v0.4 results: on BGL most of the advantage comes from the severity (F1 0.949 alone, 0.972 with the LLM, 0.585 LLM alone); a second LLM is not a reliable substitute where the log has no severity. H1-T, H1-S, H2-T and H4-T keep their wording; their outcomes are added next to them, H2-T and the Thunderbird part of H4-T as failed.
Why: User 2026-12-29 (approved plan). The old text promised a second model where there is no severity and far fewer LLM calls; the results support neither. Method, data and metrics stay frozen.

## D-aab9 · 2026-12-29 · infra · claude/project-thread-mu7plo
GitHub Actions runs two jobs, lint (ruff check, ruff format --check) and test (pytest), on every pull request, on Python 3.12 with the versions of uv.lock. main is protected: pull request only, both checks required, no approval required, no bypass, no force push. diff-cover stays in the local vf.
Why: Nothing checked a pull request on GitHub before; approval is off because the only maintainer cannot approve their own pull request.
