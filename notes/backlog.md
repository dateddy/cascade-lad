# Backlog

Work that is decided or proposed but not built (D-4a1e). Tick a box when it is done and name the
commit; do not add a decision for that. A new rule found while doing an item goes to decisions.md.
Source IDs point to decisions-archive.md unless they are still in decisions.md.

Dropped without re-audit (D-ffc3): A9, C (G2), B6 (G3), G4, G5, G6.

Dropped in spec v0.3 (D-086d): Thunderbird loader (D-cfbf).

## Before Stage 5
- [x] Merge `fix/stage-1-3-protocol` into `main`. (e8837b7)
- [x] `load_split(dir, name)` in `src/cascadelad/data/`: reads a processed parquet and turns `event_ids` into `list[int]`, with a test; every consumer of processed data uses it. Detector contract stays `list[int]`. (D-c9f0: `read_parquet` returns numpy arrays, `arr + [0, 0]` adds instead of padding.) (12b2bb5)

## G1: loader and prepare checks (D-d7e1)
- [x] Test: a line naming the same block twice (`Deleting block blk_300 file /mnt/blk_300`) gives exactly 1 row. (D-bd28) (0b5edd6)
- [x] `hdfs.py`: raise on duplicate BlockId (3 examples) and on labels outside `label_map`; drop the misleading `strict=True`; one test each. (D-3ee7) (fe8e8a3)
- [x] Keep `errors="replace"` in `hdfs.py` and `parser_check.py`, count lines with replaced bytes, print `decode errors: N` in `[data]`. CRLF fixture written with `write_bytes`, assert no content ends with `\r`. (D-eac4) (bdc15c4, 74512ff; interface 38d2e0e, D-0e63)
- [x] Print `dropped lines (no group id): N` in `[data]`. (D-109c) (74512ff)
- [x] `_hit_stats` divides by the number of test events: guard an empty test split. (D-e14d point 5) (956165c; the miss path had the same failure via `Vocab.unk_rate`)

## G2: shared hash and atomic cache-write helpers (D-d7e1)
- [x] After zip extraction write `data/raw/<ds>/.manifest.json` (size + md5 per file); on "already present" check sizes; a missing manifest means an unfinished extraction: raise. (D-c333) (35da90c; D-0303, D-ac1d, D-de16; existing data/raw/hdfs still needs the user-run `python scripts/backfill_manifest.py dataset=hdfs`)

## G3: max_lines path (D-d7e1)
- [x] `max_lines` null by default, dev slice config, `[data]` prints it. (0695b41, D-7e94)
- [x] Write `data.max_lines` to `metrics.json` (when `metrics.json` exists, Stage 4/5). (D-346d) (e6796cc)
- [x] Stage 7 aggregation script rejects runs with `max_lines != null`. (D-346d) (9478fb0)
- [x] Loader test with `max_lines: None` reading every fixture line. (D-cd49) (5601dd9)
- [x] Run the full-HDFS prepare once through `ex`, machine otherwise idle, record time and peak memory (estimate ~5.3 GB on 7.7 GB RAM: OOM risk). Only when the user says go. (D-cd49) Time done (8 min 50 s cold, no OOM; docs/full_hdfs_prepare.md); peak memory 2.67 GB, cold run E-ba2e 2026-12-09.

## Stage 4-6: decide at the stage, after explanation (D-cbb3)
- [x] Unit of evaluation: the group (D-6141). (Stage 5)
- [x] PCA input: per-group TF-IDF template count vector (D-58a7). (Stage 5)
- [x] DeepLog session score: `min_prob` = 1 - min p(actual next key), `<UNK>` = 1.0 (D-0b2f). (Stage 6)

## Stage 6-7
- [x] Contamination ablation flag (train on all train blocks, no label filter): `split.drop_train_anomalies: false` (D-bf45, D-fb5d). (22b83dd)
- [ ] Whether to run the contamination ablation stays open; needs the user's yes (invariant 3). (D-bf45)
- [x] BGL test `<UNK>` 46.6%: Drain split vs new events. Result: new events (>= 98.5%), kept as drift for RQ4; `drain_bgl.yaml` unchanged. (D-6cb8, docs/bgl_unk_investigation.md)
- [ ] On full HDFS, correlation between `<UNK>` in a test session and its label; if present report F1 with and without `<UNK>`. RQ4 needs real log evolution (BGL or synthetic changes). (D-149b)
- [x] HDFS_2k: 24 of 26 test `<UNK>` are benign blk-list delete lines; consider a mask before Stage 7. Decided: no mask (full HDFS chrono test `<UNK>` 0.06%).
- [x] (done 2026-12-10, D-8293, D-dc7e: every HDFS run writes test_dedup.*, tables in results/tables/hdfs.md; random split run E-9153, 1 seed) Stage 7, HDFS: dedup measurement (spec 5.3), reported next to the other metrics, not instead of them: metrics on the test sessions whose event sequence is not in train; splits and thresholds unchanged. Measured 2026-12-01 on full HDFS chrono (no labels read): 97.7% of 115,013 test sessions match a train sequence exactly, 98.5% match a train count vector. Decided (D-8293): every method, count vector, evaluation side. Open: random split too. Report with bootstrap CI (few sessions left).
- [x] BGL loader (`label_granularity: "line"`, `grouping.mode: fixed`); full prepare logs test 9,497 windows / 805 anomalous (S7-2). (D-cfbf, D-4141) (42edb01, 0353135)
- [x] PCA sanity check on full HDFS random split (diagnostic, like S6-6; never in results/). Random F1 0.736, oracle 0.864: code fine (E-9ae0, docs/pca_hdfs_check.md). (D-06d2)
- [x] Threats-to-validity note on val skew from purge, for every val-based threshold (PCA and DeepLog). (D-06d2; docs/spec.md 9.3)
- [ ] Stage 7: flag_rate secondary rows (labeled, every method; needs a run per method with threshold=flag_rate, or both policies in one run). Deferred. (D-06d2, D-926e) The BGL DeepLog part is covered by the gate-1 diagnostics (D-8206, plan D7-2).
- [x] After Stage 6: choose the threshold tie rule (and POT usability) from PCA + DeepLog val scores only, one rule for all methods, fixed before Stage 7 test evaluation. Evidence: E-420b PCA val 2 distinct scores, p99 val flag 0.26%, POT n_t=1. (D-a195, superseded by D-f7a6) (26d903b)

## Small, not blocking (review 2026-11-19)
- [x] docs/plan.md S2-5 says the key holds the "split boundary"; the code keys the fit mask (stricter). Reword. (docs/spec-v0.3.6)
- [x] Purge drops 85 of 219 val blocks on HDFS_2k; check the purge rate on full HDFS. Full HDFS: val 50.5%, train 11.3% (docs/full_hdfs_prepare.md).
- [x] Guard: `grouping.mode: fixed` with a `label_granularity: "group"` loader gives meaningless window labels. (6b96587)
- [x] docs/hdfs_setup_comparison.md "chọn g trên val": file replaced by docs/deeplog_reproduction.md, which states g = 9 and the label-free threshold (D-0a1b).
