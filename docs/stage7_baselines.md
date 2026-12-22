# Stage 7 baselines: runs, timings, findings

Tables: `results/tables/hdfs.md`, `results/tables/bgl.md` (made by `scripts/aggregate_results.py`).
All runs: 2026-12-10, chronological split, seeds 0, 1, 2, clean git tree, run through `ex`
with `scripts/evaluate.py`. The data code is unchanged since c03385d, so the processed and
parse caches hit in every run (`processed cache: hit`, `parse cache: not run`).

## Runs

Train time is the sum of `time_s` in `history.csv`; PCA has no epochs, so its column is the wall
time of the whole `ex` command (cache hit). `ms/win` is test inference per window.

| Run | E-id | Epochs | Train / wall time | ms/win |
|---|---|--:|--:|--:|
| hdfs pca chrono seed0 | E-095d | - | 39 s | 0.004 |
| hdfs pca chrono seed1 | E-6fb0 | - | 34 s | 0.004 |
| hdfs pca chrono seed2 | E-88e9 | - | 33 s | 0.004 |
| bgl pca chrono seed0 | E-9e12 | - | 2 min 14 s | 0.011 |
| bgl pca chrono seed1 | E-54b5 | - | 13 s | 0.010 |
| bgl pca chrono seed2 | E-89a4 | - | 11 s | 0.012 |
| bgl deeplog chrono seed0 | E-9cc4 | 8 | 28 min 25 s | 2.728 |
| bgl deeplog chrono seed1 | E-52e5 | 15 | 55 min 3 s | 3.445 |
| bgl deeplog chrono seed2 | E-1b46 | 13 | 48 min 38 s | 2.385 |
| hdfs deeplog chrono seed0 | E-a372 | 10 | 55 min 32 s | 0.196 |
| hdfs deeplog chrono seed1 | E-2671 | 9 | 49 min 47 s | 0.181 |
| hdfs deeplog chrono seed2 | E-b2a4 | 6 | 33 min 5 s | 0.179 |
| hdfs deeplog random seed0 (comparison) | E-9153 | 39 | 3 h 54 min | 0.227 |

About 3.5 min per epoch on BGL and 5.5 to 6 min per epoch on HDFS (CPU).

## Parse time

Not measured again: these runs hit the caches. Values from the prepare runs:
- Full HDFS: Drain parse (`fit_on=stream`) about 5 min 27 s to 6 min 50 s; prepare total 7 min 44 s
  to 8 min 50 s on a cache miss, 11 to 12 s on a hit (`docs/full_hdfs_prepare.md`).
- Full BGL: Drain parse 1 min 34 s; prepare total 2 min 3 s on a cache miss (`docs/full_bgl_prepare.md`).

## DeepLog HDFS, random split (comparison only)

One seed (D-7c4e), never in the main tables: F1 0.8514, P 0.7429, R 0.997, AU-PR 0.9905, FN 10, with
the label-free `val_percentile` threshold. The S6-6 check (0.908) chose g by test F1, so the two
numbers are not comparable.

## HDFS dedup view (D-8293)

Test sessions whose count vector is not in train: 1,758 of 115,013, of which 1,680 are anomalous
(95.6%); every anomaly of the test split is in this subset. PCA, DeepLog and both baselines flag
the whole subset, so F1 = 0.9773 for all of them. The dedup F1 therefore does not separate methods;
the main tables do. AU-PR on the subset still differs (PCA 0.940, DeepLog 0.996).

## BGL: PCA and DeepLog flag no window (F1 = 0)

Checked on `scores.parquet` of DeepLog seed 0 (read only, nothing changed):
- 5.27% of val windows and 51.56% of test windows contain `<UNK>`; all of them score exactly 1.0
  (D-0b2f). No window without `<UNK>` reaches 1.0.
- The `val_percentile` threshold (target val flag rate 1%) lands on tau = 1.0. With the tie rule
  (D-f7a6) `>` gives val flag rate 0.0%, `>=` would give 5.27%; `>` is nearer the target, so it is
  chosen, and then no test window has score > 1.0: FP = TP = 0, F1 = 0.
- In the test split, P(anomaly | window with `<UNK>`) = 0.1625, against 0.0020 without. The DeepLog
  ranking on BGL is mostly "has `<UNK>` or not": the 4,897 tied windows at 1.0 give R@10% = 0.1918
  and R@20% = 0.3837 in all three seeds, with different training lengths (8, 15, 13 epochs).
- Test `<UNK>` is log drift (D-6cb8). The `unseen_sequence` baseline (F1 0.2408) beats both
  detectors on BGL for this reason. No thresholds or scores were changed (invariant 5).

## BGL DeepLog retrained with end_token=false (2026-12-22, D-85ea)

The 2026-12-10 BGL runs trained with an end-of-session target, which D-a402 rules out for fixed
windows. Three new runs use `model.end_token: false`; threshold, seeds and all other parameters are
the same. The old runs stay in the table as `deeplog`, the new ones are `deeplog_noend`.

| Run | E-id | Epochs | Best epoch | Train time | ms/win |
|---|---|--:|--:|--:|--:|
| bgl deeplog noend seed0 | E-6662 | 12 | 7 | 45 min 28 s | 2.377 |
| bgl deeplog noend seed1 | E-bcb3 | 9 | 4 | 34 min 19 s | 2.425 |
| bgl deeplog noend seed2 | E-7aea | 8 | 3 | 31 min 2 s | 2.405 |

**D7-0 on real runs.** Each new `best.pt` was loaded through `score_from` and scored without
training. The two `scores.parquet` files (13,616 rows, 12 columns) were compared with
`pd.testing.assert_frame_equal(check_exact=True)`.

| Seed | Score-only run | E-id | Result |
|--:|---|---|---|
| 0 | `2026-12-22_bgl_deeplog_noend_scoreonly_seed0` | E-2186 | identical |
| 1 | `2026-12-22_bgl_deeplog_noend_scoreonly_seed1` | E-646c | identical |
| 2 | `2026-12-22_bgl_deeplog_noend_scoreonly_seed2` | E-a72f | identical |

**D7-1 on the new checkpoints** (`count_outside_topg`, E-e66d, E-cfcc, E-daa5): the largest score is
100 in all three runs, so no window counts more events than it holds (the old runs reached 101).
The threshold lands on 100, the maximum, and the `>` rule flags no window: F1 = 0.

**Old against new, `min_prob`.** Only AU-PR moves, by less than 0.0001.

| Seed | AU-PR old | AU-PR new | R@10% (both) | R@20% (both) | F1 (both) | tau (both) | val flag rate (both) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 | 0.16235 | 0.16235 | 0.1918 | 0.3837 | 0 | 1.0 | 0 |
| 1 | 0.16239 | 0.16243 | 0.1918 | 0.3837 | 0 | 1.0 | 0 |
| 2 | 0.16237 | 0.16244 | 0.1918 | 0.3837 | 0 | 1.0 | 0 |

Removing the end-of-session target does not change the BGL result. As before, the 4,897 test windows
with `<UNK>` tie at exactly 1.0, no other window reaches 1.0, and tau is exactly 1.0 (1 - tau = 0).

**D7-2 on the new runs** (`results/diagnostics/bgl_deeplog_flag_rate_sweep.md`): for val targets of 1
to 5% tau is exactly 1.0; the decision is either no window (`>`) or all `<UNK>` windows (`>=`, 51.56%
of test). Only the 10% target gives tau below 1 (1 - tau = 1.5e-05 on average over seeds).
