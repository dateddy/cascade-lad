# Full HDFS prepare: purge rate, time and memory

Measured from the full-HDFS DeepLog runs of 2026-11-25 (`max_lines: all`, clean git tree). Sources are
the `[data]` sections of each run's `run.log`. Backlog items: "check the purge rate on full HDFS" and
"run the full-HDFS prepare once" (D-cd49).

## Purge rate (chronological split, `purge: true`)

Source: `runs/2026-11-25_hdfs_deeplog_chrono_seed0/run.log` (E-3f31, processed key `8d818809770dd4a5`).
The cut is 0.7 / 0.1 / 0.2 of 575,061 blocks. Purging runs first, then anomalous blocks are dropped.

| Part  | Blocks before purge | Purged | Purge rate | Anomalous dropped | Kept    |
|-------|--------------------:|-------:|-----------:|------------------:|--------:|
| train | 402,542             | 45,406 | 11.3%      | 11,674            | 345,462 |
| val   | 57,506              | 29,022 | **50.5%**  | 638               | 27,846  |
| test  | 115,013             | 0      | 0%         | not dropped       | 115,013 |

Comparison:
- HDFS_2k: 85 of 219 val blocks purged (38.8%). Full HDFS is higher, not lower.
- Random split (E-99e4, no purge): val keeps 55,759 blocks. The chronological val set is half that
  size (27,846, 49.9%).

Why val loses so much: HDFS blocks live long, so many blocks that start in the val window end after
the first test block starts. Val is only 10% of the blocks, so the boundary on each side removes a
large share of it.

Consequences to keep in mind:
- Early stopping and `val_percentile` thresholds read 27,846 normal val blocks. That is still large
  enough for a p99 threshold, but the val set leans toward short-lived blocks.
- This is not a leak and does not change any invariant. It only shifts what "normal" val looks like.

## Time

| Run | Parse cache | Load (11,175,629 lines) | Prepare total (setup to `[data]`) |
|-----|-------------|------------------------:|----------------------------------:|
| `2026-11-25_hdfs_deeplog_random_seed0` (E-99e4) | miss | 1 min 13 s | **8 min 50 s** |
| `2026-11-25_hdfs_deeplog_chrono_seed0` (E-3f31) | hit  | 1 min 45 s | 4 min 24 s |
| `2026-12-09_hdfs_pca_chrono_seed0` (E-ba2e)      | miss | 1 min 42 s | **7 min 44 s** |
| later runs (processed cache hit)                 | not run | not run | 11–12 s |

Drain parse with `fit_on=stream` over the full log took about 6 min 50 s (E-99e4) and 5 min 27 s
(E-ba2e, parse through grouping and split, from the `cache miss` line to `[data]`). The load reported
`0 extra from multi-block lines`: no line in HDFS_v1 names two different blocks.

## Peak memory

**Measured 2026-12-09 (E-ba2e, `2026-12-09_hdfs_pca_chrono_seed0`): 2.67 GB peak working set** of the
Python process for a cold run (parse and processed caches both missed because the hash of
`src/cascadelad/data/` had changed). The run covered load, Drain parse, grouping, split, vocab,
PCA fit and evaluation; the whole `ex` command took 8 min 38 s, git tree clean (c03385d).

Method: a PowerShell loop read `PeakWorkingSet64` (the OS-kept peak) of every `python` process
started after it, every 0.5 s, and kept the maximum per process. The other processes (`ex`, `uv`)
stayed under 0.1 GB. The machine was otherwise idle.

This is about half the earlier estimate of 5.3 GB (D-cd49: 1M lines peak 0.47 GB, extrapolated
linearly to 11.2M lines), so a full-HDFS prepare fits in the 7.7 GB of this machine with room to spare.
