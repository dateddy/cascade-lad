# PCA on full HDFS: random-split sanity check

Decision: D-06d2. Diagnostic only: nothing here goes into a `results/` table.

## Purpose

On the chronological split, PCA with the label-free `val_percentile` threshold gets F1 0.047
(E-ba2e). Published PCA numbers on HDFS are far higher. This check asks one question: **is our PCA
implemented correctly, or is the low number a property of the protocol?** We run the same code and
the same threshold rule on the random split and compare.

## Runs

Both: full HDFS_v1 (11,175,629 lines), Drain `fit_on=stream`, session by `block_id`, normal-only
train and val, PCA as in D-58a7 (TF-IDF count vector, 95% variance, SPE score), threshold
`val_percentile(99)` with the D-f7a6 tie rule, seed 0, clean tree.

| | chrono | random |
|---|---|---|
| Run | `2026-12-09_hdfs_pca_chrono_seed0` (E-ba2e, c03385d) | `2026-12-09_hdfs_pca_random_seed0` (E-9ae0, 1f64286) |
| Test sessions / anomalous | 115,013 / 1,680 (1.46%) | 115,013 / 3,368 (2.93%) |
| Vocab / test `<UNK>` rate | 21 / 0.0006 | 21 / 0.0005 |
| Time | 8 min 38 s (cold parse) | 6 min 21 s (parse cache hit, processed miss) |

## Results (label-free threshold)

| split | method | P | R | F1 | F1 95% CI | AU-PR | flag | R@10% | R@20% |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| chrono | always_anomaly | 0.0146 | 1.0000 | 0.0288 | [0.0273, 0.0303] | 0.0146 | 1.0000 | 0.1000 | 0.2000 |
| chrono | unseen_sequence | 0.6462 | 1.0000 | 0.7850 | [0.7685, 0.8005] | 0.6462 | 0.0226 | 1.0000 | 1.0000 |
| chrono | pca | 0.0239 | 1.0000 | 0.0468 | [0.0437, 0.0500] | 0.5228 | 0.6102 | 0.7560 | 0.8039 |
| random | always_anomaly | 0.0293 | 1.0000 | 0.0569 | [0.0546, 0.0591] | 0.0293 | 1.0000 | 0.1000 | 0.2000 |
| random | unseen_sequence | 0.6363 | 0.9994 | 0.7775 | [0.7622, 0.7931] | 0.6359 | 0.0460 | 0.9994 | 0.9995 |
| random | pca | 0.6790 | 0.8026 | **0.7356** | [0.7171, 0.7545] | 0.8204 | 0.0346 | 0.8859 | 0.9913 |

Rows copied from each run's `run.log` (`[eval]` tables).

## Diagnostics (from `scores.parquet`)

| | chrono | random |
|---|---:|---:|
| val sessions | 27,846 | 55,759 |
| distinct PCA val scores | 2 | 122 |
| share of val at the max score | 0.9934 | < 0.0001 |
| share of test above the val max | 0.6102 | 0.0001 |
| oracle best F1 on test (threshold chosen with test labels) | 0.7184 (P 0.71, R 0.72, flag 1.5%) | 0.8643 (P 0.94, R 0.80, flag 2.5%) |

The oracle row reads test labels to pick the threshold. It only bounds what any threshold could
reach; it is never a result (invariant 5, same use as S6-6 in D-0a1b).

## Reading

1. **The code is not the cause.** On the random split the same code and the same rule give F1 0.736
   with a val flag rate of 1.27% (target 1%), and the oracle F1 reaches 0.864 at P 0.94 / R 0.80.
   That is the precision-high, recall-moderate shape reported for PCA on HDFS in the loglizer
   literature (He et al., ISSRE 2016, report about P 0.98 / R 0.67; figure not yet checked against
   the paper).
2. **On chrono the val score distribution collapses.** 99.34% of val sessions sit at one score
   (SPE 0.0072, i.e. inside the PCA subspace), so the 99th percentile equals the max and the tie rule
   picks `>`, which flags 0% of val and 61% of test. The val sessions are almost all in-span because
   the boundary purge leaves val with short-lived blocks (docs/full_hdfs_prepare.md: 50.5% of val
   dropped); test is not.
3. **The ranking is still useful.** Chrono AU-PR 0.52 and R@10% 0.76 show PCA can still serve as a
   stage-1 ranker for the cascade, which uses top-ρ and not the threshold.
4. **Even the oracle drops from 0.86 to 0.72 on chrono**, so part of the gap is real distribution
   shift, not only the threshold.

Threat to validity (D-06d2): every val-based threshold assumes val scores represent test. Under the
chronological split with purge this assumption fails for PCA; it must be stated for DeepLog too.
