# DeepLog on HDFS: reproduction check and setup comparison

Replaces `docs/hdfs_setup_comparison.md`. Decision: D-0a1b. Spec: Section 4.4 "Reproduction check".

## Purpose

This check answers one question: **is our DeepLog implemented correctly?** It does not measure
detection performance, and its number never goes into a `results/` table.

Our label-free HDFS result (random split, F1 0.851) is below the published 0.908. The gap has two
possible causes: a bug, or a different protocol. To separate them, we run our trained model under the
protocol that produced 0.908. If the numbers match, the code is right and the gap comes from the protocol.

## Sources

- **DeepLog:** Du, Li, Zheng, Srikumar. *DeepLog: Anomaly Detection and Diagnosis from System Logs
  through Deep Learning*. CCS 2017, Sections 5.1.2–5.1.3, Tables 3–4.
- **Le & Zhang:** *Log-based Anomaly Detection with Deep Learning: How Far Are We?* ICSE 2022
  (arXiv 2202.04301), Sections 3.1.1 and 3.3–3.5, Tables 1 and 4. This is the source of 0.908
  (P 0.835, R 0.994).
- **LogADEmpirical:** the code behind Le & Zhang, <https://github.com/LogIntelligence/LogADEmpirical>,
  default branch `master`. It was read on 2026-11-26 with
  `gh api repos/LogIntelligence/LogADEmpirical/contents/<path>?ref=master`.

## Setup comparison

| | DeepLog (CCS 2017) | Le & Zhang (ICSE 2022) | cascade-lad |
|---|---|---|---|
| Input | HDFS, 11,197,954 lines | HDFS, 11,175,629 lines | raw `HDFS.log` + `anomaly_label.csv` |
| Grouping | session by `block_id` | session by `block_id` | session by `block_id` |
| Train selection | first 100,000 log lines (file order, i.e. time) | sessions shuffled, 80:20 | main: blocks sorted by start time, 0.7 / 0.1 / 0.2 with boundary purge; comparison: random |
| Train size | 4,855 normal sessions (< 1%) | 460,048 sessions | normal blocks only (A2) |
| Test | 553,366 normal, 15,200 anomalous | 115,013 sessions, 3,317 anomalous | random: 115,013 sessions, 3,368 anomalous |
| Validation | none | last 10% of training windows | separate 10% split; early stopping on val loss |
| Log keys | 29 | 48 (Drain defaults) | 21 seen in train (random), unseen → `<UNK>` |
| Input encoding | one-hot | `nn.Embedding(vocab + 1, 50)` | one-hot |
| LSTM | 2 layers × 64 | 2 layers × 128 | 2 layers × 64 |
| h / g | 10 / 9 | 10 / g chosen by **test F1** over 2..10 | 10 / 9; decision by label-free threshold |
| Padding | not described | left pad only sessions shorter than h + 1 | left pad every session with h `<PAD>` (D-01a7) |
| End of session | none | none (see below) | end-of-session class (D-a402) |
| Decision | session anomalous if any key is outside top-g | same, g tuned on test | flag if score > p99 of val scores |
| HDFS result | FP 833, FN 619, F1 ≈ 0.96 | P 0.835, R 0.994, F1 0.908 | P 0.743, R 0.997, F1 0.851 |

### Findings in the LogADEmpirical code

1. **g is chosen on test labels.** `logadempirical/logdeep/tools/predict.py`,
   `predict_semi_supervised` calls `find_best_threshold` on `test.pkl`. That function tries
   g = 10, 9, …, 2 and keeps the g with the highest test F1. The published 0.908 is therefore a
   label-tuned upper bound. Our invariant 5 forbids this for any reported result.
2. **Short sessions are caught by accident.** `logadempirical/logdeep/dataset/sample.py:125-128`
   pads on the left only sessions shorter than h + 1 = 11. Normal training sessions have at least
   13 events, so `<PAD>` never occurs in a training context and its embedding stays random. A
   session cut off after two events becomes `[pad × 9, e1] → e2`. That context is unseen in training,
   so the model's prediction is arbitrary and the session gets flagged. This explains R 0.994. Our
   implementation pads every session, so this context is normal for us. Without an end-of-session
   target, 612 of our 698 misses were such sessions (B-7b9e).
3. **The split is random.** `session_window` in `logadempirical/logdeep/dataset/session.py` ends
   with an unseeded `shuffle(results)`, and `dataset/data_process.py` takes the first `n_train`.
   The paper says HDFS "does not contain timestamp information". The raw `HDFS.log` does have a
   `yymmdd HHMMSS` timestamp on every line, from 081109 203518 to 081111 111628.
4. **`<UNK>` is handled the same way.** `unk_index = len(vocab)` is outside the output layer, so an
   unseen key is never in top-g. We do the same (D-0b2f).

## Results

The test F1 of the top-g rule as g varies, from each run's `checkpoints/best.pt` (seed 0). The best
g per column is in bold.

| g | random, end token | random, no end token | chrono, end token | chrono, no end token |
|---:|---:|---:|---:|---:|
| 2 | 0.191 | 0.180 | 0.202 | 0.247 |
| 3 | 0.300 | 0.339 | 0.340 | 0.398 |
| 4 | 0.515 | **0.756** | 0.384 | 0.724 |
| 5 | 0.895 | 0.724 | 0.799 | 0.771 |
| 6 | **0.910** | 0.698 | 0.864 | **0.788** |
| 7 | 0.902 | 0.579 | **0.883** | 0.759 |
| 8 | 0.797 | 0.566 | 0.865 | 0.749 |
| 9 | 0.761 | 0.552 | 0.883 | 0.726 |
| 10 | 0.745 | 0.516 | 0.880 | 0.706 |

The reference protocol is the random split with g picked by test F1. Under it, our model with the end
token reaches **F1 0.910** (P 0.965, R 0.861, g = 6, FP 104, FN 468), against the published **0.908**.
The difference is +0.002, so the check passes (±0.05).

The same runs scored with our label-free protocol (p99 of val scores):

| | random, end token | random, no end token | chrono, end token | chrono, no end token |
|---|---:|---:|---:|---:|
| P / R | 0.743 / 0.997 | 0.700 / 0.793 | 0.455 / 1.000 | 0.392 / 0.715 |
| F1 | **0.851** | 0.744 | 0.625 | 0.506 |
| unseen-sequence F1 | 0.778 | 0.778 | 0.785 | 0.785 |

**Sanity check.** For every run, the g = 9 row matches `n_outside_topg > 0` from the run's
`scores.parquet`, which the main pipeline wrote, with agreement 1.000000.

## Conclusion

- **The implementation is correct.** Under the reference protocol it reproduces 0.908 (0.910).
- **The gap of 0.851 against 0.908 (−0.057) is the cost of a label-free threshold.** The p99 threshold
  flags about 1% of normal test sessions (1,162 FP out of 111,645), while g = 6 chosen on test labels
  flags 104. The gap is all in precision: recall is 0.997 against 0.994.
- **The end-of-session target is needed.** Without it, even the label-tuned g reaches only 0.756 on the
  random split.
- **The top-g rule is very sensitive to g** with a small vocabulary (22 classes): F1 ranges from 0.19
  to 0.91 on the random split. A fixed g = 9 is far from the best, and the best g differs by split.
  This is one more reason to use a flag-rate threshold (spec Section 6.1).

Caveats for reporting:
- The benefit of a label-free threshold belongs to the protocol, not to DeepLog.
- Under drift (chrono), the label-free threshold loses to unseen-sequence (0.625 against 0.785), even
  though the label-tuned g reaches 0.883.
- Normal-only training (A2) uses labels once. "Unsupervised" holds for thresholding and inference
  only; the A2′ ablation measures the rest (spec Section 3.7).
- Part of 0.851 comes from the end token: the original DeepLog with the p99 threshold gives 0.744.
- One seed. Results with 3 seeds come in Stage 7.

## Notes on our split

- Each block has `start = min(timestamp)`. Blocks are sorted by `(start, group_id)` and cut. A train
  block that ends after the first val block starts is purged, and likewise between val and test
  ([splitting.py](../src/cascadelad/data/splitting.py)). The purge count is logged in the `[data]`
  section of every run and must be reported.
- Timestamps have one-second resolution, so many blocks share a `start`. `group_id` breaks the ties,
  which is stable but arbitrary; this is a limitation.
- Data scope: DeepLog trains on the first 100k lines and tests on the rest. Our
  `experiment=prepare_hdfs_dev` (`max_lines: 100000`) splits 70/10/20 inside those 100k lines. The
  default in [hdfs.yaml](../configs/dataset/hdfs.yaml) is `max_lines: null`, i.e. the full HDFS (D-346d).

## How to reproduce

Inputs:

| Run | Experiment | Code commit |
|---|---|---|
| `runs/2026-11-25_hdfs_deeplog_random_eos_seed0` | E-5bce | ace441a |
| `runs/2026-11-25_hdfs_deeplog_random_seed0` | E-99e4 | c8f887f (before the end token) |
| `runs/2026-11-25_hdfs_deeplog_chrono_eos_seed0` | E-d60e | b473ca1 |
| `runs/2026-11-25_hdfs_deeplog_chrono_seed0` | E-3f31 | 9d39d77 (before the end token) |

`src/` is unchanged from ace441a to the commit that adds this file. Save the script below outside the
repository and run it from the repository root, once per run (about 15–30 min each on CPU):

```
uv run python <path>/gsweep.py runs/2026-11-25_hdfs_deeplog_random_eos_seed0
```

It reads test labels to choose g. That is why it lives in this document and not in `src/` or `scripts/`.

```python
"""Diagnostic only (not a result): test F1 of the top-g rule for g = 2..10 from a run's best.pt.

Mirrors LogADEmpirical find_best_threshold, which picks g by test F1 (label oracle).
Sanity check: the g = top_g row must match n_outside_topg > 0 in the run's scores.parquet.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from cascadelad.data.prepare import load_split, prepare
from cascadelad.data.vocab import Vocab
from cascadelad.detectors.deeplog import UNK_ID, DeepLogDetector

G_RANGE = range(2, 11)

run_dir = Path(sys.argv[1])
cfg = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml"), resolve=True)
cfg["model"].setdefault("end_token", False)  # runs before ace441a had no end token
logger = logging.getLogger("gsweep")
out_dir = prepare(cfg, logger)
test = load_split(out_dir, "test")
vocab = Vocab.from_json(Path(out_dir) / "vocab.json")
det = DeepLogDetector(cfg["model"], vocab.size)
det.net.load_state_dict(torch.load(run_dir / "checkpoints" / "best.pt")["model"])
det.net.eval()

stream, positions, session = det._flatten(test)
max_rank = np.zeros(len(test), dtype=np.int64)  # worst rank of an actual next event, per window
big = 10**6  # rank given to <UNK> targets: never inside any top-g
step = cfg["model"]["training"]["eval_batch_size"]
with torch.no_grad():
    for start in range(0, len(positions), step):
        x, y = det._batch(stream, positions[start : start + step])
        logits = det.net(x)
        target = logits.gather(1, y[:, None])
        rank = (logits > target).sum(dim=1) + 1
        rank = torch.where(y == UNK_ID, torch.full_like(rank, big), rank)
        np.maximum.at(max_rank, session[start : start + step], rank.cpu().numpy())

y_true = test["label"].astype(bool).to_numpy()
rows = []
for g in G_RANGE:
    pred = max_rank > g
    tp = int((pred & y_true).sum())
    fp = int((pred & ~y_true).sum())
    fn = int((~pred & y_true).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    rows.append({"g": g, "P": p, "R": r, "F1": f1, "FP": fp, "FN": fn})
df = pd.DataFrame(rows)
print(run_dir.name, "classes", det.net.out.out_features, "top_g cfg", det.top_g)
print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
best = df.loc[df.F1.idxmax()]
print(f"oracle g = {int(best.g)}  F1 {best.F1:.4f}  P {best.P:.4f}  R {best.R:.4f}")

scores = pd.read_parquet(run_dir / "scores.parquet")
st = scores[scores.split == "test"]
assert (st.group_id.to_numpy() == test["group_id"].to_numpy()).all(), "row order differs"
same = ((st.n_outside_topg.to_numpy() > 0) == (max_rank > det.top_g)).mean()
print(f"sanity: agreement with parquet n_outside_topg>0 at g={det.top_g}: {same:.6f}")
```
