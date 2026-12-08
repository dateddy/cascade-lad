# Full BGL prepare: window counts (S7-2), time and memory

Source: `runs/2026-12-03_bgl_prepare_seed0/run.log` (E-f3e8, `experiment=prepare_bgl`, `max_lines: all`,
processed key `eb73af9a76754571`, commit c912036 with only notes and the run index uncommitted).
Config: fixed 100-line windows, chronological split 0.7 / 0.1 / 0.2, Drain `fit_on=stream` with
`drain_bgl.yaml` (hex + IP masks, D-e62a). Counts were read from `[data]`; no detector was trained.

## Counts

| Item | Value |
|------|------:|
| Log lines read | 4,747,963 (= spec 5.2, = `expected.log_lines`) |
| Decode errors / dropped lines (no group id) | 0 / 0 |
| Full windows | 47,479 (train 29,866, val 4,119, test 9,497) |
| Tail lines dropped | 63 |
| Purged (train / val) | 0 / 0 (fixed windows are never purged) |
| Anomalous windows dropped | train 3,369, val 628 |
| Vocab size (train only) | 243 |

## S7-2: test split vs reference

| | Ours | Reference | ±2% range | In range |
|---|---:|---:|---:|:--:|
| Test windows | 9,497 | ≈ 9,427 | 9,238 – 9,616 | yes |
| Test anomalous windows | 805 (8.48%) | ≈ 817 | 801 – 833 | yes |

Our window count is above the 47,135 total of Guan et al. because 4,747,963 / 100 = 47,479 full windows.
The loader's stable sort changed nothing here: the full file has 0 lines earlier than the line before it
(both `<Timestamp>` and `<Time>`), so file order and time order give the same windows.

## Time

| Phase | Time |
|-------|-----:|
| Load (4,747,963 lines, incl. start-up) | 23 s |
| Drain parse, `fit_on=stream` (cache miss) | 1 min 34 s |
| Prepare total (setup to `[outputs]`) | 2 min 3 s |

## Peak memory

**2.09 GB** (2,092,720,128 bytes): peak working set of the Python processes running `prepare_data.py`,
sampled every 2 s by a PowerShell poller (`PeakWorkingSet64`). Cache miss, so this includes the parse.

## Test `<UNK>` rate (not a defect of the loader, to review before Stage 7 evaluation)

`test unk rate: 0.4657`: 46.6% of test events use a template id that train never saw. On the 100k-line
smoke slice it was 0.0022. BGL changes over time, so the chronological test tail uses many templates absent
from the first 70% of the log. This is the effect RQ4 studies, and a detector that treats `<UNK>` as
anomalous will flag many windows. Nothing was changed to reduce it (invariant 2: vocab on train only).
Checked in `docs/bgl_unk_investigation.md` (run E-7c6c, no labels): at least 98.5% of the `<UNK>` events are new
message types, Drain splitting explains at most 1.3%; 51.6% of test windows contain an `<UNK>`. Kept as log drift
(D-6cb8); `drain_bgl.yaml` and processed key `eb73af9a76754571` are unchanged.

## Setup line

`run.log` `[setup]` prints `config: configs/experiment/prepare_hdfs.yaml` for this BGL run. The data section
shows the right dataset (`raw_dir: data/raw/bgl`); the setup line comes from `scripts/prepare_data.py` and is
a labeling problem in that script, outside this task's scope.

Fixed in commit fe4dc96 (`experiment_config_path()` in `utils/run.py`, used by all five scripts; `[setup]` also logs
`overrides`). The `run.log` of E-f3e8 is not edited and keeps the wrong line.
