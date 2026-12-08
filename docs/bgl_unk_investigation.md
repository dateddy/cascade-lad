# BGL test `<UNK>` investigation (46.6% of test events)

Question: of the 46.6% `<UNK>` events in the BGL test split, how much is Drain splitting one message type
into near-duplicate template ids (a parser problem, fixable in config) and how much is a genuinely new message
type (log drift, evidence for RQ4)?

Data: processed `eb73af9a76754571` (vocab 243: 241 train ids + `<PAD>`, `<UNK>`), parsed
`data/parsed/69f0521002016654` (Drain `fit_on=stream`, `drain_bgl.yaml`, 1529 templates, 4,747,963 lines).
Reproduce: `ex run --name bgl-unk-report --config configs/experiment/unk_report_bgl.yaml ... -- uv run python
scripts/unk_report.py experiment=unk_report_bgl run_name=<run_name>` (run `2026-12-03_bgl_unk_report_seed0`,
E-7c6c, code `src/cascadelad/analysis/unk_report.py`).

**No label was read.** The report reads only `event_ids`, `line_pos`, `timestamp` of the window files plus the
parsed templates; a test (`test_unk_report_reads_no_label_columns`) fails if `label` or `line_labels` is ever
requested. No detector was trained. Invariant 2 is untouched: nothing from val or test enters the vocab.

## Answer

**About 98.5% or more of the `<UNK>` events are new message types; Drain splitting explains at most 1.3%.**
Even if every split candidate were merged perfectly, test `<UNK>` would go from 46.6% to 45.9% of events and
from 51.6% to 51.4% of windows. A parser change cannot fix this; it is log drift.

## 1. Scale

| split | windows | events | `<UNK>` events | `<UNK>` share of events | windows with ≥ 1 `<UNK>` |
|---|---|---|---|---|---|
| val | 4,119 | 411,900 | 14,349 | 3.48% | 5.27% |
| test | 9,497 | 949,700 | 442,260 | **46.57%** | **51.56%** |

100k-line smoke slice: 0.0022 of events (E-fe32). Test has 767 distinct template ids, 647 of them `<UNK>`.
The decisive number for a detector that treats `<UNK>` as anomalous is the window share: 51.6% of test windows
contain at least one `<UNK>` event.

## 2. Concentration

Top 10 `<UNK>` ids hold 91.8% of `<UNK>` events, top 50 hold 98.8%. Top 20 (events in test):

| id | events | share | template |
|---|---|---|---|
| E1315 | 135,092 | 30.55% | `<*> microseconds spent in the rbs signal handler during <*> calls. <*> microseconds was the maximum time …` |
| E1316 | 135,092 | 30.55% | `<*> total interrupts. <*> critical input interrupts. <*> microseconds total spent on critical input interrupts …` |
| E1087 | 39,457 | 8.92% | `ciod: Received signal <*> <*> errno=0, address=<HEX>` |
| E1091 | 28,802 | 6.51% | `ciod: Error reading message prefix on CioStream socket to <IP>, <*> <*> <*> <*>` |
| E1328 | 22,175 | 5.01% | `Kernel detected <*> integer alignment exceptions <*> iar <HEX>, dear <HEX> …` |
| E1148 | 14,482 | 3.27% | `MACHINE CHECK <*> <*> <*> <*> iar <HEX> lr <HEX>)` |
| E1031 | 10,431 | 2.36% | `<*> ddr error(s) detected and corrected on rank 0, symbol <*> over <*> seconds` |
| E1032 | 10,409 | 2.35% | `total of <*> ddr error(s) detected and corrected over <*> seconds` |
| E560 | 5,120 | 1.16% | `rts: kernel terminated for reason <*>` |
| E896 | 5,120 | 1.16% | `Error receiving packet on tree network, expecting type 57 instead of type 3 …` |
| E1028 | 3,546 | 0.80% | `critical input interrupt (unit=<HEX> bit=<HEX>): warning for <*> <*> wire, suppressing …` |
| E1030 | 3,502 | 0.79% | `<*> torus receiver <*> input pipe error(s) (dcr <HEX>) detected and corrected over <*> seconds` |
| E972 | 3,149 | 0.71% | `L1 DCACHE summary averages: #ofDirtyLines: <*> out of 1024 #ofDirtyDblWord: <*> out of 4096` |
| E1029 | 3,131 | 0.71% | `<*> tree receiver <*> in re-synch state event(s) (dcr <HEX>) detected over <*> seconds` |
| E520 | 2,440 | 0.55% | `Lustre mount FAILED : <*> : block_id : location` |
| E1149 | 1,991 | 0.45% | `ciod: Error reading message prefix on CioStream socket to <IP>, Connection timed out` |
| E442 | 1,532 | 0.35% | `ciod: Error reading message prefix after <*> on CioStream socket to <IP>: <*> <*> <*> <*>` |
| E1033 | 1,501 | 0.34% | `<*> <*> <*> error(s) (dcr <HEX>) detected and corrected over <*> seconds` |
| E1090 | 1,048 | 0.24% | `<*> torus <*> <*> <*> error(s) (dcr <HEX>) detected and corrected over <*> seconds` |
| E1122 | 1,024 | 0.23% | `ciod: Error loading -mode VN: invalid or missing program image, No such file or directory` |

These are readable, distinct message types, not parameter variants of one another. E1315 and E1316 (61% of all
`<UNK>` events together) are two lines of one kernel counter summary.

## 3. Near-duplicates of train templates

Three measures, from loosest to strictest, of how close each `<UNK>` template is to its nearest same-length
train template (template text as train last saw it). Drain never merges across lengths.

| measure | ids | share of `<UNK>` events |
|---|---|---|
| Drain similarity ≥ 0.5 (= `sim_th`; a wildcard on the train side matches, one on the unk side does not) | 530 of 647 | **1.34%** |
| Drain similarity ≥ 0.7 | 39 | 0.16% |
| Drain similarity ≥ 0.9 | 1 | 0.14% |
| strict literal similarity ≥ 0.5 (both tokens equal and not wildcard) | 0 | 0.00% |
| skeleton (digit-bearing and wildcard tokens → `<*>`, runs collapsed) already in train | 478 | 0.55% |
| skeleton new to train | 169 ids, 148 distinct skeletons | 99.45% |

Reading it: the 530 ids with similarity ≥ 0.5 are 82% of the `<UNK>` ids but only 1.3% of events. Almost all
are tiny clusters of hex register-dump lines (`0:0016af30 1:0feea5e0 …`, `r00=<HEX> …`) whose first tokens carry
digits and are not masked, so Drain opens a new cluster per dump. 476 of the 478 skeleton matches are the
degenerate all-wildcard skeleton (1,709 events, from the exploration script, not part of the report). That is
a real missing-mask effect, but worth ≤ 0.7 percentage points of `<UNK>` events.

A first version of the measure let a wildcard on either side match and reported 26.4% of events at ≥ 0.5; that
was an artefact (e.g. `ciod: Received signal …` "matching" `EndServiceAction …` through wildcards only) and is
not used. Nothing in the test `<UNK>` set has 50% of its literals in common with a same-length train template.

Merged-candidate bound (ids with Drain similarity ≥ 0.5 or a known skeleton treated as known): test `<UNK>`
46.57% → 45.86% of events, windows with ≥ 1 `<UNK>` 51.56% → 51.36%.

Informational (exploration script, window membership only, not used for any choice): 57 `<UNK>` ids (2.5% of
`<UNK>` events) also occur in train lines that sit in windows dropped from train by `drop_train_anomalies`. They
are `<UNK>` by invariant 3, not by parsing.

## 4. Time

New template ids by region of first appearance (whole log): train period 588, val 369, test 572. All 572
templates first seen in test are `<UNK>`, by construction; 18 more `<UNK>` ids first appear in val and 57 in
train lines outside the kept windows.

| period | weeks | new ids | per week |
|---|---|---|---|
| train (to 2005-09-02) | 14 | 599 | 43 |
| test (from 2005-11-07) | 9 | 558 | 62 |

New ids per week in test: 54, 122, 104, 77, 99, 16, 59, 23, 4 (2005-11-07 … 2006-01-02). Train weeks vary from 2
to 119. So new message types keep arriving at a rate comparable to train (not a one-off upgrade), with two
patterns:

- **Bursts.** E1315 and E1316 (61% of `<UNK>` events) first appear 2005-12-01 06:05 and are active on 3 days with
  98.9% on one day. E1328 (5%) is active 2 days, E1148 (3.3%) on a single day (2005-11-21). The headline rate is
  dominated by a few incident-like episodes.
- **Persistent new types.** E1087 and E1091 (`ciod:` messages, 15% together) appear on 2005-11-17 and stay
  active on 14 and 35 days until the end of the log.

## 5. Drain stream effect

941 clusters were created after the train period. None has 50% literal similarity to a same-length train
template (0 at 0.5, 0.7 and 0.9), so Drain did not open a new cluster where an old one with similar literals
existed at the same length. The branch effect (first token differs, so the tree walk ends elsewhere) is
therefore not visible for literal-similar templates. The one pattern found is the unmasked hex-dump tokens in
section 3. 804 of the 941 have a skeleton already present in train; 476 of those are again the all-wildcard
skeleton.

## Options

| | change | expected test `<UNK>` | risk | `nt decide` |
|---|---|---|---|---|
| (i) accept as log drift | none | 46.6% events, 51.6% windows (unchanged) | none for data; detectors face a train/test shift (below) | yes: no parser change, RQ4 phenomenon |
| (ii) more masks in `drain_bgl.yaml` (e.g. `\d+:[0-9a-f]{8}` dump words, `r\d\d=`) | config only | ≥ 45.9% events, ≥ 51.4% windows (upper bound of merged candidates) | masks that are too broad merge different register/line shapes; BGL_2k grouping accuracy must stay ≥ 0.9695 | yes if applied |
| (iii) lower `sim_th` or change `depth` | config only | merging the 30.5% of events at similarity 0.3–0.5 needs `sim_th` ≈ 0.3; 35.6% of events have no same-length template at all and no `sim_th` merges them | merges different messages (`ciod: …` into `PrepareForService …`) and removes the anomaly signal; BGL_2k accuracy likely drops | yes if applied |

Effect on detectors under (i): DeepLog gives a window with an `<UNK>` target the score 1.0 (D-0b2f), so about
51.6% of test windows get the maximum score; the top-g and threshold policies will see a score plateau at the
top. The `unseen_sequence` baseline flags a window whose exact event sequence was not seen in train; with `<UNK>` in
51.6% of test windows, every one of them is flagged, and with 100-event BGL windows most others will be too (its
flag rate on BGL is not measured here). This is the point of RQ4 and should be reported as such, with the burst structure of section 4.

## Recommendation

(i). The measured ceiling of any parser change is 0.7 pp of events and 0.2 pp of windows; (iii) would trade
anomaly signal for nothing. Keep `drain_bgl.yaml` (D-e62a), record the decision, and report the 51.6% window
share and the burst structure in the thesis. Option (ii) is an optional cleanup of the hex-dump clusters; do it
only if the 1,709 events matter for another reason, and then through `ex` with the BGL_2k accuracy check.
