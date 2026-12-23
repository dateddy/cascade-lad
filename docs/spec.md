# Research Spec v0.3.4: Unsupervised Anomaly Detection in Large-Scale System Event Sequences

*Last updated: 2026-12-23. Sections 1–12 written; section 0 to be written last.*

*v0.3.4 (2026-12-23, before the pilot): sample and R7 limit of the contamination check, set before its first call (D-06dd, D-8b3f), and its result (D-1054). Changed sections: 4.4, 9.1, 9.3.*

*v0.3.3 (2026-12-23, before any LLM verdict): the verifier is called through OpenRouter, pinned to DeepInfra (D-b744); an answer without content is a format error (D-afe2). Changed section: 6.3.*

*v0.3.2 (2026-12-23, before any LLM verdict): how the K3 interval is computed and when the pilot is unclear (D-1aa8), how thinking is turned off (D-c479), Q2 dropped (D-1de1), definition of a real problem in the prompt (D-9f93). Changed sections: 4.4, 6.3, 10.2, 12.*

*v0.3.1 (2026-12-22, before any LLM verdict): provider and fallback provider (D-1e64), three kinds of LLM failure (D-f18d), cache contents (D-21ca), one neutral prompt (D-280c), smoke test on 150 windows (D-5c2b), pilot on 300 windows (D-77c2), new K3 rule (D-5d8a). Changed sections: 3.5, 4.4, 4.6, 6.3, 9.1, 9.3, 10.1, 10.2, 12.*

*v0.3 (2026-12-22): two-gate cascade with a template registry (D-e443, D-f17c, D-8083), "uncertain" verdict (D-6591), hosted open-weight LLM (D-0d09), scope and schedule cut to the end of January 2027 (D-086d, D-6367). Changed sections: 1.4, 2, 3, 4, 6, 8, 9, 10, 11, 12. v0.2: 2026-11-10.*

## 0. Summary

*(Write last: problem, gap, method, evaluation, expected result, in 5 sentences.)*

## 1. Problem and motivation

Automated log anomaly detection faces a trade-off: lightweight models are fast but semantically blind, while LLMs read log semantics but are too expensive to process the full log stream and, used alone, raise too many false alarms. This work exploits the complementarity between the two.

### 1.1 Context

Large-scale software systems (cloud platforms, distributed systems, microservices) produce millions to billions of log lines per day. Logs are the main record of how a system actually behaves at runtime. Detecting anomalies in logs early shortens the time to detect and recover from incidents (MTTD, MTTR) and reduces the cost of service disruptions [to cite: He et al., 2021].

### 1.2 Current practice and why it falls short

In practice, log monitoring relies on rules, keywords and alert thresholds, deployed through tools such as the ELK Stack or Splunk. This is insufficient for four reasons:

1. **Volume:** log volume far exceeds what operators can inspect manually.
2. **Anomalies without error keywords:** many incidents show up only as an abnormal order or count of events, while each individual log line looks normal [Xu et al., 2009]. Conversely, words such as "error" or "exception" also appear in normal logs, so keyword rules raise false alarms.
3. **New failures:** rules only catch failure types that are already known.
4. **No labels:** incidents are rare, labeling logs requires experts, and new failure types have no labels. Supervised methods are therefore hard to apply in practice, which motivates methods that do not need anomaly labels.

### 1.3 Existing automated approaches and their tension

**Lightweight models (statistical and deep learning)** such as PCA [Xu et al., 2009], DeepLog [Du et al., 2017] and LogBERT [Guo et al., 2021] handle large volumes at low cost. They have three limitations:

- Logs are represented as template IDs or template counts, so the semantics of the log content, including parameter values, are lost.
- They are sensitive to **log evolution**: when code updates introduce new templates, performance degrades [Zhang et al., 2019].
- They produce many false positives, causing alert fatigue for operators. DeepLog itself, on BGL without online updates and with 1% of the log used for training, reaches a precision of only 0.16; its false positive rate falls from 40.1% to 1.7% only when a human labels false positives at runtime [Du et al., 2017, Fig. 10]. Under a chronological split with 100-line windows, a later re-evaluation finds the same precision, 0.166 at a recall of 0.988 [Guan et al., 2025; see also Le & Zhang, 2022].

**LLMs** read log semantics, can handle unseen templates and can explain alerts in natural language. They have three limitations:

- **Cost and latency** make them unsuitable for processing the full log stream; a recent review notes that no LLM approach yet handles logs in real time [De la Cruz Cabello et al., 2025].
- **Used alone, they over-flag.** Zero-shot LogPrompt reaches a precision of 0.249 on BGL [Liu et al., 2023], and zero-shot ChatGPT labels nearly every window as anomalous on Spirit [Qi et al., 2023].
- **They can assign wrong labels with confidence.** In this work, "hallucination" means an incorrect label decision by the LLM.

Approaches that reach high accuracy with LLMs do so by fine-tuning on labeled anomalies, which brings back the labeling cost and long training times [Guan et al., 2025].

### 1.4 Motivation and gap

The two families fail in complementary ways. Lightweight detectors have high recall but low precision; LLMs read meaning but are costly and, without context, biased toward "anomalous". This suggests a division of labor: a lightweight detector screens the full log stream, and an LLM verifies only the small fraction of windows the detector flags (v0.2 also gave it similar normal windows as context; v0.3 runs zero-shot). The LLM then takes the role the human reviewer plays in DeepLog's online update, without anomaly labels. The detector itself follows the standard assumption of normal-only training data; Section 3 states this assumption and an ablation without it.

Existing LLM approaches either prompt an LLM on every log (LogPrompt, LogGPT), fine-tune it with labels (LogLLM), or replace generation with retrieval of similar normal logs (RAPID) [Liu et al., 2023; Qi et al., 2023; Guan et al., 2025; No et al., 2023]. Among the works reviewed, none lets a lightweight detector decide which windows reach the LLM. The open question is therefore how much this cascade improves on either component alone, at what cost, and whether it is robust to log evolution.

The Stage 7 baselines sharpen the gap (`docs/stage7_baselines.md`). On BGL under the chronological split, 51.6% of test windows contain a template never seen in training, and about 99% of the test anomalies fall in those windows. A detector that reads template ids gives all of them the same top score, so it cannot rank them (DeepLog's recall at a 10% flag rate is 0.192, the value of a random pick among those tied windows; a random pick over the whole test split would give 0.10), and the unseen-sequence rule beats it. The detector catches novelty but cannot tell a new benign message from a new failure; that judgement needs the meaning of the message. Version 0.3 therefore routes windows with new templates straight to the LLM and keeps the detector for sequence anomalies over known templates (Section 3.5).

## 2. Research questions and hypotheses

The work answers three questions: RQ1, RQ2 and RQ4. RQ3 is dropped in v0.3 (D-086d) and kept below for reference only. The thresholds Δp, Δr, ρ\*, k and Δ₄ in the hypotheses are fixed after LLM-only and detector-only results exist on BGL, before the first cascade run, and recorded in the decision log (D-3500).

Notation: ρ is the target flag rate of gate 1, the lightweight detector, which selects the top-ρ% of known-template windows by anomaly score (Section 3.5). Windows routed to gate 2 because they contain an unsettled new template always reach the LLM, so the share of windows sent to the LLM is the gate-1 share plus the gate-2 share; both are reported. At the same ρ, detector-only labels every flagged window anomalous; LLM-only sends every window to the LLM, equivalent to ρ = 100%.

Datasets: HDFS and BGL. Thunderbird is dropped in v0.3 (D-086d).

### RQ1: Effectiveness of LLM verification

Compared with the lightweight model alone and the LLM alone, how does the cascade pipeline change precision, recall and F1?

- **H1:** Compared with the lightweight model, the cascade increases precision by at least Δp points while recall drops by no more than Δr points, resulting in a higher F1.
- **Answered by:** a table of precision, recall, F1, specificity and MCC for the trivial baselines, the lightweight model, LLM-only and the cascade, plus two counts for the LLM: stage-1 false positives correctly removed and true anomalies wrongly removed.
- **Cost note:** LLM-only runs on the full BGL test set (9,497 windows in our split). On HDFS, LLM-only is dropped in v0.3; the cascade's LLM verifies a sample of gate-1 flagged sessions (D-086d).

### RQ2: Accuracy–cost trade-off

As ρ varies, how do F1 and cost (LLM calls, tokens and latency per 1,000 windows) change?

- **H2:** There exists ρ ≤ ρ\* at which the cascade's F1 is at least that of both detector-only and LLM-only, at a cost at least k times lower than LLM-only.
- **Cost (D-3500):** the number of LLM calls and input/output tokens after the template registry and the cache, against LLM-only with one call per window. On BGL most of the saving is expected from the registry, which verifies each new template a bounded number of times instead of every window that holds it.
- **Answered by:** F1-versus-cost curves as ρ varies, on each dataset, with the detector-only curve over the same ρ values and LLM-only as the ρ = 100% endpoint. Cost is reported with and without the registry and cache.

### RQ3: Role of retrieved context (dropped in v0.3)

*Dropped for the January 2027 deadline (D-086d): the verifier runs zero-shot (k = 0). The text below is kept for reference and for future work; it is not part of the v0.3 evaluation.*

Does giving the LLM similar historical normal windows, retrieved from the training slice, make verification more accurate?

- **H3:** At the same ρ, adding retrieved context increases the cascade's F1 by at least Δ₃ points over zero-shot LLM verification.
- **Constraint:** retrieval draws only from the training slice, which is filtered exactly as the detector's training data; it never uses labels of retrieved windows. Retrieved examples are normal windows only, following evidence that normal examples help and anomalous ones hurt [Qi et al., 2023; No et al., 2023].
- **Answered by:** an ablation table of zero-shot versus retrieval-augmented verification, for 1, 3 and 5 retrieved windows.

### RQ4: Robustness to log evolution (central question in v0.3)

When the test set contains templates absent from the training set, how much does the F1 of the lightweight model and of the cascade degrade?

- **H4:** The cascade's F1 degradation is at least Δ₄ points smaller than the lightweight model's.
- **Definition:** a window is "new-template" if it contains a template id absent from the training vocabulary (Drain `fit_on=stream`).
- **Setup:** chronological split on BGL, whose logs change naturally over time (51.6% of test windows are new-template). Results are reported separately for windows with only known templates and windows with new templates. The injection complement of v0.2 (LogRobust-style perturbations) is dropped in v0.3 (D-086d).
- **Mechanism tested:** a template-id detector can only flag novelty; the cascade's LLM decides whether each new template is benign or a failure, and the template registry turns those decisions into an allowlist that adapts to the drift (Section 3.5).
- **Answered by:** an F1 table on known-template versus new-template windows, plus registry statistics: templates per final state, templates wrongly allowed (their windows hold anomalies; evaluation only), and the uncertain rate.

### Scope notes

- Hallucination, in the sense of wrong label decisions, is measured in RQ1 (false positives and false negatives introduced by the LLM).
- Explanation quality is measured quantitatively as a secondary metric: on BGL, which has per-line labels, HitRate@k checks whether the lines the LLM cites as evidence are truly anomalous. It is also shown qualitatively in the demo.
- RQ4 is the central question on BGL in v0.3: the Stage 7 baselines show that new templates, not sequence order, decide most of BGL (risk R6).

## 3. Problem definition

Given a time-ordered log stream, the task is to label each sequence of log lines as normal or anomalous, and to justify each anomalous label with evidence lines, without using anomaly labels anywhere in the method.

### 3.1 Input

- A log stream L = (l₁, …, lₙ), ordered by time. Each line lᵢ = (tᵢ, cᵢ) has a timestamp tᵢ and a content string cᵢ: the message without timestamp and header fields, with parameter values kept.
- A log parser (Drain) maps each content string to a template id eᵢ ∈ E ∪ {UNK}, where E is the set of templates seen in training and UNK marks a template absent from it. Under `fit_on=stream` Drain still gives every new template its own id (`E<n>`), fixed when first seen (D-2982); the detector's vocabulary maps all of them to the single token `<UNK>`, while the template registry (Section 3.5) keys on the Drain id.
- Ground truth, used for evaluation only: a per-line label yᵢ ∈ {0, 1} where the dataset provides one (BGL, Thunderbird), or a per-session label otherwise (HDFS).

### 3.2 Sequences

Lines are grouped into sequences S, the unit that receives a label.

| Grouping | Datasets | Definition |
|---|---|---|
| Session | HDFS | All lines sharing a `block_id`, in time order |
| Fixed window | BGL, Thunderbird | 100 consecutive lines, non-overlapping (step 100); an incomplete last window is dropped |

A sequence is anomalous if it contains at least one anomalous line: y(S) = maxᵢ∈S yᵢ. For HDFS, y(S) is the session label. The 100-line window matches the setting of Le & Zhang (2022) and Guan et al. (2025), so results can be placed next to their published tables.

### 3.3 Splits

Sequences are ordered by their start time (first line for windows, first line of the session for HDFS) and split chronologically into train D_tr, validation D_val and test D_te, with D_te the last 20%. No sequence crosses a split boundary. HDFS is additionally run with a random split, only to compare against published numbers.

### 3.4 Output

For every test sequence S:

- a label ŷ(S) ∈ {0, 1};
- for every sequence the LLM labels anomalous, a short reason r(S) and a set of evidence lines Ev(S) ⊆ S;
- for every sequence the LLM saw, its verdict (normal, anomalous or uncertain) and the route that led it there (Section 3.5).

### 3.5 The cascade, formally

Version 0.3 uses two gates (D-e443). Let V be the set of templates in the training vocabulary, and N(S) the Drain template ids in S that are not in V.

1. **Template registry.** Every template e ∉ V has a state R(e) ∈ {NEW, PENDING, ALLOWED, FLAGGED, ESCALATED} and three counters: normal, anomalous and uncertain verdicts. The registry starts empty at the start of the test split; a template enters as NEW at its first occurrence. It is keyed by the Drain id, never by the vocabulary id.
2. **Routing (D-8083).** Test windows are processed in start-time order.
   - If any e ∈ N(S) is FLAGGED or ESCALATED, S is flagged: ŷ(S) = 1, with no LLM call.
   - Otherwise, if any e ∈ N(S) is NEW or PENDING, S goes to **gate 2**: the verifier decides the whole window.
   - Otherwise (every template is in V or ALLOWED), S goes to **gate 1**.
3. **Gate 1: detector.** A lightweight model f, trained on D_tr, scores the event sequence of S with every ALLOWED event deleted: s(S) = f(S without ALLOWED events) (D-c442). A window left empty gets s(S) = 0 and is not flagged.
4. **Gate-1 flagging (D-700e).** For a target flag rate ρ, the threshold τ_ρ is the (1 − ρ) quantile of s over the D_val windows that contain no `<UNK>`, so val is routed the same way as test. A sequence is flagged if s(S) > τ_ρ, or s(S) ≥ τ_ρ when that comparison gives the D_val flag rate nearer ρ (an equal distance keeps the strict one); this tie rule is the same for every method and threshold policy (D-f7a6). POT is used only when its fit is valid (at least `min_excesses` excesses and non-zero variance); otherwise the run falls back to `val_percentile` and records that. The threshold and the comparison use scores only, never labels; the flag rate actually reached on D_val and on D_te, and the share of test windows routed to gate 2, are reported.
5. **Filter and cache.** Let n(S) be S with parameter values replaced by type tokens. A gate-1 flagged sequence whose n(S) equals a normalized training sequence is labeled normal without calling the LLM. Verdicts are cached: for gate 1 under the key n(S); for gate 2 under (e, n(S)) while e is NEW or PENDING (D-f17c).
6. **Verifier.** A frozen LLM g reads the content of S, zero-shot (retrieval is dropped in v0.3), and returns (v, r, Ev) with verdict v ∈ {normal, anomalous, uncertain} (D-6591). A network or HTTP error is retried and is not a verdict. An output that still has the wrong format after one reminder gives no verdict: S is flagged with `format_error = true` (D-f18d).
7. **Registry update (gate 2 only, D-f17c).** After a verdict on S, for each e ∈ N(S) that is NEW or PENDING:
   - normal: the normal counter of e rises by one, unless this n(S) was already counted for e; e becomes PENDING, and ALLOWED once the counter reaches K;
   - anomalous: e becomes FLAGGED;
   - uncertain: the uncertain counter rises by one; e becomes ESCALATED once it reaches U.

   - format error: no counter of e changes and its state stays as it was (D-f18d).

   K = 3 and U = 3. An uncertain verdict counts toward neither K nor FLAGGED. A verdict changes the routing of later windows only (D-12a4). When an anomalous verdict covers several NEW or PENDING templates, only those with a line in Ev(S) become FLAGGED, and the others are not updated; this attribution rule is a proposed default, still open (Q15).
8. **Decision.**
   - Routed flagged (step 2): ŷ(S) = 1.
   - Gate 1, not flagged: ŷ(S) = 0.
   - Gate 1 flagged, or gate 2: ŷ(S) = 0 if v = normal, otherwise ŷ(S) = 1. An uncertain window, and one with a format error, is therefore flagged.

**Causality (D-12a4).** The registry is replayed over the test stream in time order: no verdict is used for a window that starts before the verdict's window. LLM calls may run in parallel across templates, as long as each template's windows are verified in time order. ALLOWED templates are not re-checked.

Reference systems at the same ρ:

- **Detector-only** labels every flagged sequence anomalous: ŷ(S) = 1 if s(S) > τ_ρ, with no routing (the Stage 7 rows, kept unchanged, D-3500).
- **Routing-only** applies steps 2–4 with no LLM: every gate-2 window is flagged. It separates what the LLM adds from the routing itself.
- **LLM-only** sends every sequence to the verifier, equivalent to ρ = 100%.

### 3.6 Assumptions

- **A1 (time order):** training data precede validation data, which precede test data.
- **A2 (normal-only training, main setting):** anomalous sequences are removed from D_tr and D_val. This is the standard assumption of DeepLog, LogBERT and RAPID, often called semi-supervised: removing them uses labels once, before training, as an operator would by curating a clean period of logs.
- **A2′ (unfiltered training, ablation):** D_tr and D_val keep their anomalous sequences. Results under A2′ test whether the method still works when no labels are used at all.
- **A3 (label use):** apart from the filtering in A2, labels are used only for evaluation. They are never used to set thresholds, build prompts, choose retrieved examples or tune the verifier.
- **A4 (LLM):** the LLM is open-weight, frozen (no fine-tuning) and queried at temperature 0. In v0.3 it runs on a hosted inference provider; the weights are public and pinned, so the runs can be repeated, and a deployment can serve the same weights locally (D-0d09). It sees only sequence content.
- **A5 (parser):** Drain runs online over the stream in time order (`fit_on=stream`); each line's template id is fixed when the line is processed, so later lines cannot change earlier ids.

### 3.7 Terminology

In the title, "unsupervised" means that the method uses no anomaly labels. Under A2 the literature usually calls the setting semi-supervised; this work reports results under both A2 and A2′ and uses that distinction explicitly when comparing with other methods.

## 4. Evaluation

Every system is evaluated on the same chronological test split (Section 3.3), with label-free thresholds (Section 3.5), and judged against a minimum bar fixed now and hypothesis thresholds fixed after the baselines.

### 4.1 Datasets and splits

| Dataset | Grouping | Split | Role |
|---|---|---|---|
| BGL | 100-line windows | Chronological, test = last 20% (≈ 9,427 windows, ≈ 817 anomalous) | Main benchmark; per-line labels for HitRate |
| HDFS | Session (`block_id`) | Chronological by session start; random split as a second run | Comparison with the literature; known to be near saturation |
| ~~Thunderbird~~ | – | – | Dropped in v0.3 (D-086d) |

Dataset statistics and known issues are in Section 5.

### 4.2 Metrics

**Detection (every system).**
- Counts TP, FP, FN, TN, always reported next to percentages.
- Precision, recall, F1, specificity (TN / (TN + FP)) and MCC.
- AU-PR for systems that output a continuous score (detectors).
- Bootstrap 95% confidence intervals for F1 and recall (1,000 resamples of test sequences, fixed seed). Adjacent test sequences are correlated (anomalies come in bursts), so resampling is a circular block bootstrap over the chronological test order [Politis & Romano, 1992], a variant of the moving block bootstrap [Künsch, 1989; Liu & Singh, 1992]; an iid bootstrap [Efron, 1979] would give intervals that are too narrow. The interval is the percentile interval [Efron & Tibshirani, 1993]. Block length is L = ⌈n^(1/3)⌉: the n^(1/3) rate is the optimal order for variance estimation [Hall, Horowitz & Jing, 1995], but the constant 1 is our convention, not taken from the literature; data-driven selection [Politis & White, 2004; Patton, Politis & White, 2009] is the alternative if L is questioned. L is reported with every interval (decision D-b6c5).

**Stage 1 (gate 1 and routing).**
- Realized gate-1 flag rate on the test set, and the share of test windows routed to gate 2 or flagged by the registry.
- Recall at flag rate 10% and 20%: the share of anomalous sequences the detector would send to the LLM.
- Number of windows that deleting ALLOWED events left empty or shorter (D-c442).

**Stage 2 (verifier), computed on the sequences the LLM sees.**
- False positives removed: count and share of stage-1 false positives that the LLM labels normal. For gate-2 windows, "stage-1 false positive" means a normal window that routing-only would flag.
- True positives lost: count and share of stage-1 true positives that the LLM labels normal.
- Verdict shares: normal, anomalous and uncertain; and, at evaluation only, the anomaly rate inside each verdict group (D-6591).
- Format-error rate: share of LLM outputs that cannot be parsed into the required JSON after one retry.

**Template registry (BGL).**
- Templates per final state (ALLOWED, FLAGGED, ESCALATED, still NEW or PENDING).
- Templates wrongly allowed: ALLOWED templates whose windows contain at least one anomalous line; computed at evaluation only (D-12a4).
- LLM calls spent per template.

**Explanation (BGL, which has per-line labels).**
- Evidence precision: the share of cited evidence lines that are truly anomalous, averaged over sequences the LLM labels anomalous.
- Hit@k: the share of true-positive sequences in which at least one of the first k cited lines is anomalous (k = 1, 3).

**Cost (D-3500).**
- LLM calls per 1,000 test sequences, with and without the registry and cache, against LLM-only (one call per window).
- Input and output tokens per 1,000 test sequences.
- Latency per verified sequence (median and 95th percentile) and end-to-end wall-clock time per 1,000 sequences, with the inference provider, model precision and date stated (D-0d09).
- Detector training time.

**Robustness (RQ4).**
- F1 on known-template versus new-template sequences.
- The registry metrics above. Injection rates are dropped in v0.3.

Point-adjusted F1 is not used: it lets random scores outperform real detectors [Zamanzadeh Darban et al., 2024].

### 4.3 Baselines

| Group | Method | Source | Purpose |
|---|---|---|---|
| Trivial | Always-anomaly | Run | Shows what "flag everything" scores |
| Trivial | Unseen-sequence (anomalous if the template sequence never occurs in training) | Run | Shows how much of a benchmark is solved by novelty alone |
| Normal-only detectors | PCA [Xu et al., 2009] | Run | Classical baseline |
| Normal-only detectors | DeepLog [Du et al., 2017] | Run | Stage-1 detector on its own (detector-only): the same model, score and threshold as stage 1 of the cascade |
| LLM-only | Our verifier at ρ = 100% | Run | Upper end of the cost curve |
| LLM-only | LogPrompt [Liu et al., 2023] | Run under our protocol, if time allows | Published zero-shot LLM method |
| Training-free retrieval | RAPID [No et al., 2023] | Reported (BGL F1 0.548 [Guan et al., 2025]), or run with a label-free threshold | Strongest method without anomaly labels |
| Supervised (reference) | LogRobust, NeuralLog, LogLLM | Reported [Guan et al., 2025] | Upper bound when labels are available |
| Stage-2 control | Routing-only: the two-gate routing with every gate-2 window flagged and no LLM (Section 3.5) | Run | Separates what the LLM adds from the routing itself |
| Stage-2 control | ~~Retrieval-only verifier~~ | Dropped with RQ3 (D-086d) | – |
| Stage-2 control | Random flagging: the LLM verifies a random ρ% of gate-1 windows instead of the top-ρ% by score | Run, at ρ = 10% and 20% | Shows whether the detector's ranking matters |
| Stage-1 control | Cascade with PCA as stage 1 | Run if time allows | Shows the cascade is not tied to DeepLog |

Rules for reported numbers:
- They are used only where the protocol matches: BGL with chronological 100-line windows. Published HDFS numbers use a random split and are compared only with our random-split run.
- They are marked "reported" in every table, with their source, and never averaged with our runs.
- A note states when the published number set its threshold with test labels. LogADEmpirical, the code behind Le & Zhang (2022), picks DeepLog's g by F1 on the test set (`find_best_threshold`), so its HDFS F1 of 0.908 is a label-tuned upper bound.

### 4.4 Protocol details

- **Reproduction check.** Our DeepLog is checked once against the published HDFS number under the reference protocol: random split, top-g rule, g chosen by test F1 over g = 2…10, as LogADEmpirical does. It passes if F1 is within ±0.05 of 0.908 [Le & Zhang, 2022, Table 4]. Because g reads test labels, this number is a diagnostic: it appears only in an appendix, never in a results table (D-0a1b).
- **Thresholds.** Detector-only is reported at the default threshold (99th percentile of validation scores) and across the ρ grid. No threshold reads validation or test labels.
- **Gate-1 diagnostics (D-8206).** Before the cascade: DeepLog with `window_score=count_outside_topg` (Section 6.1) as an added row, and detector-only P, R and F1 on BGL over the val flag-rate targets 1, 2, 3, 5 and 10%, which shows the jump from 0% to at least 51.6% of test windows flagged. Diagnostic rows only.
- **ρ grid.** 1, 2, 5, 10, 15, 20, 30, 50 and 100%, applied to gate 1.
- **Retrieval.** Dropped in v0.3: k = 0 (zero-shot) only.
- **Seeds.** Trained detectors run with 3 seeds; tables show mean ± std. The LLM runs once per configuration, at temperature 0, on top of each detector seed.
- **LLM determinism.** The LLM runs once at temperature 0. A 500-sequence subset is run a second time and the label agreement between the two runs is reported.
- **HDFS.** LLM-only on HDFS is dropped in v0.3. The cascade's LLM verifies a stratified sample of gate-1 flagged test sessions; the sample size is fixed from the BGL cost figures and logged (D-086d).
- **Smoke test (D-5c2b).** 150 windows of 100 lines from the first 100,000 lines of BGL: the 50 with the longest prompts and 100 random ones drawn with a fixed seed. No label is read. More than 3 format errors in 150 triggers K2 (Section 10.2).
- **Pilot (D-6367, sample from D-77c2).** Before the cascade is built, the verifier runs on 300 distinct test windows. The test `<UNK>` templates are taken by falling event count, each with at most its 3 earliest windows, until 300 windows are reached. The selection reads no label. The prompt is frozen and logged before the run, and labels are read only after every verdict is written.
- **Go/no-go (K3, D-5d8a, D-1aa8).** Let J be the share of false positives cleared minus the share of true positives lost, against routing-only (Section 3.5) on the same windows.
  - Unclear, checked first: fewer than 20 of the pilot windows are anomalous, too few to judge. It is handled as "otherwise" below.
  - Go: the lower bound of the 95% CI of J is above 0, and F1 is higher than routing-only.
  - No-go: J ≤ 0, or F1 is not higher than routing-only. The negative-result path (Section 9.2) is followed.
  - Otherwise: LLM-only runs on the full BGL test split and the same rule decides. If the CI of J still contains 0 there, the result is no-go.

  The CI of J is a circular block bootstrap over the windows in time order, with the evaluation settings of Section 4.2 (1,000 resamples, fixed seed, L = ⌈n^(1/3)⌉).

  Shares are used rather than counts because, on test windows with `<UNK>`, false positives outnumber true positives about 5 to 1 (4,101 and 796). A rule on counts would pass an LLM that always answers "normal"; such an LLM has J = 0.
- **Prompt freeze (D-6367).** Because the pilot reads test windows, the prompt may change after it only for output format.
- **Causal replay.** The registry is replayed in time order from an empty state at the start of the test split (Section 3.5, D-12a4). Gate 1, gate 2 and LLM-only share one prompt, so LLM-only runs once and the cascade is replayed from its cached responses. The reported cost still counts the calls the cascade would need (D-280c).
- **Data contamination.** For 200 lines per dataset, the LLM is given the first half of a line and asked to complete it; the exact-match rate is reported. The lines are drawn at random with a fixed seed from the distinct contents of at least 4 words, and split by words (D-06dd). R7 (Section 9.1) is triggered when at least 5% match among the lines whose second half holds a number that the first half does not show (D-8b3f); the rate over all lines is reported next to it. The result is in Section 9.3.
- **Comparing two systems.** A difference in F1 counts as real if the 95% paired bootstrap interval of the difference, computed on the same test sequences, excludes 0. The paired bootstrap follows Koehn (2004); here both systems are resampled with the same circular blocks (Section 4.2).

### 4.5 Ablations

| Ablation | Values | Question | RQ |
|---|---|---|---|
| Flag rate ρ | Grid in 4.4, gate 1 | How do F1 and cost trade off? | RQ2 |
| ~~Retrieved context~~ | – | Dropped with RQ3 (D-086d) | – |
| Routing rule | Two-gate (Section 3.5) / OR rule: flag if gate 1 or gate 2 says anomalous (D-8083) | Does the simpler routing lose anomalies in known-template parts of new-template windows? | RQ1 |
| Gate-1 score | `min_prob` / `count_outside_topg` (D-8206) | Does a count score rank known-template windows better? | RQ1 |
| Registry and cache | Off / on | How much LLM cost do they save, and do they change F1? | RQ2 |
| Uncertain verdict | Read as anomalous (main) / read as normal (sensitivity row, D-6591) | How much does the uncertain policy change F1? | RQ1 |
| Verifier input | Raw line / content / template | Do parameter values help the LLM? | RQ1 |
| Reasoning | Verdict only / reason before verdict | Does asking for a reason change decisions? | RQ1 |
| ~~LLM size~~ | – | Dropped in v0.3 (D-086d) | – |
| Parser | Drain `stream` / Drain `train` | How sensitive is stage 1 to how the parser is fitted? | RQ4 |
| Training data | A2 (filtered) / A2′ (unfiltered) | Does the method work with no labels at all? | All |
| Stage-1 changes to DeepLog | End-of-session target on / off × flag-rate threshold / top-g rule (g = 9) | How much do our changes to the original DeepLog matter? | RQ1 |
| Stage-2 controls | LLM / routing-only / random flagging (Section 4.3) | Does the gain come from the LLM and from the detector's ranking? | RQ1 |

### 4.6 Success criteria

**Minimum bar (fixed now).** On BGL, at its best ρ, the cascade must:
1. beat both trivial baselines and detector-only at the same ρ in F1, with a paired bootstrap interval excluding 0;
2. remove more stage-1 false positives than it loses true positives.

If either condition fails, the result is reported as a negative finding with an analysis of why (Section 9).

**Hypothesis thresholds (fixed after the baselines).** Δp, Δr, ρ\*, k and Δ₄ in H1, H2 and H4 are set once detector-only and LLM-only results exist on BGL. They are recorded in the decision log with the date, before any cascade run (D-3500). Δ₃ is dropped with RQ3.

**Feasibility gate.** On 2027-01-04 the K3 rule in Section 4.4 is applied to the 300 pilot windows (D-77c2, D-5d8a). It is a separate check from the minimum bar, which is unchanged: K3 compares shares and also requires a higher F1 than routing-only, while condition 2 compares counts.

### 4.7 Reporting

- Every table states the dataset, split, seeds and threshold method; LLM tables also state the model, inference provider, precision and run dates.
- Percentages are always shown next to counts.
- Existing rows are never replaced: the Stage 7 rows (DeepLog `min_prob`, BGL F1 0) stay, and every new score, routing or policy variant is an added row (D-3500). One exception: the diagnostic `count_outside_topg` row on BGL was replaced by the one from the retrained checkpoints (D-85ea).

**Results layout.** Each item is one table or figure in `results/`, per dataset unless noted:

| ID | Content | Protocol | Answers |
|---|---|---|---|
| A | Trivial baselines, PCA, DeepLog (= detector-only), routing-only, LLM-only, cascade; plus stage-1 false positives removed and true anomalies lost | Ours: chronological split, label-free threshold, 3 seeds | RQ1 |
| A-fig | F1 versus cost as ρ varies: detector-only, cascade, LLM-only at ρ = 100% | Ours | RQ2 |
| B | Reported numbers next to our runs under the same protocol (HDFS: random split; BGL: chronological 80/20, 100-line windows) | Reference | Comparability |
| C | Stage-1 ablations and diagnostics: end-of-session target × decision rule, gate-1 score, flag-rate grid, parser, A2′ | Ours | RQ1, RQ4 |
| D | Stage-2 controls and LLM ablations (Section 4.5) | Ours | RQ1, RQ2 |
| ~~E~~ | Retrieved context: dropped with RQ3 | – | – |
| F | Known-template versus new-template windows; registry statistics | Ours | RQ4 |
| App. | Reproduction check (Section 4.4) | Reference, g tuned on test labels | Implementation check |

On BGL the reference protocol matches ours, so table B adds only the reported rows to table A.

## 5. Data

The work uses three public Loghub datasets: BGL as the main benchmark, HDFS for comparison with the literature, and Thunderbird as an extremely imbalanced third case. All three are known to have weaknesses, listed in 5.3, and the evaluation is designed around them. Thunderbird is dropped from the experiments in v0.3 (D-086d); its column and rows below are kept for reference.

### 5.1 Source and handling

- **Source:** Loghub [Zhu et al., 2023], downloaded from Zenodo record 8196385 with checksum verification.
- **Storage:** raw files stay in `data/raw/<dataset>/` and are never committed. Parsed and processed data are cached under a hash of the configuration that produced them, so every result can be traced to its exact preprocessing.
- **Development slice:** the first 100,000 lines of each dataset, used only to develop and test code. No reported result comes from it.

### 5.2 Dataset statistics

Figures below come from the cited papers. Our own counts are printed by the pipeline's `[data]` log section and replace these once Stage 3 and Stage 7 runs exist. The BGL column already uses ours (run `2026-12-03_bgl_prepare_seed0`, E-f3e8, see `docs/full_bgl_prepare.md`); the BGL line count and anomalous-line count match the paper.

| | HDFS_v1 | BGL | Thunderbird (first 10M lines) |
|---|---|---|---|
| System | Hadoop file system, 203 EC2 nodes [Xu et al., 2009] | BlueGene/L supercomputer, LLNL | Thunderbird supercomputer, Sandia |
| Lines | 11,175,629 | 4,747,963 | 10,000,000 |
| Anomalous lines | – (labels per session) | 348,460 (7.34%) | 4,937 (0.049%) |
| Label level | Session (`block_id`), from `anomaly_label.csv` | Line: first field `-` = normal, otherwise an alert category | Line, same convention as BGL |
| Grouping | 575,061 sessions | 100-line windows: 47,479 (ours, 63 tail lines dropped; Guan et al.: 47,135) | 100-line windows: 99,997 |
| Anomalous sequences | 16,838 (2.93%) | Ours: train part 3,369 (11.28%), val 628, test 805 (8.48%); Guan et al.: train part 4,009 (10.63%), test 817 (8.67%) | Train part 837 (1.05%); test 29 (0.15%) |
| Test sequences (last 20%) | ≈ 115,000 | 9,497 (ours); Guan et al.: 9,427 | 20,000 |

Sources: Guan et al. (2025) for line counts and window statistics; Xu et al. (2009) for HDFS system details.

### 5.3 Known issues and how the evaluation handles them

| Dataset | Issue | Consequence | Handling |
|---|---|---|---|
| HDFS | 575K sessions reduce to about 680 distinct event-count vectors in the original data, and labels were assigned per distinct vector [Xu et al., 2009] | Near-perfect scores are easy, especially under a random split, where identical sequences fall in both train and test | HDFS is secondary; we report a run with sequences deduplicated between train and test |
| HDFS | Sessions span time, so a session can start before the split point and end after it | A strict "every test timestamp after every train timestamp" split is impossible | Split by session start time (Section 3.3) |
| HDFS | Published numbers almost all use a random split | Our chronological results are not comparable to them | A second, random-split run is kept for that comparison only |
| BGL | Labels mark alert categories, which are largely tied to specific templates | Novelty alone may solve much of the benchmark | The unseen-sequence baseline (Section 4.3) measures this directly |
| BGL, Thunderbird | A window is anomalous if any one of its lines is | Larger windows inflate the anomaly ratio (for example 18% on BGL with 1-hour windows [Le & Zhang, 2022]) | Fixed 100-line windows, the same as the reference papers |
| Thunderbird | Only about 29 anomalous windows in the test split | One wrong window changes recall by about 3 points | Counts and bootstrap intervals are reported; no main conclusion rests on Thunderbird |
| Thunderbird | The anomaly ratio falls from 1.05% in the training part to 0.15% in the test split | Thresholds and detectors see a different distribution at test time | Stated as a threat to validity |
| All | The datasets have been public for years | An LLM may have seen them during pre-training | Contamination check (Section 4.4) |

### 5.4 Preprocessing

1. **Content extraction:** each dataset's header fields (timestamp, node, level, component) are separated from the message content. Parameter values stay in the content.
2. **Parsing:** Drain runs online over the stream in time order (`fit_on=stream`, assumption A5). Template ids are fixed when each line is processed.
3. **Grouping and splitting:** as in Sections 3.2 and 3.3. The proportions are 70% train, 10% validation and 20% test, all chronological. The test split is therefore identical to the reference papers, and validation is taken from what those papers used as training data.
4. **Filtering:** anomalous sequences are removed from train and validation under assumption A2 and kept under A2′.
5. **Vocabulary:** built from training templates only; any other template maps to `<UNK>`.
6. **Normalization for the filter, cache and registry:** parameter values are replaced by type tokens (IP, path, number, block id), following RAPID [No et al., 2023]. The verifier still receives the original content.

## 6. Method

The method is a two-gate cascade (D-e443). A template registry routes every window: windows that hold an unsettled new template go straight to the LLM (gate 2); the rest are scored by DeepLog (gate 1), and only its top-ρ% reach the LLM. A cheap filter and cache remove sequences that need no LLM call, and a frozen open-weight LLM verifies the rest, zero-shot. Section 3.5 gives the formal pipeline; this section fixes each component and explains why it was chosen over the alternative.

### 6.1 Gate 1: lightweight detector

- **Role:** DeepLog detects sequence anomalies over known templates: events out of order, missing events, sessions that stop early. These are anomalies that no view of single templates can see. New templates are not its job in v0.3; they are routed to gate 2.
- **Model:** DeepLog [Du et al., 2017]: a 2-layer LSTM with 64 units that predicts the next template id from the previous h = 10. Defaults follow the original paper (g = 9). On HDFS the trained Stage 7 checkpoints are reused. On BGL DeepLog was retrained once with the end-of-session target off (3 seeds, D-85ea), because the Stage 7 BGL runs had it on, against D-a402; gate 1 uses the new checkpoints.
- **Sequence score:** the score of a sequence is 1 − min p(eᵢ | previous h events) over its positions, so one very unlikely event is enough to raise it (`window_score=min_prob`). The count of events outside the top-g predictions (`count_outside_topg`) is kept as an alternative and is run as a diagnostic row (D-8206). A template unseen in training (`<UNK>`) has probability 0 and always counts as outside the top-g.
- **ALLOWED events:** events of templates the registry has ALLOWED are deleted from the sequence before scoring; no vocabulary id is added and the model is not retrained (D-c442). A window left empty scores 0; a shorter one is padded with `<PAD>` as usual.
- **End of session:** for session-grouped data (HDFS) the model also predicts an end-of-session class after the last event, so a session that stops early gets a low p(end) (D-a402). It is off for fixed windows, whose end is arbitrary.
- **Threshold:** the flag-rate quantile on validation scores, taken over the validation windows without `<UNK>` (Section 3.5, D-700e), never a fixed top-g rule.

Why:
- **Routing new templates instead of scoring them.** Every `<UNK>` window gets the same score, 1.0, so DeepLog cannot rank 51.6% of BGL test windows (recall at a 10% flag rate is 0.192, which equals a random pick inside this tied group; a random pick over the whole test split would give 0.10), and a validation quantile flags either none of them or all of them (`docs/stage7_baselines.md`). The model's parameters (h, g, layers, epochs) cannot change this.
- **DeepLog rather than an embedding model as gate 1.** On HDFS, almost no test event is new (0.06%) and the anomalies are sequence anomalies over known templates, which DeepLog ranks well (AU-PR 0.970) and an embedding of single templates would not see. On BGL, an embedding would measure how new a template is, not whether it signals a failure: at least 98.5% of BGL's new test events are new message types rather than variants of known ones (`docs/bgl_unk_investigation.md`).
- **Deleting ALLOWED events rather than giving them new ids.** A new id needs retraining on windows judged by the LLM, which would build a wrong "normal" verdict into the weights; deleting events is reversible and needs no training.
- **DeepLog rather than LogBERT.** On BGL under the reference protocol, both reach the same F1 (0.285 versus 0.283), but DeepLog trains about 6 times faster and tests about 13 times faster [Guan et al., 2025, Table III]. It also raises alarms earliest [Le & Zhang, 2022].
- **DeepLog rather than PCA.** PCA uses event counts and ignores order, so it cannot see missing or reordered events. PCA remains a baseline.
- **A continuous score rather than the original top-g yes/no rule.** The cascade needs to rank sequences to send exactly the top ρ% to the LLM, and the yes/no rule gives no ranking.
- **A flag-rate threshold rather than one tuned for F1.** Tuning for F1 needs labels. A flag rate also fixes the LLM cost in advance.
- **An end-of-session target, which the original DeepLog lacks.** Without it, 612 of DeepLog's 698 missed HDFS anomalies (random split) were sessions cut off after two events, which look normal event by event; with it, misses fell to 10 (B-7b9e). LogADEmpirical catches these sessions by accident: it pads only sessions shorter than h + 1, so their padded context never occurs in normal training.

### 6.2 Filter, cache and template registry

- **Normalization:** parameter values are replaced by type tokens (IP, path, number, block id), following RAPID [No et al., 2023].
- **Filter:** a gate-1 flagged sequence whose normalized form exactly equals a normalized training sequence is labeled normal without calling the LLM. The filter runs only under assumption A2, where training sequences are known to be normal; under A2′ it is switched off.
- **Cache:** gate-1 verdicts are stored per normalized sequence. Gate-2 verdicts are stored per (template, normalized sequence) while the template is NEW or PENDING; once it is settled, its state alone decides later windows (D-f17c).
- **Registry:** one row per new template, keyed by its Drain id: state, counters of normal, anomalous and uncertain verdicts, first and last time seen. The rules are in Section 3.5, step 7: K = 3 normal verdicts on three different normalized windows make a template ALLOWED, one anomalous verdict makes it FLAGGED, and U = 3 uncertain verdicts make it ESCALATED.

Why:
- **An exact match rather than a similarity threshold.** A threshold would have to be tuned, and tuning it well needs labels. An exact match to a known-normal sequence needs no tuning.
- **A cache.** Normalized windows repeat often in system logs, and at temperature 0 the LLM would return the same verdict anyway. The cache changes cost, not accuracy, which the registry-and-cache ablation (Section 4.5) checks.
- **A registry of templates rather than one verdict per window.** BGL's test split has 647 distinct new templates but 4,897 windows that hold one, and the 50 most frequent templates cover 98.8% of the new events (`docs/bgl_unk_investigation.md`). Settling each template a bounded number of times (at most K + U calls) is what makes the LLM affordable on drifting logs (RQ2).
- **K checks on different windows.** The same prompt sent K times at temperature 0, behind a cache, is one piece of evidence; K windows in different contexts that are all judged normal are K pieces.
- **The memory lives in the pipeline, not in the LLM.** Each LLM call is independent and is not told earlier verdicts, so the K checks stay independent and the LLM cannot anchor on its own past answers.
- **No re-check of ALLOWED templates (D-12a4).** A time-to-live adds parameters and cost that the short test span does not need; the number of templates allowed by mistake is measured instead.

### 6.3 Stage 2: LLM verifier

**Model (D-0d09, D-1e64, D-b744)**
- Main model: **Qwen3.5-9B**, open weights under Apache 2.0, instruction-tuned, frozen, queried at temperature 0 through a hosted inference provider (assumption A4): `Qwen/Qwen3.5-9B` on DeepInfra, called through OpenRouter as `qwen/qwen3.5-9b`. The request is pinned to DeepInfra's bfloat16 endpoints with fallbacks off, and only to endpoints that support every parameter sent. A response that names another provider, or none, raises an error and is not cached (D-b744).
- Thinking mode is turned off with `reasoning.enabled = false` in the request (D-c479), to be confirmed in the smoke test; the short `reason` field in the output plays its role. A response that still contains reasoning raises an error. Output is constrained with the provider's JSON mode, and `max_tokens` is 512.
- Fallback provider: Together with the same model, used if DeepInfra fails. The two serve different precisions (bfloat16 and FP8), so a change of provider means rerunning the whole experiment; results from two providers are never mixed.
- Fallback model: **Llama 3.1 8B Instruct**, used only when Qwen itself fails K2: thinking cannot be turned off, or more than 3 of the 150 smoke-test windows end in a format error (Section 4.4). A provider failure does not trigger it.
- Every LLM run logs the model, provider, precision and date. The API key is read only from an environment variable or a gitignored `.env` file and never appears in configs, logs, run directories, cache keys or cache records.
- Response cache (D-21ca): the key covers provider, model, prompt and parameters. Each record stores the raw response, token counts, latency and time.
- The size ablation is dropped in v0.3 (D-086d).

**Input**
- The sequence's content lines, numbered so the LLM can cite them, with timestamps and header fields removed and parameter values kept.
- Consecutive identical lines are collapsed into one line with a repeat count (for example `[×37]`) to shorten the prompt.
- No retrieved sequences in v0.3 (zero-shot).
- Previous verdicts are never part of the prompt (Section 6.2).

**Prompt**
- One neutral prompt serves gate 1, gate 2 and LLM-only (D-280c). The task is framed as deciding whether a log window shows a real problem. The prompt does not say that the window was flagged or that it holds a new template.
- The prompt defines a real problem as a fault that needs an operator's attention, and says that one line showing one makes the window anomalous, which is the label rule of Section 3.2 (D-9f93).
- The prompt states that words such as "error" or "exception" can appear during normal operation.
- The output fields come in this order: `reason`, `evidence_lines`, `verdict`, so the LLM writes its reasoning before its verdict.
- Output is JSON: `{"reason": …, "evidence_lines": […], "verdict": "normal" | "anomalous" | "uncertain"}`. The prompt asks for at most 5 evidence lines and allows "uncertain" only when the lines suggest a problem without enough evidence to decide (D-6591).

**Prompt development**
- The prompt is written from domain knowledge and checked on the development slice (Section 5.1) for format only.
- Prompt v1 tells the LLM that the window was flagged or holds a new message type, so it does not meet D-280c. It stays unedited (D-dd1a), and the neutral wording is a new version, frozen and logged before the pilot (Section 4.4). The pilot reads test windows, so after it the prompt may change only for output format; any other change needs a new decision and is reported (D-6367).
- No accuracy-driven tuning on labeled data is allowed. Every prompt version is logged.

**Failure handling**
Three kinds of failure are kept apart (D-f18d):
- Network or HTTP error: the call is retried. It is not a verdict and is not cached.
- Wrong output format: the LLM is asked once more with a format reminder. If that also fails, the window stays flagged with `format_error = true`, and the template's uncertain counter does not rise. An answer with null or blank content is treated the same way and uses the same single reminder (D-afe2).
- The LLM answers "uncertain": the window stays flagged and the uncertain counter rises (Section 3.5, step 7).

Why:
- **Content rather than templates.** Templates drop parameter values, which carry information: on BGL, LogLLM reaches a precision of 0.943 with raw text versus 0.861 with masked parameters [Guan et al., 2025, Table IV], and the original HDFS study found its signal in variable values [Xu et al., 2009].
- **Content rather than full raw lines.** Timestamps and node ids add noise; ChatGPT performed better on content than on raw lines [Qi et al., 2023].
- **A whole window rather than one template at a time.** LogPrompt labels each template separately and cannot see order or missing events [Liu et al., 2023].
- **Reasoning before the verdict.** Asking for a reason raised LogPrompt's session F1 on BGL from 0.189 to 0.307 [Liu et al., 2023]. The cited lines also make Hit@k measurable (Section 4.2).
- **A frozen model rather than fine-tuning.** Fine-tuning needs labeled anomalies and long training: LogLLM needs about 18 hours on a 48 GB GPU [Guan et al., 2025].
- **An open-weight model rather than a closed commercial API.** Pinned public weights make results reproducible, and a deployment can serve them locally, which matters because real logs can contain sensitive data [De la Cruz Cabello et al., 2025]. The cost is that small open models may be weaker than the largest commercial ones.
- **Hosted inference rather than a local GPU in v0.3 (D-0d09).** No local GPU is available, and the deadline is the end of January 2027. BGL and HDFS are public datasets, so sending them to a provider exposes nothing new; for private logs, a deployment would serve the same weights locally. The provider's serving stack (precision, batching) can still make outputs differ slightly across runs; the determinism check (Section 4.4) measures this.
- **An "uncertain" verdict that keeps the alert.** The LLM never clears an alert it cannot decide, so recall is not lost to indecision; the uncertain rate is reported so that over-use is visible.
- **Keeping the alert on a format failure, without counting it as uncertain.** No recall is lost to an output error. A malformed answer says nothing about the template, so it does not push the template towards ESCALATED. Format errors are reported separately.
- **One neutral prompt.** The same window gives the same prompt in LLM-only and in the cascade, so LLM-only runs once and the cascade is replayed from the cache. The comparison then differs only in routing, not in wording.

### 6.4 Retrieval (RQ3, dropped in v0.3)

*Not built in v0.3 (D-086d). Kept for reference and future work.*

- **Index:** normalized training sequences, filtered under A2 and unfiltered under A2′. Labels of retrieved sequences are never read.
- **Candidates:** the 50 nearest training sequences by cosine similarity of sentence embeddings from a general-purpose pretrained encoder.
- **Reranking:** token-level maxSim, as in RAPID [No et al., 2023]; the top k distinct sequences are kept (k = 1, 3, 5).
- **Exclusion:** exact normalized matches are not retrieved, since the filter (6.2) already handles them.

Why:
- **Normal examples only.** In-context normal examples raised ChatGPT's F1 on Spirit, while anomalous examples made it collapse to labeling everything normal [Qi et al., 2023]. Normal examples also need no anomaly labels.
- **A few nearest sequences rather than many.** Comparing with the single nearest normal sequence clearly beat averaging over several in RAPID (F1 0.9999 versus 0.4659 on BGL in their setting), because further neighbors belong to unrelated log types [No et al., 2023].
- **Embeddings with token-level reranking rather than keyword search alone.** Log lines mix identifiers with natural-language words; the token-level step keeps small differences, such as one changed word, visible.

### 6.5 Summary of design choices

| Component | Chosen | Main alternative | Deciding reason |
|---|---|---|---|
| Routing | Two gates: new templates to the LLM, known templates to DeepLog | One detector score for every window | New templates tie at the top score and cannot be ranked |
| New-template memory | Registry by Drain id, K = 3, U = 3 | One LLM call per window; new vocab ids with retraining | Bounded cost; reversible; no LLM-labelled training |
| Detector | DeepLog | LogBERT; embedding model | Same F1 on BGL, much cheaper; sees order, which embeddings of single templates do not |
| Sequence score | Continuous (min probability) | Top-g yes/no | Ranking is needed to control ρ |
| Threshold | Flag-rate quantile on validation windows without `<UNK>` | Best F1; quantile over all validation windows | No labels, fixed cost; validation routed like test |
| Filter | Exact normalized match | Similarity threshold | No tuning, no labels |
| Verifier input | Content with parameters, whole window | Templates, one at a time | Keeps parameter values and order |
| Reasoning | Reason before verdict | Verdict only | Better decisions, measurable evidence |
| Verdict | normal / anomalous / uncertain (kept as alert) | normal / anomalous | No recall lost to indecision |
| LLM | Qwen3.5-9B, open weights, frozen, hosted | Fine-tuned, closed API, or local GPU | No labels, reproducibility; no local GPU before the deadline |
| ~~Retrieved context~~ | Dropped in v0.3 | – | – |

## 7. Related work and gap

Prior work either detects cheaply without semantics, uses semantics only with labels, or uses an LLM on every log; none of the works reviewed lets a lightweight detector decide which windows an LLM verifies, measures the resulting accuracy–cost trade-off, or checks LLM explanations against line labels.

### 7.1 Five groups of methods

**Lightweight detectors without anomaly labels.** PCA [Xu et al., 2009] flags sessions whose event-count vectors fall outside the normal subspace. DeepLog [Du et al., 2017], LogAnomaly [Meng et al., 2019] and LogBERT [Guo et al., 2021] learn normal event sequences and flag unlikely events; LogGPT [Han et al., 2023] replaces the LSTM with a small GPT-2 tuned by reinforcement learning. All of them work on template ids, are cheap to run, and under a chronological split reach high recall but low precision on BGL. DeepLog's own remedy for false positives is a human who labels them at runtime [Du et al., 2017].

**Supervised detectors.** LogRobust [Zhang et al., 2019] adds semantic template vectors and attention to resist log evolution. NeuralLog [Le & Zhang, 2021] and LogLLM [Guan et al., 2025] read log text with pretrained language models; LogLLM couples BERT with a fine-tuned Llama-3-8B and reaches the best published BGL F1. All need labeled anomalies; 1% wrong labels cuts LogRobust's F1 by about 37% [Le & Zhang, 2022], and LogLLM needs about 18 hours of training on a 48 GB GPU.

**LLM prompting.** LogPrompt [Liu et al., 2023] prompts ChatGPT zero-shot on each template and adds natural-language explanations, rated by human experts. Qi et al. (2023) prompt ChatGPT on whole windows. RAGLog [Pan et al., 2023] retrieves normal log entries for an LLM to compare against. These methods need no training data but run the LLM on every log, and used alone they over-flag (Section 1.3).

**Training-free retrieval.** RAPID [No et al., 2023] compares each test log with its nearest normal log in a pretrained encoder's embedding space, with no LLM and no training. Under the reference protocol its precision is high but its recall is low.

**Evaluation studies and reviews.** Le & Zhang (2022) show that random splits, large windows and missing specificity inflate published results; their protocol is the one this work follows. Zamanzadeh Darban et al. (2024) review time-series anomaly detection and its metrics, including thresholding without labels. De la Cruz Cabello et al. (2025) review LLMs for log anomaly detection and note that none yet handles logs in real time.

**Outside logs.** In industrial visual inspection, Myriad uses a pretrained anomaly detector as an expert that guides a multimodal LLM, a structural precedent for detector-plus-LLM pipelines [cited via Li et al., 2025; primary source to be read].

### 7.2 Comparison under the reference protocol

BGL, chronological 80/20 split, 100-line windows [Guan et al., 2025, Table II], unless noted.

| Method | Group | Anomaly labels | Reads log text | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| DeepLog | Lightweight | No (normal-only training) | No | 0.166 | 0.988 | 0.285 |
| LogAnomaly | Lightweight | No (normal-only training) | Template vectors | 0.176 | 0.985 | 0.299 |
| LogBERT | Lightweight | No (normal-only training) | No | 0.165 | 0.989 | 0.283 |
| RAPID | Training-free retrieval | No (normal reference set) | Yes | 0.874 | 0.399 | 0.548 |
| LogRobust | Supervised | Yes | Template vectors | 0.696 | 0.968 | 0.810 |
| NeuralLog | Supervised | Yes | Yes | 0.792 | 0.884 | 0.835 |
| LogLLM | Supervised | Yes | Yes | 0.861 | 0.979 | 0.916 |
| LogPrompt* | LLM prompting | No | Yes (per template) | 0.249 | 0.834 | 0.384 |

\* Different protocol: baselines trained on the first 4,000 lines only [Liu et al., 2023]; shown for scale, not for direct comparison.

### 7.3 Closest works and how this work differs

| Closest work | What it does | Difference here |
|---|---|---|
| DeepLog with online update [Du et al., 2017] | A human labels the detector's false positives | An LLM replaces the human; no labels at runtime |
| LogPrompt [Liu et al., 2023], Qi et al. (2023) | An LLM labels every log or window | The LLM sees only flagged windows, plus normal context |
| RAPID [No et al., 2023] | Nearest-normal comparison decides alone | Nearest normal windows become context for an LLM decision |
| LogLLM [Guan et al., 2025] | Fine-tuned LLM with labels | Frozen LLM, no labels, a fraction of the compute |

### 7.4 Gap

1. **No detector-gated LLM verification.** Among the works reviewed, no log anomaly detector decides which windows an LLM verifies (RQ1).
2. **No accuracy–cost curve.** LLM methods report accuracy at one operating point; none reports how accuracy changes with the share of logs sent to the LLM (RQ2).
3. **Context for verification untested in a cascade.** Retrieval has been used as a detector (RAPID) or as LLM context on every log (RAGLog), not as context for verifying flagged windows (RQ3; not addressed in v0.3).
4. **Explanations judged by impression.** LogPrompt's explanations were rated for usefulness and readability, not checked against which lines were truly anomalous (Section 4.2).
5. **Robustness of LLM-based methods to log evolution.** Injection tests exist for supervised models [Zhang et al., 2019] but not for LLM verification (RQ4).

The literature search so far covers the works listed in the references. Before submission, it will be extended with a systematic search for LLM-based log analysis and for model cascades or routing in other domains, and this section will be updated.

## 8. Scope

The thesis builds and evaluates one cascade (a template registry, DeepLog and a frozen open-weight LLM) on two public datasets, offline; it does not aim to beat supervised methods or to build a production monitoring system.

### 8.1 In scope

- **Pipeline:** the two-gate routing with the template registry, DeepLog as the gate-1 detector, the filter and cache, and a frozen open-weight LLM verifier, zero-shot (Section 6).
- **Data:** HDFS and BGL, under the protocol in Section 4.
- **Experiments:** RQ1, RQ2 and RQ4, the baselines in Section 4.3 and the ablations in Section 4.5 that v0.3 keeps.
- **Evaluation of explanations:** evidence precision and Hit@k on datasets with per-line labels.
- **Demo:** a replay of BGL test windows showing detector scores, LLM verdicts, reasons and evidence lines (Section 11).
- **Code:** a reproducible repository with configuration files, fixed seeds and logged runs.

### 8.2 Out of scope

| Item | Why it is excluded |
|---|---|
| Fine-tuning the LLM | Needs labeled anomalies and large compute; contradicts the no-label setting (Section 6.3) |
| Online or incremental learning of the detector | The detector is trained once per run; DeepLog's online update needs human labels. Retraining DeepLog on templates the LLM allowed is future work: it would build LLM errors into the weights (Section 6.1) |
| Retrieval of normal context (RQ3) | Dropped for the January 2027 deadline (D-086d) |
| Thunderbird, LLM size ablation, injection tests for RQ4, LLM-only on HDFS | Dropped for the January 2027 deadline (D-086d) |
| Other stage-1 detectors as main results (LogBERT, LogGPT, PCA) | DeepLog is enough to answer the research questions; other detectors appear only as baselines or as reported numbers |
| Log parsing research | Drain is used as-is; a second parser appears only as an ablation |
| Root-cause analysis and repair suggestions | The task stops at detecting and justifying an anomaly |
| Closed commercial LLMs | Reproducibility, privacy in deployment and cost (Section 6.3). Hosted inference of open weights is used (D-0d09) |
| New or private datasets | Only public Loghub datasets, so results can be reproduced |
| Real-time streaming deployment | Experiments run offline on recorded logs; latency is measured per sequence instead |
| Multi-modal signals (metrics, traces) | Only log text is used |

### 8.3 Non-goals

- **Beating supervised methods in F1.** LogLLM (BGL F1 0.916) uses labels and hours of fine-tuning; the aim is to move a label-free pipeline from the normal-only range (F1 ≈ 0.28–0.30) toward the supervised range at a controlled cost.
- **Finding the best LLM.** One open model of about 9B parameters is used; whether a different size would do better is left open (the size ablation is dropped in v0.3).
- **Optimizing prompts for accuracy.** Prompt changes are limited to format and clear failures (Section 6.3).
- **Proving the method generalizes to all systems.** Results hold for the three datasets used; Section 9 discusses what may not transfer.

### 8.4 Reductions if time runs short

In this order:

1. ~~Drop Thunderbird; keep HDFS and BGL.~~ Applied in v0.3 (D-086d).
2. Run LogPrompt only on BGL, or report it as a published number with its protocol noted.
3. ~~Reduce RQ4 to the natural-evolution analysis on BGL, without injection.~~ Applied in v0.3.
4. ~~Reduce the LLM size ablation to two models.~~ Applied further in v0.3: one model.
5. ~~Run retrieval with k = 1 and 3 only.~~ Applied further in v0.3: RQ3 dropped.
6. Drop the HDFS cascade run and report HDFS for the baselines only (trigger: K4 in Section 10.2).

RQ1 and RQ2 on BGL, the minimum bar in Section 4.6, the RQ4 analysis on BGL, and the demo are never reduced.

## 9. Risks and fallbacks

The largest risk is that the LLM does not remove enough false positives, because zero-shot LLMs over-flag logs (Section 1.3); every other risk has a cheaper fallback, and a negative result on the main risk still yields a complete thesis (9.2).

### 9.1 Risks

| ID | Risk | Early signal | Mitigation | Fallback |
|---|---|---|---|---|
| R1 | The LLM labels most flagged windows anomalous, removing few false positives | The LLM's share of "anomalous" verdicts in the pilot (Section 4.4) is close to 100% | The prompt is neutral (it does not say the window was flagged, D-280c) and states that normal logs contain error words | K3 no-go (J ≤ 0 or F1 not above routing-only, D-5d8a): report as a negative result with error analysis (9.2) |
| R2 | The LLM removes true anomalies, so recall falls more than precision rises | In the pilot, the share of true positives lost is at least the share of false positives cleared (J ≤ 0; K3, D-5d8a) | "Uncertain" verdict kept as an alert (D-6591); reasoning before the verdict | Report the trade-off curve; recommend the cascade only at the ρ values where the bar holds |
| R3 | Prompts are too long or the LLM is too slow | Prompt length and latency in the smoke test (Section 6.3) | Collapse repeated lines; registry and cache; parallel calls across templates; capped output | LLM-only on a sample only |
| R4 | Not enough GPU memory or time | No local GPU (2026-12) | Hosted inference of open weights (D-0d09) | Fallback model Llama 3.1 8B; reductions in Section 8.4 |
| R5 | DeepLog does not reproduce the reference numbers | The reproduction check (Section 4.4) fails | Compare with deep-loglizer and LogADEmpirical under the same split | Use the LogADEmpirical implementation as stage 1 and document the gap |
| R6 | Novelty alone solves most of BGL | The unseen-sequence baseline reaches an F1 close to DeepLog or higher | Report results separately for windows with only known templates; give more weight to RQ4 | Reframe the contribution around cost and verified explanations. **Triggered** (Stage 7, 2026-12-10): unseen-sequence F1 0.241 against DeepLog 0.000 on BGL; v0.3 routes new templates to the LLM and makes RQ4 central (D-e443, D-086d) |
| R7 | The LLM has seen the datasets in pre-training | Exact-match rate of at least 5% in the contamination check, on lines with a new number in the second half (Section 4.4, D-8b3f). **Not triggered** (2026-12-23): 0% on BGL and HDFS | Rename identifiers and perturb parameter values, then re-run a subset | Report as a threat to validity with the measured rate |
| R8 | The LLM is not deterministic at temperature 0 | Label agreement below 95% on the repeated 500-sequence subset | Majority vote over 3 runs for disagreeing sequences | Report agreement and the F1 range across runs |
| R9 | Many outputs fail to parse | More than 3 format errors in the 150 smoke-test windows (K2, D-5c2b) | The provider's JSON mode; one retry with a format reminder | The window stays flagged with `format_error = true` and no uncertain count (D-f18d); format errors reported; Llama 3.1 8B if K2 triggers |
| R10 | The schedule slips | A milestone in Section 10 missed by more than one week | Reductions in Section 8.4, in order | Kill criteria in Section 10 |
| R11 | A template is allowed by mistake and its later failures are never seen | Templates wrongly allowed (Section 4.2, evaluation only) | K = 3 checks on different windows; uncertain never counts toward K | Report the count and the anomalies missed through them |
| R12 | The LLM over-uses "uncertain", so the cascade falls back to detector-only | Uncertain share in the pilot | Prompt states when uncertain is allowed; U caps calls per template | Report the uncertain rate as the reason for a negative result |
| R13 | The hosted provider changes the model or its serving | Model name, precision or determinism agreement differs between runs | Log provider, precision and dates per run; run the main experiments in one short period | Re-run the determinism subset; report the difference |

H3 or H4 being false is not a risk to the thesis: either is a valid answer to its research question and is reported as such.

### 9.2 If the main hypothesis fails

If the cascade fails the minimum bar in Section 4.6, the thesis still delivers:

1. **A strict re-evaluation** of trivial baselines, PCA and DeepLog under a chronological, label-free protocol on HDFS and BGL.
2. **Accuracy–cost curves** for detector-only, LLM-only and the cascade, showing where the LLM helps and where it does not.
3. **An error analysis of the LLM's decisions** on flagged windows, grouping failures by cause (for example error-word bias, missing context, unseen templates) with examples.
4. **Guidance** on when LLM verification of log alerts is not worth its cost.

### 9.3 Threats to validity

**Internal validity**
- Assumption A2 uses labels once to filter training data. The A2′ ablation measures how much results depend on it.
- The prompt is checked on a labeled development slice. Changes are limited to format and clear failures, and every version is logged (Section 6.3).
- The pilot (Section 4.4) reads 300 test windows, chosen without labels by template event count and time (D-77c2). The prompt is frozen before it, labels are read only after every verdict is written, and after it the prompt changes only for output format; any other change is reported (D-6367). The sample favours frequent new templates and early windows, so its J and F1 need not hold for the whole test split.
- The K3 rule, the pilot sample and the smoke-test limit were changed on 2026-12-22, before any LLM verdict existed (D-5c2b, D-77c2, D-5d8a). The reason for the K3 change uses the test label counts of windows with `<UNK>` (4,101 normal, 796 anomalous), known from Stage 7.
- The gate-1 threshold and score variants were revised, and DeepLog on BGL was retrained without the end-of-session target (D-85ea), after the Stage 7 test results were seen. The retraining applies a rule set before those runs (D-a402) and leaves F1 at 0. The threshold and score revision rests on a mechanism visible without labels (the `<UNK>` share of val and test windows and the tie at score 1.0), every change is recorded before its run, and the Stage 7 rows stay in the tables unchanged (D-3500).
- Deleting ALLOWED events hides an allowed template that suddenly floods the log; rate anomalies of allowed templates are not detected in v0.3.
- An anomalous verdict on a window with several new templates must be attributed to some of them; the proposed rule (Section 3.5, step 7) relies on the cited evidence lines, which may be wrong.
- Implementation errors are guarded by the tests in each stage of `plan.md` and by reproducing published baseline numbers.
- The purge of the chronological split leaves val skewed toward short-lived blocks (full HDFS: 50.5% of val blocks purged, against 11.3% of train; `docs/full_hdfs_prepare.md`, `docs/pca_hdfs_check.md`). Every threshold computed from val scores (PCA and DeepLog `val_percentile`, POT) may therefore not represent the test score distribution, for example the very different F1 of PCA on HDFS chrono (0.047) and random (0.736). On BGL the val and test `<UNK>` rates differ (5.3% and 51.6% of windows), which puts the val threshold at the `<UNK>` score and flags nothing (`docs/stage7_baselines.md`). The results report AU-PR and recall at fixed flag rates next to threshold-based F1 for this reason (D-06d2).

**Construct validity**
- A window is labeled anomalous if any one line is, which ties the difficulty of the task to the window size.
- BGL labels mark alert categories, which are close to template identity, so they may reward novelty more than understanding (R6).
- Hit@k measures whether the LLM points at anomalous lines, not whether its reasoning is correct or useful.
- Cost depends on the hardware and serving library; both are reported with every cost figure. With hosted inference, latency also depends on the provider's load, so call and token counts are the main cost measure.

**External validity**
- The three datasets come from supercomputers and a Hadoop cluster recorded years ago. Results may not transfer to modern microservice logs, whose formats, volumes and failure types differ.
- One detector and one open-weight LLM are tested; other combinations may behave differently.
- The experiments send public logs to a hosted provider. A deployment on private logs would need the same weights served locally; its latency and cost would differ.
- Experiments replay recorded logs offline; a live system adds concerns, such as bursts and back-pressure, that are not measured.

**Conclusion validity**
- Trained detectors use 3 seeds; the LLM runs once per configuration at temperature 0. Differences are judged by paired bootstrap intervals, not by point estimates alone.
- Possible data contamination of the LLM (R7) may inflate LLM results. In the contamination check (Section 4.4, D-1054) no line with a new number was completed exactly (0 of 133 on BGL, 0 of 200 on HDFS); over all lines the rates are 1 of 200 and 0 of 200. This shows no verbatim recall, but it does not prove that the LLM never saw the data. The check is also weak: many answers ran into the token limit in a repetition loop (76 BGL, 31 HDFS) or only repeated the first half (57 and 61), which leaves 37 of 133 and 108 of 200 real attempts.

## 10. Plan, milestones and kill criteria

Version 0.3 moves the deadline to the end of January 2027 (D-086d, D-6367). The feasibility of the LLM step is tested first, in a pilot that ends with a go/no-go decision on 2027-01-04. Each milestone ends with a dated decision. Implementation stages and their tests are in `docs/plan.md`. A milestone that finishes early lets the next one start early. The writing of the background, data and baseline chapters runs in parallel from M2 on, since those results exist.

### 10.1 Milestones

| Milestone | Target date | Deliverables | Done when |
|---|---|---|---|
| M0. Data pipeline | Done (2026-11-10) | Plan stages 0–3 merged | Leakage tests pass; follow-up branch `fix/stage-1-3-protocol` merged before Stage 5 |
| M1. Baselines | Done (2026-12-10; target was 2026-11-30) | Plan stages 4–7: trivial baselines, PCA and DeepLog on HDFS and BGL, 3 seeds | Baseline table in `results/tables/`; DeepLog passes the reproduction check (Section 4.4). Hypothesis thresholds moved to M4 (D-3500) |
| M2. Verifier setup | 2026-12-28 | LLM smoke test (prompt length, latency, format errors) and the model decision; contamination check; v0.3 decisions recorded; gate-1 diagnostics (D-8206) | Smoke figures logged; model, provider and precision recorded in the decision log |
| M3. Pilot | 2027-01-04 | Verifier on 300 test windows with `<UNK>` templates, prompt frozen first (Section 4.4, D-77c2) | Go/no-go recorded in the decision log |
| M4. Cascade build and LLM-only | 2027-01-11 | Registry, two-gate routing and causal replay with tests; LLM-only on the BGL test set; determinism check | LLM-only results logged with cost figures; hypothesis thresholds recorded before any cascade run |
| M5. Cascade runs (RQ1, RQ2) | 2027-01-18 | Cascade on BGL over the 3 DeepLog seeds; ρ sweep on gate 1; routing-only control; HDFS on a sample of gate-1 flagged sessions | RQ1 and RQ2 tables and F1-versus-cost curves; minimum bar checked |
| M6. Analysis and demo (RQ4) | 2027-01-25 | Known-template versus new-template tables; registry statistics; uncertain sensitivity row; error analysis; demo (Section 11) | RQ4 table filled; demo runs end to end on BGL |
| M7. Write-up | 2027-01-31 | Full thesis draft | Draft sent to the advisor |
| Defense | Date set by the faculty | Slides and rehearsal | – |

Rough compute check: LLM-only on BGL needs one call per test window (9,497) before the cache; at 1 sequence per second that is about 2.6 hours sequentially, and less with parallel calls on the hosted provider. In the cascade, gate 2 needs at most K + U = 6 calls per new template, so at most about 3,900 calls for BGL's 647 new test templates, plus the gate-1 flagged windows.

### 10.2 Kill criteria and decision points

The v0.2 criteria K2–K5 are replaced by the ones below (D-6367).

| ID | Date | Condition | Decision |
|---|---|---|---|
| K1 | 2026-11-30 | DeepLog is still outside the reference ranges | Switch stage 1 to the LogADEmpirical implementation (R5), allow at most one extra week, document the gap. **Not triggered** (2026-11-30): reproduction check F1 0.910 versus 0.908 (D-0a1b) |
| K2 | 2026-12-28 | In the smoke test, Qwen3.5-9B's thinking mode cannot be turned off, or more than 3 of the 150 windows end in a format error (D-5c2b). A provider failure is not K2: it means Together with the same model (D-1e64) | Switch to Llama 3.1 8B Instruct (D-0d09); if it also fails, run the pilot and LLM-only on samples only |
| K3 | 2027-01-04 | No-go in the pilot: J ≤ 0, or F1 not higher than routing-only, with at least 20 anomalous pilot windows (Section 4.4, D-5d8a, D-1aa8) | Stop building the method; follow the negative-result path in Section 9.2 and use the remaining time for analysis, the error study and writing. Go needs the lower 95% CI bound of J above 0 and a higher F1. In between, or with fewer than 20 anomalous windows, LLM-only runs on the full BGL test split and the same rule decides; a CI of J that still contains 0 there is a no-go |
| K4 | 2027-01-14 | The registry and cascade build is more than 3 days behind M4 | Drop the HDFS cascade run (Section 8.4, item 6) |
| K5 | 2027-01-25 | Results freeze | No new runs; only analysis of logged outputs, writing, figures and the demo |

### 10.3 Working rules

- Every decision that changes the protocol, a threshold or the scope is recorded in `notes/decisions.md` with its date and reason.
- Every reported number comes from a logged run in `experiments/runs.jsonl`; no number is typed into the thesis by hand.
- The spec is updated when a decision changes it, and its version and date are bumped.

## 11. Demo

The demo replays BGL test windows through the cascade and shows, for each flagged window, what the detector saw, what the LLM decided and which lines it cited, next to the ground truth. It runs offline on a laptop from frozen results, so it does not depend on a GPU or network at the defense.

### 11.1 Purpose

- Show the committee how the cascade works on real logs, one window at a time.
- Make the accuracy–cost trade-off (RQ2) concrete.
- Show explanations next to the true anomalous lines, including cases where the LLM is wrong.

### 11.2 Views

1. **Stream view.** BGL test windows play in time order. Each window shows its route and its path through the cascade: gate 1 not flagged; gate 1 flagged and filtered, taken from the cache or verified by the LLM; gate 2 verified by the LLM; or flagged by the registry with no call. Running counters show windows processed, LLM calls made, templates per registry state, and alerts raised by detector-only versus the cascade.
2. **Window view.** For one window: the numbered content lines; the new templates in it and their registry state; the lines DeepLog found least likely (gate 1); the LLM's verdict, reason and evidence lines; and the ground-truth anomalous lines highlighted for comparison.
3. **Trade-off view.** A ρ slider that shows precision, recall, F1, LLM calls and latency per 1,000 windows for detector-only and the cascade at that ρ, read from the frozen results of the ρ sweep.

### 11.3 Cases shown

Four kinds of window are prepared, each picked by a fixed rule (a seeded random draw within its category) rather than by hand, so the demo does not cherry-pick:

| Case | What it shows |
|---|---|
| True anomaly kept | The LLM confirms a real anomaly and cites the right lines |
| False positive removed | The LLM clears a window DeepLog flagged or a window with a new template, for example one with error words |
| True anomaly lost | The LLM wrongly clears a real anomaly, shown openly with its reason |
| False positive kept | The LLM agrees with a wrong detector alert |

### 11.4 Data and modes

- **Replay mode (default):** reads the frozen run artifacts (`scores.parquet`, LLM outputs, metrics) produced by the final experiments. No model runs during the demo.
- **Live mode (optional):** runs the verifier on 3–5 chosen windows, if the provider API or a GPU is reachable at the defense, to show that the replay is not scripted.

### 11.5 Implementation

- A small web app built with a Python UI framework, such as Streamlit, reading files from a results directory.
- One command starts it, for example `uv run demo --run <run_id>`.
- No new results are computed for the demo; every number shown is traceable to a logged run.

### 11.6 Done when

- The demo starts with one command on a laptop with no GPU and no network.
- All three views work on the frozen BGL results.
- Each of the four cases in 11.3 has at least one example, picked by the fixed rule.
- A 5-minute walkthrough script exists and has been rehearsed once.

## 12. Open questions

Nine questions remain open. Each has a date or milestone by which it must be answered. Once answered, a question is removed from this list and recorded in `notes/decisions.md` with its date, the decision, the alternatives considered and the reason. Answered in v0.3: Q1 (hosted inference, D-0d09), Q6 (Qwen3.5-9B, fallback Llama 3.1 8B, D-0d09), Q7 (uncertain from the start, D-6591), and the format-error half of Q10 (more than 3 of 150 smoke-test windows, D-5c2b). Dropped with the scope cut (D-086d): Q9 (retrieval encoder) and Q11 (Thunderbird). Dropped on 2026-12-23: Q2 (milestone owners, D-1de1).

| # | Question | Why it matters | Decide by |
|---|---|---|---|
| Q3 | Is the 70 / 10 / 20 chronological split final? | Validation size affects thresholds; train size affects DeepLog | Before plan Stage 5 |
| Q4 | Are the default detector threshold (99th percentile of validation scores) and the ρ grid final? | They fix the operating points of every result | After validation score distributions are seen in M1 |
| Q5 | What values do Δp, Δr, ρ\*, k and Δ₄ take? | They turn H1, H2 and H4 into testable claims | After LLM-only and detector-only on BGL, before any cascade run (M4, D-3500) |
| Q8 | How large is the HDFS sample of gate-1 flagged sessions that the LLM verifies? | Sets the cost of RQ1 and RQ2 on HDFS | After LLM-only on BGL (M4) |
| Q10 | Is the 95% agreement threshold (R8) right? | It triggers a fallback | 2026-12-28 (M2) |
| Q12 | Is LogPrompt run under our protocol, or only reported with its protocol noted? | Adds the strongest published zero-shot LLM baseline | 2027-01-11 (M4) |
| Q13 | Does a systematic search find prior model cascades or LLM routing for log analysis or other tasks? | May change gap 1 in Section 7.4 from "not done" to "not done for log anomaly detection" | Before the thesis draft, 2027-01-25 |
| Q14 | Which framework runs the demo (Streamlit or another)? | Affects the demo build in M6 | 2027-01-18 |
| Q15 | When one anomalous verdict covers several new templates, which become FLAGGED? Proposed: only those with a line in the cited evidence; the others are not updated (Section 3.5, step 7) | Decides how fast benign templates are blocked by a neighbour's failure | Before the registry is built (M4), at the latest 2027-01-05 |

## References

- Xu et al. (2009). Detecting Large-Scale System Problems by Mining Console Logs. SOSP.
- Du et al. (2017). DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning. CCS.
- Meng et al. (2019). LogAnomaly: Unsupervised Detection of Sequential and Quantitative Anomalies in Unstructured Logs. IJCAI.
- Zhang et al. (2019). Robust Log-Based Anomaly Detection on Unstable Log Data (LogRobust). ESEC/FSE.
- Le & Zhang (2021). Log-based Anomaly Detection Without Log Parsing (NeuralLog). ASE.
- Guo et al. (2021). LogBERT: Log Anomaly Detection via BERT. IJCNN.
- He et al. (2021). A Survey on Automated Log Analysis for Reliability Engineering. ACM Computing Surveys.
- Le & Zhang (2022). Log-based Anomaly Detection with Deep Learning: How Far Are We? ICSE.
- Liu et al. (2023). LogPrompt: Prompt Engineering Towards Zero-Shot and Interpretable Log Analysis. arXiv:2308.07610 (official version: ICSE 2024 Companion / ICPC 2024).
- Qi et al. (2023). LogGPT: Exploring ChatGPT for Log-Based Anomaly Detection. arXiv:2309.01189.
- Han, Yuan & Trabelsi (2023). LogGPT: Log Anomaly Detection via GPT. IEEE BigData. arXiv:2309.14482.
- Pan, Wong & Yuan (2023). RAGLog: Log Anomaly Detection using Retrieval Augmented Generation. arXiv:2311.05261.
- No et al. (2023). RAPID: Training-free Retrieval-based Log Anomaly Detection with PLM considering Token-level information. arXiv:2311.05160.
- Zhu et al. (2023). Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics. ISSRE.
- Jiang et al. (2024). A Large-scale Evaluation for Log Parsing Techniques: How Far are We? (Loghub-2.0). ISSTA.
- Guan et al. (2025). LogLLM: Log-based Anomaly Detection Using Large Language Models. arXiv:2411.08561.
- Zamanzadeh Darban et al. (2024). Deep Learning for Time Series Anomaly Detection: A Survey. ACM Computing Surveys.
- Li et al. (2025). A survey of deep learning for industrial visual anomaly detection. Artificial Intelligence Review.
- De la Cruz Cabello, Prince Sales & Machado (2025). AIOps for log anomaly detection in the era of LLMs: A systematic literature review. Intelligent Systems with Applications.

**Statistics (bootstrap, Section 4.2 and 4.4).**
- Efron (1979). Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics 7(1): 1–26. doi:10.1214/aos/1176344552.
- Efron & Tibshirani (1993). An Introduction to the Bootstrap. Chapman & Hall.
- Künsch (1989). The Jackknife and the Bootstrap for General Stationary Observations. The Annals of Statistics 17(3): 1217–1241. doi:10.1214/aos/1176347265.
- Liu & Singh (1992). Moving Blocks Jackknife and Bootstrap Capture Weak Dependence. In LePage & Billard (eds.), Exploring the Limits of Bootstrap, Wiley.
- Politis & Romano (1992). A Circular Block-Resampling Procedure for Stationary Data. In LePage & Billard (eds.), Exploring the Limits of Bootstrap, Wiley.
- Hall, Horowitz & Jing (1995). On Blocking Rules for the Bootstrap with Dependent Data. Biometrika 82(3): 561–574. doi:10.1093/biomet/82.3.561.
- Politis & White (2004). Automatic Block-Length Selection for the Dependent Bootstrap. Econometric Reviews 23(1): 53–70.
- Patton, Politis & White (2009). Correction to "Automatic Block-Length Selection for the Dependent Bootstrap". Econometric Reviews 28(4): 372–375. doi:10.1080/07474930802459016.
- Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP, pp. 388–395 (ACL Anthology W04-3250).

*Verified against the source PDF: Xu 2009, Du 2017 (Fig. 10 on BGL), Zhang 2019, Le & Zhang 2022, Liu 2023, Qi 2023, No 2023, Guan 2025, Han 2023, Zamanzadeh Darban 2024, Li 2025, De la Cruz Cabello 2025, Loghub. RAGLog checked on its arXiv page only. Meng 2019, Le & Zhang 2021, Guo 2021, He 2021 and Jiang 2024 are from memory or secondary sources; verify before submission. Myriad is cited through Li et al. (2025); read the primary source.*

*Statistics references, checked 2026-11-20 by web search (bibliographic records only, no full text read). Confirmed via Project Euclid / publisher / ACL Anthology records: Efron 1979, Künsch 1989, Hall, Horowitz & Jing 1995 (venue, volume, pages, DOI), Politis & White 2004 and Patton, Politis & White 2009, Koehn 2004. To check: (a) Politis & Romano 1992 and Liu & Singh 1992 are attributed to the LePage & Billard volume by secondary sources and memory; the search confirmed the book (Wiley, 1992, ISBN 9780471536314) but not the chapter titles or pages; (b) the n^(1/3) claim for Hall et al. 1995 comes from citing reviews and the R package `blocklength`, not the paper itself; (c) Efron & Tibshirani 1993 was not searched; (d) no log anomaly detection paper using a block bootstrap for F1/recall intervals was found; nearby uses: blockwise bootstrap for ASR (arXiv:1912.09508) and paired bootstrap F1 intervals in time-series anomaly detection (arXiv:2608.24113). Claim "first in log anomaly detection" only after a systematic search.*