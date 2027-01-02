# Research Spec v0.4: Unsupervised Anomaly Detection in Large-Scale System Event Sequences

*Last updated: 2026-12-29. Sections 0–12 written.*

*v0.4.1 (2026-12-29, after the BGL test and Thunderbird labels were read): the claims are brought in line with the results of v0.4. The method, the data, the metrics and the wording of the four hypotheses are unchanged. Changed sections: 0, 1.4, 2 (outcomes added), 6.2.1, 6.5, 7.3, 7.4, 9.1, 9.3.*

*v0.4 (2026-12-28, after the pilot and before any test label is joined with an LLM verdict; D-14b6, D-8295, D-7b43, D-87b3): gate 2 asks the LLM once per new template instead of once per window, with three answer classes, and a template is flagged only when a second, independent source agrees: the severity the log itself records, or a second LLM where the log records none. The severity rule becomes a required baseline. Labels inside the training period may be used to choose the question and the rule. Thunderbird returns as a second dataset for gate 2. The LLMs run locally from pinned files. The v0.3 cascade stays unchanged as a comparison row; text about it is marked "v0.3". LogPipe and DA-MLAD have been read in full. Changed sections: 1.4, 2, 3.5–3.7, 4, 5, 6, 7, 8, 9, 10, 12, References.*

*v0.3.6 (2026-12-25, before the pilot and any cascade run): an uncertain verdict counts once per normalized window (D-3d01); the 70 / 10 / 20 split is final, which closes Q3 (D-b90a); the 95% agreement threshold is dropped, which closes Q10 (D-0d1d); the counts of the contamination check are split by group (D-3258); the call-time estimate uses the smoke-test latency; wording brought in line with earlier decisions. Changed sections: 3.1, 3.5, 6.2, 6.3, 9.1, 9.3, 10.1, 12.*

*v0.3.5 (2026-12-25, before the pilot and any cascade run): changes after a review of the spec. One table explains every symbol and metric (end of Section 2). H1 is stated in specificity and recall (D-6dfb). RQ1 asks what the LLM adds over rules that need no LLM, and the main gap is the confirmation of stored verdicts (D-64a7); keyword and filter baselines and a stricter minimum bar (D-53d4); three cited anomalous verdicts to flag a template, which closes Q15 (D-b2fe); known templates that Drain widens count as new (D-d13b); RQ2 varies the registry policy, not ρ (D-b3bb); the pilot moves to the validation period (D-55cc), whose labels also fix the hypothesis thresholds (D-dd63); intervals by day on BGL (D-76fa); three LLM runs (D-205e); the LLM stays on HDFS, on every filtered session, which closes Q8 (D-102f); cost in calls and tokens (D-d589); A2′ is required (D-c7a2); a trivial explainer baseline (D-8f35). Numbers marked "exploratory" come from a review script (`spec_attack_checks.py`, not in the repository), not from a logged run, and are replaced by logged runs before they enter the thesis. Changed sections: 1.2, 1.4, 2–7, 8.1–8.4, 9–12, References.*

*v0.3.4 (2026-12-23, before the pilot): sample and R7 limit of the contamination check, set before its first call (D-06dd, D-8b3f), and its result (D-1054). Changed sections: 4.4, 9.1, 9.3.*

*v0.3.3 (2026-12-23, before any LLM verdict): the verifier is called through OpenRouter, pinned to DeepInfra (D-b744); an answer without content is a format error (D-afe2). Changed section: 6.3.*

*v0.3.2 (2026-12-23, before any LLM verdict): how the K3 interval is computed and when the pilot is unclear (D-1aa8), how thinking is turned off (D-c479), Q2 dropped (D-1de1), definition of a real problem in the prompt (D-9f93). Changed sections: 4.4, 6.3, 10.2, 12.*

*v0.3.1 (2026-12-22, before any LLM verdict): provider and fallback provider (D-1e64), three kinds of LLM failure (D-f18d), cache contents (D-21ca), one neutral prompt (D-280c), smoke test on 150 windows (D-5c2b), pilot on 300 windows (D-77c2), new K3 rule (D-5d8a). Changed sections: 3.5, 4.4, 4.6, 6.3, 9.1, 9.3, 10.1, 10.2, 12.*

*v0.3 (2026-12-22): two-gate cascade with a template registry (D-e443, D-f17c, D-8083), "uncertain" verdict (D-6591), hosted open-weight LLM (D-0d09), scope and schedule cut to the end of January 2027 (D-086d, D-6367). Changed sections: 1.4, 2, 3, 4, 6, 8, 9, 10, 11, 12. v0.2: 2026-11-10.*

## 0. Summary

Systems that store an LLM's answer per log template let one wrong answer decide many later windows. This work asks a frozen open-weight LLM once per new template and compares ways to confirm the answer that need no label at run time. On the BGL test split, the LLM confirmed by the severity in the log reaches F1 0.972, against 0.585 for the LLM alone. Most of this comes from the severity: that rule alone reaches 0.949, and the LLM adds +0.023 [+0.008, +0.044]. Where the log has no severity (Thunderbird), confirmation by a second LLM reaches 0.002 and 0.237 on two slices and is not better than the first model's own confidence. The result depends on the model, needs more LLM calls than the window-level cascade of v0.3, and rests on one log with a severity field. Labels are still used once, to remove anomalous windows from the training history, which decides which templates count as new. Without that filter (A2′), F1 on BGL test falls to 0.877, and the LLM adds nothing over the severity rule (−0.000 [−0.018, +0.022]).

## 1. Problem and motivation

Automated log anomaly detection faces a trade-off: lightweight models are fast but semantically blind, while LLMs read log semantics but are too expensive to process the full log stream and, used alone, raise too many false alarms. This work exploits the complementarity between the two.

### 1.1 Context

Large-scale software systems (cloud platforms, distributed systems, microservices) produce millions to billions of log lines per day. Logs are the main record of how a system actually behaves at runtime. Detecting anomalies in logs early shortens the time to detect and recover from incidents (MTTD, MTTR) and reduces the cost of service disruptions [to cite: He et al., 2021].

### 1.2 Current practice and why it falls short

In practice, log monitoring relies on rules, keywords and alert thresholds, deployed through tools such as the ELK Stack or Splunk. This is insufficient for four reasons:

1. **Volume:** log volume far exceeds what operators can inspect manually.
2. **Anomalies without error keywords:** many incidents show up only as an abnormal order or count of events, while each individual log line looks normal [Xu et al., 2009]. Conversely, words such as "error" or "exception" also appear in normal logs, so keyword rules raise false alarms. Section 4.3 measures a keyword rule rather than assuming that it is weak.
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

Existing LLM approaches either prompt an LLM on every log (LogPrompt, LogGPT), fine-tune it with labels (LogLLM), or replace generation with retrieval of similar normal logs (RAPID) [Liu et al., 2023; Qi et al., 2023; Guan et al., 2025; No et al., 2023]. Newer systems already put a cheap first stage in front of an LLM (KRONE, CoLA, CoorLog), and some reuse the LLM's stored verdicts (KRONE, CoLA), so the cascade itself is not new (Section 7). Two questions stay open. First, how much does the LLM add over rules that need no LLM, such as novelty and keywords (RQ1)? Second, one stored verdict decides many later windows, so a wrong verdict on a frequent template does large damage; how well do confirmation rules contain the errors of a real LLM (RQ4)?

The Stage 7 baselines sharpen the gap (`docs/stage7_baselines.md`). On BGL under the chronological split, 51.6% of test windows contain a template never seen in training, and about 99% of the test anomalies fall in those windows. A detector that reads template ids gives all of them the same top score, so it cannot rank them (DeepLog's recall at a 10% flag rate is 0.192, the value of a random pick among those tied windows; a random pick over the whole test split would give 0.10), and the unseen-sequence rule beats it. The detector catches novelty but cannot tell a new benign message from a new failure; that judgement needs the meaning of the message. Version 0.3 therefore routes windows with new templates straight to the LLM and keeps the detector for sequence anomalies over known templates (Section 3.5).

**What the pilot changed (v0.4).** On the 902 new-template windows of the validation period, the window-level verifier called 896 anomalous (D-30a9): a 100-line window of BGL almost always holds a line that looks suspicious. Repeating the question does not repair this. Of the 87 templates that occur in at least 3 of those windows, 82 received the same verdict every time (exploratory), partly because nearly every verdict was "anomalous". Two further observations on the training period shaped v0.4. BGL records a severity on every line, which the loader discarded and which no baseline of v0.3 used; flagging new templates with severity FATAL or FAILURE, with no LLM, is a much stronger rule than keywords (Section 4.3). And one short question per template separates failures from handled problems better than one question per window. Version 0.4 therefore asks per template and confirms the answer with a second source: the severity where the log records one, a second LLM where it does not. Section 2 reports how far each helps.

## 2. Research questions and hypotheses

Every symbol and metric is explained in one table at the end of this section: what it is, what it shows, how it is computed and from what.

The work answers three questions: RQ1, RQ2 and RQ4. RQ1 is the central question and RQ4 carries the main gap (Section 7.4, D-64a7). RQ3 is dropped in v0.3 (D-086d) and kept below for reference only.

**Hypotheses of v0.4.** H1, H2 and H4 below were written for the v0.3 cascade and now describe the comparison row. The claims of the thesis are these four, fixed before any test label is joined with an LLM verdict. "Higher" always means that the 95% paired interval of the F1 difference is above 0 (days on BGL, Section 4.2).

| ID | RQ | Claim | Tested on |
|---|---|---|---|
| H1-T | RQ1 | The v0.4 method has a higher F1 than the keyword rule and than routing-only | BGL test |
| H1-S | RQ1 | The v0.4 method has a higher F1 than the severity rule, which needs no LLM | BGL test |
| H2-T | RQ2 | The v0.4 method has a higher F1 than the v0.3 cascade, with fewer LLM calls | BGL test |
| H4-T | RQ4 | Confirming a verdict with an independent source gives a higher F1 than asking the same model again: LLM with severity against LLM asked up to three times on BGL, two models against one model asked up to three times on Thunderbird | BGL test, Thunderbird |

H1-S is the hardest and the most informative: on the validation period the difference is +0.009, with an interval of [−0.005, +0.034] (Section 4.3), so it may well fail on test. If it fails, the thesis reports that on BGL the recorded severity already does most of the work and that the LLM matters mainly where no severity exists. No claim is dropped or reworded after the test labels are read.

**Outcome (added 2026-12-29).** The table and the paragraph above stand as they were fixed before the test. Numbers and runs are in Section 4.3.

| ID | F1 difference of v0.4 [95%, by day] | Outcome |
|---|---|---|
| H1-T | − routing-only +0.692 [+0.377, +0.847]; − keyword +0.361 [+0.233, +0.480] | Holds |
| H1-S | − severity +0.023 [+0.008, +0.044] | Holds, by a small margin |
| H2-T | − v0.3 cascade +0.472, but 663 LLM calls against 187 to 247 | **Fails** on the number of calls |
| H4-T | − same model again: BGL +0.301 [+0.156, +0.421]; Thunderbird, first 10M lines, −0.016 [−0.062, −0.001] | Holds on BGL, **fails on Thunderbird** |

**What the paper claims.** On BGL, most of the advantage comes from a field the log already carries. The severity rule alone reaches F1 0.949 on test; the LLM confirmed by severity reaches 0.972, and the LLM alone 0.585. Where the log records no severity, a second LLM is not a reliable substitute: it beats asking the same model again on one of two Thunderbird slices, the one added after the first result was known (D-48c6), and it beats the first model's own confidence on neither. The gain of the LLM over the severity rule holds only when labels filter the training history (A2). Without that filter (A2′) it is −0.056 [−0.120, −0.007] on the training folds, −0.138 [−0.191, −0.090] on validation and −0.000 [−0.018, +0.022] on test (Section 4.3).

The thresholds Δc, Δr, k and Δ₄ in the v0.3 hypotheses are fixed on the validation period, after the pilot and before LLM-only runs on the test split, and recorded in the decision log (D-dd63). They cannot wait for LLM-only on test: the cascade is replayed from LLM-only's cached responses, so from that moment its result can be computed, and a threshold set later would not be a prediction.

Notation: ρ is the target flag rate of gate 1, the lightweight detector, which selects the top-ρ% of known-template windows by anomaly score (Section 3.5). The main setting is ρ = 1%, the default threshold of Section 4.4 (D-b3bb). Windows routed to gate 2 because they contain an unsettled new template always reach the LLM, so the share of windows sent to the LLM is the gate-1 share plus the gate-2 share; both are reported. At the same ρ, detector-only labels every flagged window anomalous; LLM-only sends every window to the LLM, equivalent to ρ = 100%.

K, A and U are the numbers of normal, anomalous and uncertain verdicts that settle a new template (Section 3.5).

What a system adds over routing-only is measured on the windows that routing-only flags. **Spec_flag** is the specificity on those windows: the share of the normal ones that the system labels normal, which is the share of routing-only's false positives it clears. **Rec_flag** is the recall on those windows: the share of the anomalous ones that the system still labels anomalous, so 1 − Rec_flag is the share of routing-only's true positives it loses. **J** = Spec_flag + Rec_flag − 1 is Youden's index [Youden, 1950], that is, the share of false positives cleared minus the share of true positives lost. A system that answers at random, or always the same, has J = 0 on average.

Datasets: BGL (main), Thunderbird (gate 2 without a severity field, v0.4) and HDFS (gate 1).

### RQ1: Effectiveness of LLM verification

How much does LLM verification add over rules that need no LLM (novelty, keywords, the lightweight model), and over the LLM alone?

- **H1:** On the windows that routing-only flags, the cascade reaches a specificity of at least Δc (Spec_flag ≥ Δc) and loses at most Δr of the recall (1 − Rec_flag ≤ Δr), and its F1 on the whole test split is higher than that of the keyword baseline (Section 4.3).
- **Why specificity, not precision points (D-6dfb):** precision depends on the verifier and also on how common anomalies are. Specificity and recall are each taken inside one class, so they do not depend on it. The thresholds are set on the validation period, where 70% of the new-template windows are anomalous, and applied to the test split, where 16% are (exploratory). The table below is arithmetic for one assumed verifier, not a measurement: the window counts are real, the 80% and the 5% are made up. The verifier is the same in both columns, but the gain in precision is not, so a threshold in precision points set on validation does not ask the same of the verifier on test.

  | Assumed verifier: clears 80% of the false positives, loses 5% of the true positives | Validation | Test |
  |---|---|---|
  | Flagged by routing-only: anomalous / normal | 627 / 275 | 805 / 4,136 |
  | Precision before | 69.5% | 16.3% |
  | Left after the verifier: anomalous / normal | 596 / 55 | 765 / 827 |
  | Precision after | 91.5% | 48.0% |
  | Gain in precision | +22.0 points | +31.7 points |
  | Spec_flag and Rec_flag | 80% and 95% | 80% and 95% |

- **Who uses these measures:** J goes back to Youden (1950). Le & Zhang (2022) report specificity for log anomaly detectors. Collot et al. (2026) recommend balanced accuracy, which is (J + 1) / 2, for choosing between LLM judges, because precision falls when positives are rare.
- **Limit:** a share hides how much is left. The assumed verifier still leaves 827 false alarms on test. Ali et al. (2025) argue for a related reason that the false-positive rate is a poor metric on imbalanced logs: the many normal sequences hide the false positives. Spec_flag counts only windows that are already flagged, so easy normal windows do not raise it, but it does not replace the counts. Precision, recall and F1 stay in every table, and the minimum bar (Section 4.6) uses F1.
- **Answered by:** a table of precision, recall, F1, specificity and MCC for the baselines of Section 4.3, LLM-only and the cascade, plus two counts for the LLM: stage-1 false positives correctly removed and true anomalies wrongly removed.
- **Cost note:** LLM-only runs on the full BGL test set (9,497 windows in our split). On HDFS, LLM-only is dropped in v0.3 (D-086d); the cascade's LLM verifies every gate-1 flagged session that the filter leaves (D-102f).

### RQ2: Accuracy–cost trade-off

As the registry policy varies, how do F1 and cost (LLM calls, tokens and latency per 1,000 windows) change?

- **H2:** The main policy (K = 3, A = 3, cited templates only) reaches an F1 at least that of LLM-only, at a cost at least k times lower. The policy is fixed in advance, so no operating point is picked on test results.
- **Why the policy and not ρ (D-b3bb):** on BGL gate 1 has nothing left to trade. With new templates routed to gate 2, at most 9 of the 805 test anomalies remain for gate 1 (`docs/stage7_baselines.md`), and none once widened templates also count as new (exploratory). The registry policy decides both how many calls are made and how many windows a wrong verdict reaches.
- **Cost (D-3500):** the number of LLM calls and input/output tokens after the template registry and the cache, against LLM-only with one call per window. On BGL most of the saving is expected from the registry, which settles most frequent templates after a few verdicts instead of verifying every window that holds them.
- **Measures (D-d589):** calls and tokens are the main cost figures, then latency; the price in USD is secondary and dated. LLM-only on the whole BGL test split costs an estimated 2–4 USD, so the price of the benchmark proves nothing. The cost argument is made at production volume, from the measured tokens per log line.
- **Answered by:** F1 and J against calls and tokens for each policy of the grid in Section 4.4 on BGL, with routing-only (no call) and LLM-only as the two ends. Curves over ρ are kept as a diagnostic.

### RQ3: Role of retrieved context (dropped in v0.3)

*Dropped for the January 2027 deadline (D-086d): the verifier runs zero-shot (k = 0). The text below is kept for reference and for future work; it is not part of the v0.3 evaluation.*

Does giving the LLM similar historical normal windows, retrieved from the training slice, make verification more accurate?

- **H3:** At the same ρ, adding retrieved context increases the cascade's F1 by at least Δ₃ points over zero-shot LLM verification.
- **Constraint:** retrieval draws only from the training slice, which is filtered exactly as the detector's training data; it never uses labels of retrieved windows. Retrieved examples are normal windows only, following evidence that normal examples help and anomalous ones hurt [Qi et al., 2023; No et al., 2023].
- **Answered by:** an ablation table of zero-shot versus retrieval-augmented verification, for 1, 3 and 5 retrieved windows.

### RQ4: Containing LLM errors under log evolution (main gap)

When logs evolve, the verdict on a new template is stored and reused for later windows. How well does the registry's confirmation rule keep the LLM's wrong verdicts from spreading?

- **H4:** On new-template windows, asking for three cited anomalous verdicts before a template is flagged (A = 3) gives a J at least Δ₄ higher than trusting the first one (A = 1).
- **Definition:** a window is "new-template" if N(S) is not empty (Section 3.5): it holds a template id absent from the training vocabulary, or a known template that Drain has widened since training (Drain `fit_on=stream`).
- **Setup:** chronological split on BGL, whose logs change naturally over time (51.6% of test windows hold a template id never seen in training). Only new-template windows are compared. A comparison of F1 between known-template and new-template windows is not used: anomalies are at most 0.2% of one group and 16% of the other, so the lightweight model's F1 is higher on new templates and "degradation" has the wrong sign. The injection complement of v0.2 (LogRobust-style perturbations) is dropped in v0.3 (D-086d).
- **Mechanism tested:** a template-id detector can only flag novelty; the cascade's LLM decides whether each new template is benign or a failure, and the template registry turns those decisions into an allowlist that adapts to the drift (Section 3.5). The errors are those of a real LLM, not simulated flips.
- **Answered by:** a table on new-template windows with the share of false positives cleared, the share of anomalies lost and J, for each registry policy and without a registry; plus registry statistics: templates per final state, templates wrongly allowed or wrongly flagged, the windows those states decided wrongly (evaluation only), and the uncertain rate.
- **Result (v0.3, secondary, for the appendix; run E-0aa8, 2026-12-29):** **H4 fails on BGL test.** A = 3 gives J 0.621 and A = 1 gives 0.619; the gain of 0.0015 is far below Δ₄ = 0.05, and its lower bound is 0. Confirmation does limit what stored states decide: 1,194 instead of 1,508 windows get a false alarm from a stored state. But the same LLM then judges those windows itself and flags nearly all of them, so only 6 more of the 4,136 normal windows are cleared, for 76 more calls. Without a registry J is 0.618: the errors come from the LLM's own answers, not from storing them. The keyword rule reaches J 0.749. No policy loses an anomalous window. All policies replay one LLM run (D-2dfb), and the test labels had been read before. Table: `results/tables/v03_registry.md`.

### Symbols and metrics

Fixed values are the main setting; they are set before any LLM verdict is compared with a test label.

| Name | What it is | What it shows | How it is computed | Computed from |
|---|---|---|---|---|
| **Cascade** | | | | |
| S | One sequence of log lines: a window of 100 lines on BGL, a session on HDFS | The unit that gets a label | Section 3.2 | The log stream |
| N(S) | The new templates in S (D-d13b) | Whether S goes to gate 2 | Template ids that are not in the training vocabulary, plus known templates whose text was not seen in training | Drain ids and texts; no labels |
| n(S) | S with its parameter values replaced by type tokens | Whether two windows say the same thing; a repeat gets the stored verdict back | Normalization (Section 3.5, step 5) | The text of S |
| ρ = 1% | Target flag rate of gate 1 (D-b3bb) | How many of the windows without a new template DeepLog may send to the LLM | The threshold is the 99th percentile of DeepLog's scores | Validation windows without a new template; no labels |
| K = 3 | Normal verdicts needed before a new template is ALLOWED | How much agreement it takes to stop checking a template | Normal verdicts on windows with different n(S) | LLM verdicts |
| A = 3 | Anomalous verdicts needed before a new template is FLAGGED (D-b2fe) | How well the registry is protected from a single false alarm | Anomalous verdicts that cite a line of the template, on windows with different n(S) | LLM verdicts and cited lines |
| U = 3 | Uncertain verdicts needed before a new template is ESCALATED, which means always flagged | When the LLM is asked no more about a template it cannot judge | Uncertain verdicts | LLM verdicts |
| **Version 0.4** | | | | |
| ℓ(e) | The first log line of a new template | The only text the LLM sees about e | The content of the line at which e first occurs, cut at 400 characters | The log stream |
| p_M(c, e) | Probability that model M gives class c ∈ {A, B, C} for e | How strongly M holds that e is a failure (A), a handled problem or detail (B), or routine (C) | Probability of the one-token answer, rescaled over the three classes | One LLM call |
| sev(e) | Severity the log records on ℓ(e) | A second opinion that does not come from the LLM | Read from the log header; undefined where the log has none | The log stream |
| Flagged template | A new template that both sources call a failure | One flagged template makes a window anomalous | Section 3.5.1 | p_M and sev |
| **Hypothesis thresholds (v0.3)** | | | | |
| Δc | Smallest Spec_flag that H1 accepts | The LLM clears enough false alarms | Set after the pilot, before LLM-only runs on test (D-dd63) | Pilot verdicts and labels of D_val⁺ |
| Δr | Largest loss of recall (1 − Rec_flag) that H1 accepts | The LLM does not throw away too many anomalies | Same | Same |
| k | Smallest cost ratio, LLM-only to cascade, that H2 accepts | The cascade is cheaper by a stated factor | Same | Pilot calls and tokens |
| Δ₄ | Smallest gain in J, A = 3 over A = 1, that H4 accepts | Confirmation contains LLM errors | Same | Pilot verdicts and labels of D_val⁺ |
| **Detection, on the whole test split** | | | | |
| TP, FP, FN, TN | Anomalous and flagged; normal and flagged; anomalous and missed; normal and passed | The counts behind every metric below | Counting | Predicted and true labels |
| Precision | Share of the flagged windows that are anomalous | How far an alert can be trusted. It depends on how common anomalies are | TP / (TP + FP) | Same |
| Recall | Share of the anomalous windows that are flagged | How many anomalies are caught | TP / (TP + FN) | Same |
| F1 | Harmonic mean of precision and recall | Whether the cascade passes the minimum bar (Section 4.6). It depends on how common anomalies are | 2TP / (2TP + FP + FN) | Same |
| Specificity | Share of the normal windows that are not flagged [Le & Zhang, 2022] | How many normal windows are left alone | TN / (TN + FP) | Same |
| MCC | Correlation between predicted and true labels | Whether a result is good on both classes at once | (TP·TN − FP·FN) / √((TP + FP)(TP + FN)(TN + FP)(TN + FN)) | Same |
| AU-PR | Area under the precision–recall curve | How well a detector ranks windows, whatever the threshold | Precision and recall at every threshold | Detector scores and true labels |
| **What the LLM adds, on the windows routing-only flags** | | | | |
| Spec_flag | Specificity on those windows, or the share of false positives cleared (D-6dfb) | How many false alarms the LLM removes | False positives of routing-only that the system labels normal / all false positives of routing-only | Predicted and true labels of the flagged windows |
| Rec_flag | Recall on those windows; 1 − Rec_flag is the share of true positives lost | How many real anomalies the LLM keeps | True positives of routing-only that the system labels anomalous / all true positives of routing-only | Same |
| J | Youden's index [Youden, 1950] | Whether the system tells benign windows from failures at all: 0 is no better than chance, 1 is perfect. Decides K3 and H4 | Spec_flag + Rec_flag − 1 | Same |
| Damage of wrong states | Windows mislabelled by a settled template, with no LLM call | How far a wrong stored verdict spreads (RQ4) | Counting | Registry states and true labels |
| **Explanation, BGL only** | | | | |
| Evidence precision | Share of the cited lines that are anomalous | Whether the LLM points at the right lines | Averaged over the windows the LLM labels anomalous | Cited lines and line labels |
| Hit@k | Share of true positives with an anomalous line among the first k cited | Whether the first lines cited are useful to a reader | k = 1 and 3 | Same |
| **Cost** | | | | |
| LLM calls and tokens | Work given to the LLM, per 1,000 windows (D-d589) | What the registry and cache save against LLM-only | Counting; a repeated window costs no call | The call log |
| Latency | Time per verified window | Whether the verifier could keep up with a log stream | Median and 95th percentile | The call log |
| **How sure a number is** | | | | |
| 95% interval | The range a metric would take on other days like the ones in the split | Narrow: the result holds from day to day. Wide: it rests on few days. The width says nothing about how good the system is | Draw the days again at random with repeats, recompute the metric, do this 1,000 times and keep the middle 95% [Efron & Tibshirani, 1993; Field & Welsh, 2007] | Whole calendar days on BGL (D-76fa), blocks of sessions on HDFS |
| Paired interval | The same range for a difference between two systems | A beats B only if the whole interval of F1(A) − F1(B) is above 0 | Both systems are recomputed on the same drawn days [Koehn, 2004] | Same |
| Mean ± std | Average and spread of 3 replicates | How much detector training and the LLM together move the result | Replicate i uses detector seed i and LLM run i (D-205e) | 3 trained detectors and 3 LLM runs |
| Agreement between runs | Share of windows that get the same label in the 3 LLM runs | Whether the LLM is stable at temperature 0 | Counting | The 3 LLM runs |

### Scope notes

- Hallucination, in the sense of wrong label decisions, is measured in RQ1 (false positives and false negatives introduced by the LLM).
- Explanation quality is measured quantitatively as a secondary metric: on BGL, which has per-line labels, HitRate@k checks whether the lines the LLM cites as evidence are truly anomalous. It is also shown qualitatively in the demo.
- New templates, not sequence order, decide most of BGL (Stage 7 baselines, risk R6). BGL therefore tests the registry and the LLM, and HDFS is the dataset that tests the lightweight model together with the LLM (D-102f).

## 3. Problem definition

Given a time-ordered log stream, the task is to label each sequence of log lines as normal or anomalous, and to justify each anomalous label with evidence lines. The method reads no anomaly label on the test stream. Labels are used once before training under assumption A2, and on the validation period to decide go or no-go and to fix the hypothesis thresholds (A3, Section 3.6).

### 3.1 Input

- A log stream L = (l₁, …, lₙ), ordered by time. Each line lᵢ = (tᵢ, cᵢ) has a timestamp tᵢ and a content string cᵢ: the message without timestamp and header fields, with parameter values kept.
- A log parser (Drain) maps each content string to a template id eᵢ ∈ E ∪ {UNK}, where E is the set of templates seen in training and UNK marks a template absent from it. Under `fit_on=stream` Drain still gives every new template its own id (`E<n>`), fixed when first seen (D-2982); the detector's vocabulary maps all of them to the single token `<UNK>`, while the template registry (Section 3.5) keys on the Drain id, or on the pair (Drain id, text) for a widened template (D-d13b).
- Ground truth, used for evaluation, for keeping the training data normal (Section 4), and on the BGL validation period for K3 and the hypothesis thresholds (D-dd63): a per-line label yᵢ ∈ {0, 1} where the dataset provides one (BGL, Thunderbird), or a per-session label otherwise (HDFS).

### 3.2 Sequences

Lines are grouped into sequences S, the unit that receives a label.

| Grouping | Datasets | Definition |
|---|---|---|
| Session | HDFS | All lines sharing a `block_id`, in time order |
| Fixed window | BGL, Thunderbird | 100 consecutive lines, non-overlapping (step 100); an incomplete last window is dropped |

A sequence is anomalous if it contains at least one anomalous line: y(S) = maxᵢ∈S yᵢ. For HDFS, y(S) is the session label. The 100-line window matches the setting of Le & Zhang (2022) and Guan et al. (2025), so results can be placed next to their published tables.

### 3.3 Splits

Sequences are ordered by their start time (first line for windows, first line of the session for HDFS) and split chronologically into train D_tr, validation D_val and test D_te, with D_te the last 20%. No sequence crosses a split boundary. HDFS is additionally run with a random split, only to compare against published numbers. D_val⁺ is the validation period with its anomalous sequences kept. Only the pilot and the hypothesis thresholds read it (A3); detectors and detection thresholds read D_val.

### 3.4 Output

For every test sequence S:

- a label ŷ(S) ∈ {0, 1};
- for every sequence the LLM labels anomalous, a short reason r(S) and a set of evidence lines Ev(S) ⊆ S;
- for every sequence the LLM saw, its verdict (normal, anomalous or uncertain) and the route that led it there (Section 3.5).

### 3.5 The cascade, formally

#### 3.5.1 Version 0.4: one question per template (proposed method)

The two gates, Drain, the definition of N(S) and gate 1 are those of v0.3 (Section 3.5.2). Gate 2 changes. Windows are processed in start-time order.

1. **Ask once.** When a new template e first occurs, its first line ℓ(e) is shown to the LLM, alone, and the LLM answers with one letter: **A**, a fault that stopped or broke something; **B**, a problem that the system corrected, is handling or merely counts, or a detail line of a dump; **C**, routine status, progress or configuration, or a mistake in a user's own job. The answer is read as three probabilities p_M(A, e), p_M(B, e), p_M(C, e) and stored. No later occurrence of e causes a call. A widened template is keyed by (Drain id, text), as in v0.3.
2. **Confirm with an independent source.**
   - *The log records a severity (BGL).* e is flagged if A has the largest probability **and** sev(e) ∈ {FATAL, FAILURE}.
   - *The log records none (Thunderbird, HDFS).* The probabilities of two different LLMs are averaged, and e is flagged if A has the largest average.

   Otherwise e is cleared. Ties go to A, so that a tie never hides a failure.
3. **Label the window.** S is anomalous if N(S) holds at least one flagged template. Otherwise the events of cleared templates are deleted, as events of ALLOWED templates are in v0.3 (D-c442), and gate 1 decides with steps 4 to 6 and 8 of Section 3.5.2.
4. **No answer.** If the three letters receive no probability at all, the call is a format error: e is flagged and counted as such.

**Causality.** The answer for e uses only ℓ(e), a line of the window that is being labelled, and models that never see the rest of the log. Labels of later windows, later lines and later counts are never used.

**Severity stays outside the prompt.** Shown the severity, the LLM largely repeats it, and the two sources stop being independent: F1 over the training folds fell from 0.953 to at most 0.903 (exploratory).

Reference systems of v0.4, all on the same N(S): **routing-only** (every new template is flagged), **keyword** and **severity** rules (Section 4.3), **LLM alone** (step 2 without the second source), **own confidence** (e is flagged only if p_M(A, e) ≥ 0.7, the threshold of DA-MLAD), **same model again** (the LLM is asked about up to three lines of e that differ in content, in order of occurrence, and the probabilities of the answers available so far are averaged), and the **v0.3 cascade** below.

#### 3.5.2 Version 0.3: verdicts per window (comparison row)

Version 0.3 uses two gates (D-e443). Let V be the set of templates in the training vocabulary, and T(e) the set of texts that a template e ∈ V had on the lines of D_tr.

**New templates (D-d13b).** N(S) is the set of new templates in S. It holds the Drain ids in S that are not in V, and the pair (e, text) for every line whose template e is in V but whose template text at that moment is not in T(e). The second case is a *widened* template: Drain has merged a message with a new word into e and turned that word into a wildcard. On BGL, "failed: Permission denied" in train and "failed: Input/output error" in test end up under one id this way, and a check on ids alone would call the second message known. Widening is tracked for templates of V only; a template the registry already holds keeps one row.

1. **Template registry.** Every new template e has a state R(e) ∈ {NEW, PENDING, ALLOWED, FLAGGED, ESCALATED} and three counters: normal, anomalous and uncertain verdicts. The registry starts empty at the start of the test split; a template enters as NEW at its first occurrence. It is keyed by the Drain id, or by the pair (Drain id, text) for a widened template, never by the vocabulary id.
2. **Routing (D-8083).** Test windows are processed in start-time order.
   - If any e ∈ N(S) is FLAGGED or ESCALATED, S is flagged: ŷ(S) = 1, with no LLM call.
   - Otherwise, if any e ∈ N(S) is NEW or PENDING, S goes to **gate 2**: the verifier decides the whole window.
   - Otherwise (N(S) is empty, or every e ∈ N(S) is ALLOWED), S goes to **gate 1**.
3. **Gate 1: detector.** A lightweight model f, trained on D_tr, scores the event sequence of S with every ALLOWED event deleted: s(S) = f(S without ALLOWED events) (D-c442). A window left empty gets s(S) = 0 and is not flagged. An ALLOWED widened template keeps its id in V, so its events are not deleted.
4. **Gate-1 flagging (D-700e).** For a target flag rate ρ, the threshold τ_ρ is the (1 − ρ) quantile of s over the D_val windows with N(S) = ∅, so val is routed the same way as test. The main setting is ρ = 1% (D-b3bb). A sequence is flagged if s(S) > τ_ρ, or s(S) ≥ τ_ρ when that comparison gives the D_val flag rate nearer ρ (an equal distance keeps the strict one); this tie rule is the same for every method and threshold policy (D-f7a6). POT is used only when its fit is valid (at least `min_excesses` excesses and non-zero variance); otherwise the run falls back to `val_percentile` and records that. The threshold and the comparison use scores only, never labels; the flag rate actually reached on D_val and on D_te, and the share of test windows routed to gate 2, are reported.
5. **Filter and cache.** Let n(S) be S with parameter values replaced by type tokens. A gate-1 flagged sequence whose n(S) equals a normalized training sequence is labeled normal without calling the LLM. Verdicts are cached: for gate 1 under the key n(S); for gate 2 under (e, n(S)) while e is NEW or PENDING (D-f17c).
6. **Verifier.** A frozen LLM g reads the content of S, zero-shot (retrieval is dropped in v0.3), and returns (v, r, Ev) with verdict v ∈ {normal, anomalous, uncertain} (D-6591). A network or HTTP error is retried and is not a verdict. An output that still has the wrong format after one reminder gives no verdict: S is flagged with `format_error = true` (D-f18d).
7. **Registry update (gate 2 only, D-f17c).** After a verdict on S, for each e ∈ N(S) that is NEW or PENDING:
   - normal: the normal counter of e rises by one, unless this n(S) was already counted for e; e becomes PENDING, and ALLOWED once the counter reaches K;
   - anomalous, and e has a line in Ev(S): the anomalous counter of e rises by one, unless this n(S) was already counted for e; e becomes PENDING, and FLAGGED once the counter reaches A (D-b2fe);
   - anomalous, and e has no line in Ev(S): e is not updated;
   - uncertain: the uncertain counter of e rises by one, unless this n(S) was already counted for e (D-3d01); e becomes PENDING, and ESCALATED once the counter reaches U;
   - format error: no counter of e changes and its state stays as it was (D-f18d).

   K = 3, A = 3 and U = 3. The counter that reaches its limit first settles the template. An uncertain verdict counts toward neither K nor A. A verdict changes the routing of later windows only (D-12a4).
8. **Decision.**
   - Routed flagged (step 2): ŷ(S) = 1.
   - Gate 1, not flagged: ŷ(S) = 0.
   - Gate 1 flagged, or gate 2: ŷ(S) = 0 if v = normal, otherwise ŷ(S) = 1. An uncertain window, and one with a format error, is therefore flagged.

**Causality (D-12a4).** The registry is replayed over the test stream in time order: no verdict is used for a window that starts before the verdict's window. LLM calls may run in parallel across templates, as long as each template's windows are verified in time order. Settled templates are not re-checked. When a policy is replayed on D_val⁺, the registry starts empty at the start of the validation period; nothing it learns there is carried into the test split.

Reference systems at the same ρ:

- **Detector-only** labels every flagged sequence anomalous: ŷ(S) = 1 if s(S) > τ_ρ, with no routing (the Stage 7 rows, kept unchanged, D-3500).
- **Detector + filter** is detector-only followed by the exact-match filter of step 5, with no LLM. It separates what the filter adds from what the LLM adds (D-53d4).
- **Routing-only** applies steps 2–5 with no LLM: every window that would reach the LLM is flagged, which includes every new-template window. It separates what the LLM adds from the routing and the filter.
- **No registry** sends every new-template window to the verifier and uses that verdict for that window only; the cache on n(S) stays on.
- **LLM-only** sends every sequence to the verifier, equivalent to ρ = 100%.

### 3.6 Assumptions

- **A1 (time order):** training data precede validation data, which precede test data.
- **A2 (normal-only training, main setting):** anomalous sequences are removed from D_tr and D_val. This is the standard assumption of DeepLog, LogBERT and RAPID, often called semi-supervised: removing them uses labels once, before training, as an operator would by curating a clean period of logs.
- **A2′ (unfiltered training, ablation):** D_tr and D_val keep their anomalous sequences. Results under A2′ test whether the method still works when no labels are used at all. For gate 2 it means that a template is known if it occurs in any window of the history, not only in a normal one. The ablation is run for gate 2 of v0.4 only (D-f188).
- **A3 (label use, D-dd63):** apart from the filtering in A2, test labels are used only for evaluation, with one exception: if the pilot is unclear, J on the test split decides go or no-go (Section 4.4). Validation labels (D_val⁺) are used for two things, both before LLM-only runs on the test split: the go/no-go of the pilot (Section 4.4) and the hypothesis thresholds (Section 4.6). Labels are never used to fit a detector, to set a detection threshold or to choose which windows the LLM sees. **Added in v0.4:** labels inside D_tr may be used to choose the wording of the question, its unit (window or template) and the confirmation rule. Class B was written after the errors of the pilot on D_val⁺ had been seen, so the validation period is no longer fresh evidence for v0.4; only the BGL test split and Thunderbird are.
- **A4 (LLM):** the LLM is open-weight, frozen (no fine-tuning) and queried at temperature 0. In v0.4 it runs locally from weight files pinned by checksum (Section 6.3). In v0.3 it runs on a hosted inference provider; the weights are public and pinned, so the runs can be repeated, and a deployment can serve the same weights locally (D-0d09). It sees only sequence content.
- **A5 (parser):** Drain runs online over the stream in time order (`fit_on=stream`); each line's template id is fixed when the line is processed, so later lines cannot change earlier ids.

### 3.7 Terminology

In the title, "unsupervised" means that no anomaly label trains the detector, sets a detection threshold or reaches the LLM. A2 still uses labels once, to filter the training and validation data, and the literature usually calls that setting semi-supervised; v0.4 also uses labels of the training period once, offline, to choose the question and the rule (A3); under A2 the history of gate 2 must be filtered with labels on every new log, and only under A2′ is nothing labelled needed to run it. This work reports results under both A2 and A2′ and uses that distinction explicitly when comparing with other methods.

## 4. Evaluation

Every system is evaluated on the same chronological test split (Section 3.3), with label-free thresholds (Section 3.5), and judged against a minimum bar fixed now and hypothesis thresholds fixed on the validation period.

### 4.1 Datasets and splits

| Dataset | Grouping | Split | Role |
|---|---|---|---|
| BGL | 100-line windows | Chronological, test = last 20% (≈ 9,427 windows, ≈ 817 anomalous) | Main benchmark; per-line labels for HitRate |
| HDFS | Session (`block_id`) | Chronological by session start; random split as a second run | Comparison with the literature; known to be near saturation |
| Thunderbird, first 10M lines | 100-line windows | Rolling folds over the whole slice (below); chronological 70/10/20 as a second table | Gate 2 where the log records no severity; nothing is chosen on it |
| Thunderbird, lines 160M–170M | 100-line windows | Same rolling folds; chronological 70/10/20 as a second table | The slice of the reference papers, added after the result on the first slice (D-48c6) |

Dataset statistics and known issues are in Section 5.

**Rolling folds.** A chronological test split of Thunderbird holds few independent failures (in the slice of the reference papers only 29 anomalous windows, Section 5.2), too few to compare two systems. Gate 2 trains nothing, so it can be scored on more of the log. The windows are cut into 10 consecutive parts of equal size. Parts 1 to 3 are history only. For each later part i, the known templates are those of the normal windows in parts 1 to i − 1, and part i is labelled as in Section 3.5.1. The 7 scored parts are pooled into one table, with counts per part. This is the protocol under which the question and the rule were chosen on the BGL training period, where it is design evidence. On Thunderbird it is clean evidence, under one condition: the prompt, the models, the rule and the keyword list are frozen before a Thunderbird label is read, and they do not change afterwards. DeepLog is trained and scored on the 70/10/20 split only.

### 4.2 Metrics

**Detection (every system).**
- Counts TP, FP, FN, TN, always reported next to percentages.
- Precision, recall, F1, specificity (TN / (TN + FP)) and MCC.
- AU-PR for systems that output a continuous score (detectors).
- Bootstrap 95% confidence intervals for F1, recall and J (1,000 resamples, fixed seed, percentile interval [Efron & Tibshirani, 1993]). Adjacent test sequences are correlated (anomalies and new templates come in bursts), so an iid bootstrap [Efron, 1979] would give intervals that are too narrow, and groups of sequences are resampled instead.
- **BGL: whole calendar days are resampled** (D-76fa), a cluster bootstrap [Field & Welsh, 2007]. The test split covers 61 days. One burst of E1315 and E1316 fills 2,687 consecutive windows; blocks of 22 windows, the earlier rule, cut it into about 120 pieces that count as independent. For routing-only (F1 0.28) the interval is [0.23, 0.33] with blocks of 22 windows and about [0.13, 0.61] by day (exploratory). Interval columns already in the Stage 7 tables stay and are marked as block intervals; intervals by day are added next to them.
  - Why the day and not another unit: a resampled unit should hold a whole incident. On test, none of the 78 runs of at least 10 windows in a row with the same N(S) crosses midnight. On the validation period the interval of routing-only's F1 widens from [0.75, 0.88] with blocks of 17 windows (the earlier rule) to [0.68, 0.92] by hour and [0.64, 0.94] by day, and hardly more by week, [0.62, 0.95] (exploratory). The price is fewer units (61 days on test, of very unequal size), so a real but small difference may not be confirmed.
- **HDFS**, whose log covers less than two days, keeps the circular block bootstrap over the chronological test order [Politis & Romano, 1992], a variant of the moving block bootstrap [Künsch, 1989; Liu & Singh, 1992]. Block length is L = ⌈n^(1/3)⌉: the n^(1/3) rate is the optimal order for variance estimation [Hall, Horowitz & Jing, 1995], but the constant 1 is our convention, not taken from the literature; data-driven selection [Politis & White, 2004; Patton, Politis & White, 2009] is the alternative if L is questioned. L is reported with every interval (decision D-b6c5).
- **Sensitivity to single templates:** F1 and J on BGL are also reported after leaving out, one at a time, the five largest groups of windows with the same N(S). The groups are chosen by size, without labels. A result that changes sign when one group is left out rests on one template and is reported as such.

**Stage 1 (gate 1 and routing).**
- Realized gate-1 flag rate on the test set, and the share of test windows routed to gate 2 or flagged by the registry.
- Recall at flag rate 10% and 20%: the share of anomalous sequences the detector would send to the LLM.
- Number of windows routed to gate 2 only because of a widened template (D-d13b).
- Number of windows that deleting ALLOWED events left empty or shorter (D-c442).

**Stage 2 (verifier), computed on the sequences the LLM sees.**
- False positives removed: count of stage-1 false positives that the LLM labels normal, and their share (Spec_flag). A stage-1 false positive is a normal window that routing-only flags, and a stage-1 true positive is an anomalous one.
- True positives lost: count of stage-1 true positives that the LLM labels normal, and their share (1 − Rec_flag).
- J = Spec_flag + Rec_flag − 1: the first share minus the second (Section 2).
- Verdict shares: normal, anomalous and uncertain; and, at evaluation only, the anomaly rate inside each verdict group (D-6591).
- Format-error rate: share of LLM outputs that cannot be parsed into the required JSON after one retry.

**Template registry (BGL).**
- Templates per final state (ALLOWED, FLAGGED, ESCALATED, still NEW or PENDING).
- Templates wrongly allowed: ALLOWED templates whose windows contain at least one anomalous line; computed at evaluation only (D-12a4).
- Templates wrongly flagged: FLAGGED templates that have no anomalous line; computed at evaluation only.
- Damage of wrong states: windows whose label came from a settled state, with no call, and is wrong. This is the quantity the confirmation rule is meant to keep small (RQ4).
- LLM calls spent per template, and verdicts that updated no counter (format errors, anomalous verdicts that cite no new template).

**Templates (v0.4).**
- Next to every window-level F1: how many new templates each system flagged, and how many of them hold an anomalous line (evaluation only). A few templates fill most windows, so the two views can disagree.
- Damage of wrong answers: windows mislabelled through each wrongly judged template, in decreasing order, and the share caused by the five worst.
- Shares of A, B and C, and format errors.
- F1 per calendar month of the test split, with counts, to show whether a method degrades as the log drifts.

**Explanation (BGL, which has per-line labels).**
- Evidence precision: the share of cited evidence lines that are truly anomalous, averaged over sequences the LLM labels anomalous.
- Hit@k: the share of true-positive sequences in which at least one of the first k cited lines is anomalous (k = 1, 3).
- Both are reported next to a trivial explainer that needs no LLM: cite the first k new-template lines for Hit@k, and all new-template lines for evidence precision (D-8f35). On BGL it already reaches a Hit@1 of about 0.60 and an evidence precision of about 0.61 (exploratory), so the LLM's figures mean little without it.

**Cost (D-3500, D-d589).** Calls and tokens are the main figures because they do not depend on the provider or the hardware. The same weights served locally would need the same calls and tokens; only latency and price would change.
- LLM calls per 1,000 test sequences, with and without the registry and cache, against LLM-only (one call per window).
- Input and output tokens per 1,000 test sequences.
- Latency per verified sequence (median and 95th percentile) and end-to-end wall-clock time per 1,000 sequences, with the inference provider, model precision and date stated (D-0d09).
- Input tokens per log line, and from it the tokens per day at 1 billion lines per day, to show what LLM-only and the cascade would need at production volume.
- Price in USD as a secondary figure, with provider and date.
- Detector training time.

**Robustness (RQ4).**
- On new-template windows: share of false positives cleared, share of true positives lost and J, for each registry policy and without a registry.
- The registry metrics above. Injection rates are dropped in v0.3.

Point-adjusted F1 is not used: it lets random scores outperform real detectors [Zamanzadeh Darban et al., 2024].

### 4.3 Baselines

| Group | Method | Source | Purpose |
|---|---|---|---|
| Trivial | Always-anomaly | Run | Shows what "flag everything" scores |
| Trivial | Unseen-sequence (anomalous if the template sequence never occurs in training) | Run | Shows how much of a benchmark is solved by novelty alone |
| Rule without an LLM | Keyword on a new template: anomalous if a line of a new template (Section 3.5) contains, in any case, error, fail, fatal, exception, panic, abort or terminated (D-53d4) | Run | The rule an operator would write first; shows what the LLM adds over reading for error words |
| Rule without an LLM | Severity on a new template: anomalous if a new template first occurs with severity FATAL or FAILURE (v0.4) | Run, BGL only | The strongest rule we know that needs no LLM; H1-S tests the method against it |
| Gate-2 control (v0.4) | LLM alone; own confidence of at least 0.7; same model again; two models; each with and without severity (Section 3.5.1) | Run | Separates the LLM, repetition, a second model and the severity |
| Comparison (v0.4) | v0.3 cascade | Run (replay) | Window-level verdicts with three confirmations |
| Normal-only detectors | PCA [Xu et al., 2009] | Run | Classical baseline |
| Normal-only detectors | DeepLog [Du et al., 2017] | Run | Stage-1 detector on its own (detector-only): the same model, score and threshold as stage 1 of the cascade |
| LLM-only | Our verifier at ρ = 100% | Run | Upper end of the cost curve |
| LLM-only | LogPrompt [Liu et al., 2023] | Run under our protocol, if time allows | Published zero-shot LLM method |
| Training-free retrieval | RAPID [No et al., 2023] | Reported (BGL F1 0.548 [Guan et al., 2025]), or run with a label-free threshold | Strongest method without anomaly labels |
| Supervised (reference) | LogRobust, NeuralLog, LogLLM | Reported [Guan et al., 2025] | Upper bound when labels are available |
| Stage-2 control | Routing-only: steps 2–5 of Section 3.5 with every window that would reach the LLM flagged | Run | Separates what the LLM adds from the routing and the filter |
| Stage-2 control | Detector + filter: detector-only followed by the exact-match filter, no LLM (D-53d4) | Run | On HDFS the filter alone lifts DeepLog's F1 from 0.625 to about 0.844 (exploratory, on template ids); without this row the gain would be credited to the LLM |
| Stage-2 control | No registry: one verdict per new-template window (Section 3.5) | Run (replay) | Separates the LLM's own errors from errors spread by the registry |
| Stage-2 control | ~~Retrieval-only verifier~~ | Dropped with RQ3 (D-086d) | – |
| Stage-2 control | Random flagging: the LLM verifies a random ρ% of gate-1 windows instead of the top-ρ% by score | Run on BGL (replay), at ρ = 10% and 20% | Shows whether the detector's ranking matters |
| Stage-1 control | Cascade with PCA as stage 1 | Run if time allows | Shows the cascade is not tied to DeepLog |

The keyword list was written from general knowledge and is fixed as above; it is not tuned. Exploratory F1 on BGL, on template text: 0.607 on test and 0.812 on the validation period, against 0.280 and 0.820 for routing-only. The rule is not stable: it beats routing-only clearly in one period and is slightly behind it in the other, and adding words such as "warn" and "critical" lowers its test F1 to about 0.30. A variant that skips lines with "corrected" or "correctable" reaches 0.800 on test, but it was found after reading the smoke-test errors; if it is reported, it is marked post hoc.

**Results behind v0.4 (design evidence, not test evidence).** F1 of gate 2 alone, logged runs of 2026-12-28: E-f6a3 (folds), E-3463 (validation), E-b31d and E-51bc (Llama rows; E-6055 repeats E-51bc on a clean git tree with equal results). They replace the exploratory table. No test label was read.

| System | 7 folds inside the BGL training period, pooled | False alarms / misses, folds | BGL validation period | False alarms / misses, validation |
|---|---|---|---|---|
| Routing-only | 0.372 | 2277 / 16 | 0.820 | 275 / 1 |
| Keyword | 0.746 | 354 / 71 | 0.844 | 207 / 18 |
| Severity | 0.907 | 106 / 31 | 0.962 | 49 / 1 |
| Qwen alone | 0.690 | 553 / 38 | 0.944 | 65 / 8 |
| Qwen, own confidence of at least 0.7 | 0.695 | 492 / 63 | 0.919 | 56 / 46 |
| Qwen, same model again | 0.689 | 553 / 40 | 0.950 | 56 / 9 |
| **Qwen with severity (v0.4 on BGL)** | **0.958** | 19 / 39 | **0.970** | 30 / 8 |
| Llama alone | 0.651 | 14 / 353 | 0.807 | 9 / 197 |
| Llama with severity | 0.659 | 2 / 353 | 0.807 | 9 / 197 |
| Two models, no severity (v0.4 without a severity field) | 0.868 | 106 / 81 | 0.936 | 53 / 29 |
| Two models with severity | 0.929 | 7 / 86 | 0.961 | 18 / 31 |

Paired differences in F1, 95% intervals by day:

| Difference | 7 folds | Validation |
|---|---|---|
| v0.4 − keyword | +0.211 [+0.087, +0.362] | +0.126 [−0.000, +0.312] |
| v0.4 − severity | +0.051 [+0.010, +0.118] | +0.009 [−0.005, +0.034] |
| v0.4 − same model again | +0.269 [+0.061, +0.460] | +0.020 [−0.005, +0.065] |
| Two models − Qwen alone | +0.178 [+0.002, +0.345] | −0.008 [−0.034, +0.009] |
| Two models − same model again | +0.179 [+0.004, +0.346] | −0.014 [−0.041, +0.005] |
| Two models − keyword | +0.122 [+0.036, +0.226] | +0.092 [−0.022, +0.268] |

What the runs say, and what they do not:

- **Asking the same model again repairs nothing on the folds** (0.689 against 0.690), and its own confidence repairs little (0.695). An independent source repairs most of the damage there. On validation Qwen alone already makes few mistakes, so confirming has little room to help: severity adds a little, averaging with Llama lowers F1 slightly (neither interval excludes 0).
- **One wrong stored answer can cost more than all others together.** On the folds a single template, an ASSERT line of idoproxydb, causes 202 of Qwen's 553 false alarms.
- **The two models fail in opposite directions**: Qwen by false alarms, Llama by misses. The result depends on the model, and averaging was tried only after both had been seen.
- **The answer depends on which line of a template is asked.** The exploratory scripts asked about the first line in the whole log, the logged runs about the first line in the scored period, as in operation. On validation two of the 466 templates changed their answer (E617, E34). That alone moves 11 windows and lowers F1 from the exploratory 0.976 to 0.970.
- **Answers near a tie depend on how the server evaluates the prompt.** llama-server reuses tokens of the previous request, which moved probabilities by up to 0.03. A first set of runs (E-fca0, E-0a4e) let it. The runs above start every request from one saved state, so an answer no longer depends on the order of the questions (40 lines in two orders: equal on both models). The change was made for speed and repeatability, after both sets of labels had been read. The v0.4 row on BGL did not move; the two-model row went from 0.877 to 0.868 on the folds and from 0.944 to 0.936 on validation. Differences of 0.01 between rows with Llama therefore mean little.
- Both periods served the design (Section 3.6), so only the test split and Thunderbird can confirm these numbers.

**Thunderbird, first 10M lines (test evidence, read once).** Run E-67f8, 2026-12-28, after the freeze of D-222a. Rolling folds, 70,000 scored windows on 18 days, 31,278 of them anomalous. The log records no severity, so the v0.4 row is "two models"; this was fixed before a label was read.

| System | Precision | Recall | F1 | False alarms / misses | New templates: faulty caught of 23 / false alarms of 6,490 |
|---|---|---|---|---|---|
| Routing-only | 0.139 | 0.028 | 0.047 | 5453 / 30399 | 23 / 6490 |
| Keyword | 0.183 | 0.007 | 0.013 | 978 / 31059 | – |
| Qwen alone | 0.146 | 0.010 | 0.018 | 1761 / 30976 | 23 / 101 |
| Qwen, own confidence of at least 0.7 | 0.225 | 0.008 | 0.015 | 814 / 31042 | 23 / 58 |
| Qwen, same model again | 0.146 | 0.010 | 0.018 | 1761 / 30976 | – |
| **Two models (v0.4 without a severity field)** | 0.184 | 0.001 | **0.002** | 142 / 31246 | 16 / 51 |

Two models − same model again: −0.016 [−0.062, −0.001]; two models − keyword: −0.011 [−0.046, −0.000] (95%, by day). **H4-T fails on this slice, and v0.4 is the worst row.**

- **Almost every miss has one cause, and it is a weakness of the method.** One template, an InfiniBand error (E870, "failed, return code = -254 (Fatal error (Local Catastrophic Error))"), holds 353,659 of the 353,794 alert lines. The same template also occurs on 59 lines labelled normal, 5 of them in normal windows, the first before the first alert. By the definition of Section 3.5.1 it is then known, so gate 2 never asks about it: 30,395 of the 30,399 misses of routing-only hold such a line. A failure whose template was seen once in a normal window is invisible to gate 2, whatever the LLM would say.
- **Per template, the LLM reads well and the second model hurts.** Qwen alone catches all 23 new faulty templates with 101 false alarms among 6,490. Averaging with Llama halves the false alarms and loses 7 of the 23. Its own confidence gives nearly the same number of false alarms (58) and loses none. The claim that a second model beats the model's own confidence is not supported here.
- **Post hoc, not evidence:** without the windows that hold an E870 alert, 38,760 windows remain, of which 38 are anomalous. F1 is then 0.012 for routing-only, 0.054 for keywords, 0.037 for Qwen alone, 0.077 for its own confidence and 0.218 for two models. The best row becomes the worst and the worst becomes the best, which shows how much each result rests on a few templates (risk R18).
- **This is not the slice of the reference papers.** Up to this run the spec called the papers' slice "the first 10M lines". The first 10M lines hold 353,794 alert lines, not the 4,937 that Guan et al. (2025) report. Their code reads lines 160,000,000 to 170,000,000, and our count of alert lines in that block is 4,937. This was found after the result above was known. The numbers above therefore stay in the paper whatever another slice shows.

**Thunderbird, lines 160M–170M: fixed before any result on it (D-48c6).** The same frozen parts and the same folds are run once on the slice of the reference papers. The v0.4 row is again "two models", and the same paired differences are read. Both slices are reported side by side. H4-T stays failed on Thunderbird whatever this slice shows, because the slice was chosen after the first result was known; it only says whether the failure depends on the slice. Known beforehand: the number of alert lines (4,937) and the window counts published for it.

**Result on lines 160M–170M** (run E-8c4a, 2026-12-28, labels read once). 70,000 scored windows on 8 days, 539 of them anomalous.

| System | Precision | Recall | F1 [95%, by day] | False alarms / misses | New templates: faulty caught of 20 / false alarms of 3,547 |
|---|---|---|---|---|---|
| Routing-only | 0.024 | 1.000 | 0.046 [0.012, 0.227] | 22331 / 0 | 20 / 3547 |
| Keyword | 0.047 | 0.974 | 0.089 [0.013, 0.686] | 10709 / 14 | – |
| Qwen alone | 0.063 | 0.980 | 0.118 [0.022, 0.534] | 7886 / 11 | 15 / 310 |
| Qwen, own confidence of at least 0.7 | 0.222 | 0.980 | **0.361** [0.118, 0.826] | 1855 / 11 | 14 / 151 |
| Qwen, same model again | 0.041 | 0.980 | 0.078 [0.013, 0.534] | 12412 / 11 | – |
| Two models (v0.4 without a severity field) | 0.137 | 0.874 | 0.237 [0.050, 0.779] | 2958 / 68 | 13 / 159 |

Two models − same model again: +0.159 [+0.034, +0.334]; − Qwen alone: +0.119 [+0.022, +0.335]; − keyword: +0.148 [−0.037, +0.266]; − own confidence: −0.124 [−0.491, +0.256].

- **The failure of the first slice depends on the slice.** Here gate 2 sees every anomalous window (routing-only misses none), and two models beat the same model again with an interval above 0. As fixed beforehand, H4-T still counts as failed on Thunderbird; the two slices disagree.
- **A second model is not better than the first model's own confidence, on either slice.** Per template the two rules are nearly equal here (13 / 159 against 14 / 151), and on the first slice own confidence is better (23 / 58 against 16 / 51). Own confidence needs one LLM instead of two. The claim for logs without a severity must therefore be limited to "better than asking the same model again on one of two slices".
- **Precision is low because a few flagged templates return in many windows.** One InfiniBand message (E2755) causes 1,836 of the 2,958 false-alarm windows of two models, and "rpc.statd startup failed" 528. Several of these lines read as real faults ("Failed to bring port to ACTIVE", "mount to NFS server 'panfs1' failed: server is down") that the administrators did not label as alerts. This is an observation after the labels were read, not a correction of the numbers.
- **The intervals are wide:** 8 days and 20 faulty templates (risk R18).

**Table H, second part: the 70/10/20 split of Thunderbird** (runs E-310a and E-4005, 2026-12-29). Same frozen prompt, models, rules and metrics (D-222a). Known templates come from the normal windows of the first 70%, the last 20% (20,000 windows) is scored. The scored windows are part of the folds above, so their labels had been read before: this is a second view of the same evidence, not new evidence, and the outcome of H4-T does not change. DeepLog and PCA are left out (Section 8.4, item 0).

| System | First 10M lines: P / R | F1 [95%, by day] | False alarms / misses | Templates: caught of 7 / false alarms of 894 | Lines 160M–170M: P / R | F1 [95%, by day] | False alarms / misses | Templates: caught of 5 / false alarms of 1,587 |
|---|---|---|---|---|---|---|---|---|
| Routing-only | 0.124 / 0.561 | 0.203 [0.044, 0.341] | 5169 / 572 | 7 / 894 | 0.002 / 1.000 | 0.004 [0.000, 0.008] | 15179 / 0 | 5 / 1587 |
| Keyword | 0.194 / 0.154 | 0.172 [0.023, 0.278] | 829 / 1102 | – | 0.086 / 0.966 | 0.159 [0.000, 0.247] | 296 / 1 | – |
| Qwen alone | 0.221 / 0.220 | 0.220 [0.033, 0.332] | 1007 / 1016 | 7 / 63 | 0.030 / 0.966 | 0.058 [0.000, 0.164] | 909 / 1 | 4 / 70 |
| Qwen, own confidence of at least 0.7 | 0.212 / 0.168 | 0.187 [0.026, 0.299] | 816 / 1083 | 7 / 35 | 0.064 / 0.966 | 0.120 [0.000, 0.210] | 408 / 1 | 4 / 39 |
| Qwen, same model again | 0.221 / 0.220 | 0.220 [0.033, 0.332] | 1007 / 1016 | – | 0.032 / 0.966 | 0.062 [0.000, 0.232] | 841 / 1 | – |
| Two models (v0.4 without a severity field) | 0.112 / 0.015 | 0.026 [0.014, 0.057] | 150 / 1283 | 5 / 33 | 0.065 / 0.966 | 0.122 [0.000, 0.207] | 402 / 1 | 4 / 41 |

1,302 of the 20,000 windows are anomalous on the first 10M lines (10 days), 29 on lines 160M–170M (3 days).

| Difference in F1 [95%, by day] | First 10M lines | Lines 160M–170M |
|---|---|---|
| Two models − keyword | −0.146 [−0.256, −0.003] | −0.037 [−0.042, 0.000] |
| Two models − Qwen alone | −0.195 [−0.308, −0.011] | +0.064 [0.000, +0.068] |
| Two models − same model again | −0.195 [−0.308, −0.011] | +0.060 [−0.025, +0.060] |
| Two models − own confidence | −0.162 [−0.275, −0.005] | +0.002 [−0.006, +0.002] |

- **The split agrees with the folds on the first slice:** two models is the worst row, and its four differences above are all below 0 with their intervals. Qwen alone catches all 7 new faulty templates and still misses 1,016 windows, so the anomalous lines of all those windows belong to templates that already count as known, the same weakness as on the folds.
- **On lines 160M–170M the split cannot rank the systems:** 29 anomalous windows on 3 days. No interval excludes 0, and an advantage over the same model again, which the folds showed, is not shown here. The keyword rule has the highest F1 of all rows.
- **Run conditions:** lines 160M–170M were first scored by E-f04b, whose tree was recorded as not clean, because E-310a had just added its index line to `experiments/runs.jsonl`. E-4005 repeats it from a clean tree at the user's request, with every LLM answer from the cache: the answers and predictions are byte-identical and all metrics are equal. A first start of the 10M run was stopped before anything was scored.

**BGL test, fixed before the labels are opened (D-ad4d).** All systems of table G are scored in one run (`scripts/compare_gates.py`) from predictions stored without test labels; those of v0.4 are committed in `results/bgl_test_v04/`.

- The v0.4 row is `llm_severity`: Qwen's first answer confirmed by FATAL or FAILURE. It is gate 2 alone, as in the tables above. Gate 1 is not run behind it, because known-template windows hold at most 9 of the 805 anomalous test windows, and none once widened templates count as new (Section 2). Windows without a new template are therefore labelled normal, which can only cost recall.
- Routing-only is the row of Section 3.5.1: a window is flagged if it holds a new template. The routing-only of v0.3 also flags what gate 1 flags (16 to 77 more windows, by seed); it is a separate row, `routing_gate1`. A first scoring run (E-2074) stopped on this difference in its input check, before any label was read.
- "Higher" means: the mean F1 difference is above 0 and the lower bound of the 95% interval by day is above 0 for every detector seed. H1-T needs this against routing-only and keyword, the minimum bar also against detector-only, always-anomalous and unseen-sequence, H1-S against severity, H2-T against the v0.3 cascade together with fewer LLM calls, and H4-T against the same model again.
- The v0.3 row uses LLM run 1 with detector seeds 0, 1 and 2 (D-2dfb).

**Result on BGL test** (table G, run E-3e7d, 2026-12-28; full numbers in `results/bgl_test_v04/table_g.json`). The labels were read by two runs: E-3e7d scored every system, and E-3645, minutes later, gave the counts per template and the list of wrong templates, which table G does not hold. Both used the same stored predictions (identical files) and frozen code; nothing changed between them, and the window rows of v0.4 are equal. 9,497 windows on 61 days, 805 of them anomalous.

| System | Precision | Recall | F1 [95%, by day] | False alarms / misses | New templates: faulty caught of 31 / false alarms of 632 |
|---|---|---|---|---|---|
| Routing-only | 0.163 | 1.000 | 0.280 [0.129, 0.598] | 4136 / 0 | 31 / 632 |
| Keyword | 0.441 | 0.995 | 0.611 [0.484, 0.745] | 1016 / 4 | – |
| Severity | 0.904 | 0.999 | 0.949 [0.917, 0.971] | 85 / 1 | 31 / 594 |
| Qwen alone | 0.414 | 0.998 | 0.585 [0.482, 0.703] | 1135 / 2 | 30 / 52 |
| Qwen, own confidence of at least 0.7 | 0.587 | 0.980 | 0.734 [0.629, 0.854] | 555 / 16 | 28 / 31 |
| Qwen, same model again | 0.506 | 0.998 | 0.671 [0.548, 0.820] | 784 / 2 | – |
| Two models, no severity | 0.623 | 0.922 | 0.743 [0.597, 0.912] | 450 / 63 | 27 / 27 |
| **Qwen with severity (v0.4)** | 0.949 | 0.996 | **0.972** [0.952, 0.986] | 43 / 3 | 30 / 41 |
| Two models with severity | 0.956 | 0.922 | 0.939 [0.898, 0.970] | 34 / 63 | 27 / 24 |
| v0.3 cascade, 3 seeds | 0.334 | 1.000 | 0.500 ± 0.005 | 1609 / 0 | – |
| LLM-only, v0.3 prompt | 0.179 | 1.000 | 0.303 [0.209, 0.416] | 3700 / 0 | – |
| Detector-only (DeepLog) | 0.000 | 0.000 | 0.000 | 0 / 805 | – |
| Unseen sequence | 0.137 | 0.991 | 0.241 [0.118, 0.489] | 5025 / 7 | – |
| Always anomalous | 0.085 | 1.000 | 0.156 [0.087, 0.309] | 8692 / 0 | – |

| Claim | F1 difference of v0.4 [95%, by day] | Outcome |
|---|---|---|
| H1-T | − routing-only +0.692 [+0.377, +0.847]; − keyword +0.361 [+0.233, +0.480] | Holds |
| Minimum bar | also − unseen sequence +0.731, − always anomalous +0.816, − detector-only +0.972, every lower bound above 0.48 | Holds |
| H1-S | − severity +0.023 [+0.008, +0.044] | Holds, by a small margin |
| H2-T | − v0.3 cascade +0.472, lowest bound of the three seeds +0.365; LLM calls 663 against 197, 247 and 187 | **Fails**: higher F1, but more calls |
| H4-T, BGL part | − same model again +0.301 [+0.156, +0.421] | Holds on BGL, failed on Thunderbird |

- **Most of the result comes from the severity.** Severity alone reaches 0.949. The LLM removes 42 of its 85 false-alarm windows and adds 2 misses. Per template the difference is much larger: severity flags 594 harmless new templates, v0.4 flags 41. In windows it shows little, because the harmless templates of a crash dump mostly appear next to a labelled failure.
- **Without severity the second LLM is not worth its cost.** Two models − own confidence: +0.009 [−0.176, +0.173]; two models − same model again: +0.072 [−0.004, +0.176]. This agrees with both Thunderbird slices.
- **H2-T fails on the call count.** A call of v0.4 shows one line and returns one letter, a call of v0.3 shows a window of 100 lines, but the claim counts calls and is not reworded.
- **What is left:** the largest false alarms are register and exception lines of dumps logged as FATAL (17 windows each, overlapping). The largest miss is E34, "floating point instr. enabled.....1", one of the two templates whose answer already changed on validation with the line asked.
- BGL test is now used. A method changed after this point cannot take it as fresh evidence (D-ad4d).

**Why the LLM is wrong (error analysis; Section 9.2, item 3).** A decision is wrong if Qwen's first answer alone, without the severity, disagrees with the label of a new template. The full table with the folds and validation is `results/tables/bgl_llm_errors.md` (runs E-5069, E-4ce5, E-cfff, 2026-12-29). The test labels were read a third time for it, with the user's yes; answers, predictions and metrics equal those of E-3645, no LLM was called, and the labelled lines are stored so that the demo needs no further read. On test:

| Cause | False alarms / misses, templates | Cleared by severity | Windows | Example |
|---|---|---|---|---|
| Line of a dump | 22 / 1 | 0 | 26 | "uncorrectable error...0" |
| User's job or file | 4 / 0 | 3 | 329 | "ciod: Received signal 15, code=0" |
| Retried or corrected | 3 / 0 | 3 | 585 | "2 tree receiver 0 in re-synch state event(s) … detected" |
| Status report | 1 / 0 | 1 | 56 | "Node card status: no ALERTs are active. … PGOOD ERROR LATCH IS ACTIVE" |
| Reads as a fault, label says normal | 21 / 0 | 3 | 161 | "Temperature Over Limit on link card" |
| Other | 1 / 0 | 1 | 25 | "PrepareForService shutting down Node card" |
| All | 52 / 1 | 11 | 1136 | |

- **A few templates do most of the damage.** Four templates (E1029, E1087, E1328, E1148) touch 1,036 of the 1,135 false-alarm windows. The severity clears all four, which is why it helps so much in windows although it clears only 11 of 52 templates.
- **What is left in v0.4** is 43 false-alarm windows: 25 hold a dump line, 16 a line that reads as a fault, 2 a user's job. A dump prints error names with the value 0 and is logged as FATAL, so both sources are wrong together.
- **Part of the errors may lie in the labels.** 21 of the 52 false alarms on test, and 41 of 90 on the folds, state a failure in plain words. This is a reading, not a correction of the numbers.
- **Limits.** Causes and definitions were fixed on the folds and validation before the third read (commit 545cc4c), but Claude assigned them, with no second rater; one template has one cause, the first definition that fits. The analysis describes the errors and changes nothing in the method.

**Without the label filter of the history (A2′; Section 4.5).** Full table: `results/tables/v04_a2prime.md` (runs E-5772, E-b042, E-978f, 2026-12-29). The prediction, recall of at most about 0.22 on validation, was recorded before the runs (D-f188). The test labels were read a fourth time, together with the v0.3 policy table (D-5e81); the predictions had been stored before. This is an ablation, not fresh evidence.

| F1 [95%, by day] | 7 folds, A2 | A2′ | Validation, A2 | A2′ | Test, A2 | A2′ |
|---|---|---|---|---|---|---|
| Routing-only | 0.372 | 0.244 | 0.820 | 0.269 | 0.280 | 0.255 |
| Keyword | 0.746 | 0.462 | 0.844 | 0.066 | 0.611 | 0.542 |
| Severity | 0.907 | 0.647 | 0.962 | 0.304 | 0.949 | 0.877 |
| **Qwen with severity (v0.4)** | 0.958 [0.916, 0.988] | 0.591 [0.438, 0.713] | 0.970 [0.951, 0.984] | 0.166 [0.096, 0.264] | 0.972 [0.952, 0.986] | 0.877 [0.822, 0.919] |

- **The loss is in recall.** A failure that already occurred in the history is known, so gate 2 never asks about it. Of the anomalous windows, 285 of 696 on the folds, 489 of 628 on validation and 84 of 805 on test hold no new template at all.
- **The gain of the LLM over the severity disappears.** v0.4 − severity is −0.056 [−0.120, −0.007] on the folds, −0.138 [−0.191, −0.090] on validation and −0.000 [−0.018, +0.022] on test. The severity rule also flags harmless FATAL templates that share a window with a known failure; the LLM clears them and loses the window. On validation v0.4 misses none of the 8 faulty new templates, so all 61 anomalous windows that only the severity rule catches are found this way.
- **v0.4 still beats routing-only and keywords on test**, by +0.622 [+0.328, +0.774] and +0.335 [+0.216, +0.448]. On validation it is below routing-only.
- The size of the loss depends on how many failures of the scored period had occurred before, so it differs between periods. H1-T, H1-S and H4-T are judged under A2 and do not change.

Rules for reported numbers:
- They are used only where the protocol matches: BGL with chronological 100-line windows. Published HDFS numbers use a random split and are compared only with our random-split run.
- They are marked "reported" in every table, with their source, and never averaged with our runs.
- A note states when the published number set its threshold with test labels. LogADEmpirical, the code behind Le & Zhang (2022), picks DeepLog's g by F1 on the test set (`find_best_threshold`), so its HDFS F1 of 0.908 is a label-tuned upper bound.

### 4.4 Protocol details

- **v0.4, order of work.** (1) The prompt, the model files, the rules, the keyword list and the code are frozen and committed. (2) The LLM answers for all new templates of BGL (validation and test) and Thunderbird are produced and stored; no label is read. (3) Labels are joined once per dataset, for every system of the table at the same time. The BGL test labels are opened only with the user's explicit yes (D-2dfb). A bug found after step 3 may be fixed, but both numbers are then reported.
- **v0.4, repeated runs.** With pinned files on one machine the answers are deterministic, so v0.4 needs no repeated LLM runs; a sample of 50 templates is asked twice to check this. Gate 1 keeps its 3 seeds.
- **Reproduction check.** Our DeepLog is checked once against the published HDFS number under the reference protocol: random split, top-g rule, g chosen by test F1 over g = 2…10, as LogADEmpirical does. It passes if F1 is within ±0.05 of 0.908 [Le & Zhang, 2022, Table 4]. Because g reads test labels, this number is a diagnostic: it appears only in an appendix, never in a results table (D-0a1b).
- **Thresholds.** Detector-only is reported at the default threshold (99th percentile of validation scores, ρ = 1%) and across the ρ grid. No detection threshold reads validation or test labels. The cascade uses ρ = 1% in every main table.
- **Gate-1 diagnostics (D-8206).** Before the cascade: DeepLog with `window_score=count_outside_topg` (Section 6.1) as an added row, and detector-only P, R and F1 on BGL over the val flag-rate targets 1, 2, 3, 5 and 10%, which shows the jump from 0% to at least 51.6% of test windows flagged. Diagnostic rows only.
- **ρ grid.** 1, 2, 5, 10, 15, 20, 30, 50 and 100%, applied to gate 1. Diagnostic only (D-b3bb).
- **Registry policy grid (D-b3bb).** K ∈ {1, 3, 5} × A ∈ {1, 3, 5} with cited templates only; the main policy with every open template updated instead of the cited ones; and no registry. U = 3 throughout. On BGL every policy is replayed from LLM-only's cached responses, so the grid needs no new call. The main policy is fixed now and does not change with the grid's results.
- **Retrieval.** Dropped in v0.3: k = 0 (zero-shot) only.
- **Seeds and LLM runs (D-205e).** Trained detectors run with 3 seeds; tables show mean ± std. On BGL the detector seed changes almost nothing in the cascade, while a few LLM verdicts can move the result, so the verifier runs 3 times at temperature 0 on every new-template test window. A run index in the parameters of the response cache keeps the runs apart. Replicate i of the cascade pairs detector seed i with LLM run i. The spread of the three replicates then holds both sources of variation; three detector seeds with a single LLM run would show almost no spread on BGL and look more stable than the method is. The index has no meaning of its own: any one-to-one pairing would do. LLM-only uses run 1, and so do the few known-template windows that gate 1 flags.
- **LLM runs of the v0.3 row on BGL test (D-2dfb).** Only LLM run 1 is used, with the 3 detector seeds. Its spread shows detector training alone, and the label agreement between LLM runs (R8) is not measured on test; the thesis says so.
- **HDFS (D-102f).** LLM-only on HDFS is dropped in v0.3 (D-086d). The cascade's LLM verifies every gate-1 flagged test session that the filter leaves, at ρ = 1%: about 2,300 sessions per detector seed, once each. It is compared with detector + filter, not with detector-only.
  - Prediction, written before the run: the LLM may well lose here. The filter already leaves an F1 of about 0.844 with all 1,680 anomalies kept. If the LLM clears half of the 622 remaining false positives, it must lose fewer than 227 anomalies to raise F1, and 463 of the 1,680 anomalies are sessions of at most 3 lines that look normal line by line (exploratory, seed 0). KRONE also reports that a zero-shot LLM misses more anomalies on HDFS. A loss is reported as a limit of zero-shot verification on sequence anomalies.
- **Smoke test (D-5c2b).** 150 windows of 100 lines from the first 100,000 lines of BGL: the 50 with the longest prompts and 100 random ones drawn with a fixed seed. No label is read in the test. More than 3 format errors in 150 triggers K2 (Section 10.2). After prompt v2 was frozen, the logged verdicts were compared with the labels of this training period (2026-12-24, exploratory): the LLM called all 43 anomalous windows anomalous, but also 15 of 79 normal windows among the random ones and 27 of 28 among the longest. Most of these errors are lines about corrected errors and alignment exceptions. The prompt was not changed.
- **Pilot (D-6367, D-55cc).** Before the cascade is built, the verifier runs on every new-template window of the BGL validation period D_val⁺: 902 windows, of which 627 are anomalous and 275 normal. There is no sampling. The prompt is frozen and logged before the run, and window labels are joined only after every verdict is written; the two counts above were read earlier, to check that the period holds enough anomalies.
  - Why not the test split: LLM verdicts are compared with test labels once, at the end. The earlier sample could also not be drawn as written: the 3 earliest windows of all 647 new test templates are only 211 distinct windows, not 300, and E1315 and E1316, which fill 52% of the test windows with a new template id, would have given 2 of them.
  - What the pilot cannot show: the validation period is not like the test split (70% against 16% anomalous among new-template windows), and it has no burst as large as that of E1315 and E1316.
- **Go/no-go (K3, D-5d8a, D-55cc).** The rule uses J only, against routing-only on the same windows. F1 is reported but does not decide, because it depends on the share of anomalies, which differs between the two periods.
  - Go: the lower bound of the 95% CI of J is above 0.
  - No-go: J ≤ 0. The negative-result path (Section 9.2) is followed.
  - Otherwise: LLM-only runs on the full BGL test split, after the hypothesis thresholds are fixed, and the same rule decides on its new-template windows. If the CI of J still contains 0 there, the result is no-go.

  The CI of J resamples calendar days (Section 4.2). J is also reported after leaving out each of the five largest groups of windows with the same N(S): one such group holds 147 of the 275 normal windows, so one kind of verdict can decide most of the false-positive share.

  The rule uses shares rather than counts because a rule on counts would pass an LLM that always answers "normal" wherever false positives outnumber true positives, as on the test split (4,101 and 796); such an LLM has J = 0.
- **Prompt freeze (D-6367).** Because the pilot's verdicts are compared with labels, the prompt may change after it only for output format.
- **Causal replay.** The registry is replayed in time order from an empty state at the start of the test split (Section 3.5, D-12a4). Gate 1, gate 2 and LLM-only share one prompt, so the cascade is replayed from LLM-only's cached responses instead of being run again. The reported cost still counts the calls the cascade would need (D-280c).
- **Data contamination.** For 200 lines per dataset, the LLM is given the first half of a line and asked to complete it; the exact-match rate is reported. The lines are drawn at random with a fixed seed from the distinct contents of at least 4 words, and split by words (D-06dd). R7 (Section 9.1) is triggered when at least 5% match among the lines whose second half holds a number that the first half does not show (D-8b3f); the rate over all lines is reported next to it. The result is in Section 9.3.
- **Comparing two systems.** A difference in F1 counts as real if the 95% paired bootstrap interval of the difference, computed on the same test sequences, excludes 0. The paired bootstrap follows Koehn (2004); here both systems are resampled with the same days (BGL) or blocks (HDFS) (Section 4.2).

### 4.5 Ablations

| Ablation | Values | Question | RQ |
|---|---|---|---|
| Unit (v0.4) | Window (v0.3 cascade) / template | Does a shorter, single question help? | RQ1, RQ2 |
| Classes (v0.4) | Two (failure or not) / three (A, B, C) | Does a class for handled problems help? Measured on the training folds and validation only | RQ1 |
| Confirmation (v0.4) | None / own confidence / same model again / second model / severity / second model and severity | Which source repairs which errors? | RQ4 |
| Place of the severity (v0.4) | Outside / inside the prompt | Do the two sources stay independent? Training folds only | RQ4 |
| Model (v0.4) | Qwen3.5-9B / Llama 3.1 8B / a larger model if time allows | How much does the result depend on the model? | RQ1 |
| Registry policy | Grid in 4.4: K, A, cited or every open template, no registry | How do F1, J and cost trade off, and how far do wrong verdicts spread? | RQ2, RQ4 |
| Flag rate ρ (diagnostic) | Grid in 4.4, gate 1 | Does the choice of ρ matter? | RQ2 |
| Widened templates | Counted as new (main) / treated as known (D-d13b) | How many windows and anomalies does Drain hide inside known templates? | RQ4 |
| ~~Retrieved context~~ | – | Dropped with RQ3 (D-086d) | – |
| Routing rule | Two-gate (Section 3.5) / OR rule: flag if gate 1 or gate 2 says anomalous (D-8083) | Does the simpler routing lose anomalies in known-template parts of new-template windows? | RQ1 |
| Gate-1 score | `min_prob` / `count_outside_topg` (D-8206) | Does a count score rank known-template windows better? | RQ1 |
| Cache | Off / on | How much LLM cost does it save, and does it change F1? | RQ2 |
| Uncertain verdict | Read as anomalous (main) / read as normal (sensitivity row, D-6591) | How much does the uncertain policy change F1? | RQ1 |
| Verifier input | Raw line / content / template | Do parameter values help the LLM? | RQ1 |
| Reasoning | Verdict only / reason before verdict | Does asking for a reason change decisions? | RQ1 |
| ~~LLM size~~ | – | Dropped in v0.3 (D-086d) | – |
| Parser | Drain `stream` / Drain `train` | How sensitive is stage 1 to how the parser is fitted? | RQ4 |
| Training data (required, D-c7a2) | A2 (filtered) / A2′ (unfiltered) | Does the method work with no labels at all? | All |
| Stage-1 changes to DeepLog | End-of-session target on / off × flag-rate threshold / top-g rule (g = 9) | How much do our changes to the original DeepLog matter? | RQ1 |
| Stage-2 controls | LLM / routing-only / detector + filter / random flagging (Section 4.3) | Does the gain come from the LLM, from the filter or from the detector's ranking? | RQ1 |

A2′ changes what "new" means, so it is run early (M4). Under A2, filtering by label also removes templates that occur only in anomalous training windows; when such a failure returns, it counts as new and goes to the LLM. With the unfiltered vocabulary the new-template windows of the validation period fall from 902 to 404 and the anomalous ones among them from 627 to 139; on test the windows fall only from 4,941 to 4,854 (exploratory; logged since as 404 and 4,854 windows, E-b042 and E-978f). A known failure can then be caught only by gate 1, which flags no BGL test window. The ablation covers gate 2 of v0.4 on BGL; DeepLog is not retrained and the v0.3 cascade is not run under A2′ (D-f188). Results are in Section 4.3.

### 4.6 Success criteria

**v0.4.** The minimum bar for the proposed method is H1-T (Section 2): on the BGL test split its F1 must exceed routing-only, keywords, the trivial baselines and detector-only, each with a paired interval above 0. H1-S, H2-T and H4-T are reported whatever they show and are not part of the bar. The rest of this section is the bar of the v0.3 cascade, kept for the comparison row.

**Minimum bar (fixed now, D-53d4).** On the BGL test split, with the main setting (ρ = 1%, K = 3, A = 3, U = 3, cited templates only), the cascade must beat each of these in F1, with a paired bootstrap interval of the difference above 0:
1. routing-only;
2. the keyword baseline;
3. the trivial baselines and detector-only.

The setting is fixed before any LLM verdict is compared with a test label; no "best" ρ or policy is picked on test. The earlier condition on counts (more false positives removed than true positives lost) is dropped: an LLM that always answers "normal" passes it. The earlier bar without routing-only and keywords is dropped because a verifier that calls windows anomalous at random passes it in most simulated runs (exploratory).

If the bar is not met, the result is reported as a negative finding with an analysis of why (Section 9).

**Hypothesis thresholds (fixed on the validation period, D-dd63).** Δc (Spec_flag), Δr (1 − Rec_flag), k and Δ₄ (J) in H1, H2 and H4 are set from the pilot's verdicts, replayed through the registry on D_val⁺, and from the baselines on the same windows. They are recorded in the decision log with the date, before LLM-only runs on the test split. Δp and ρ\* are dropped (D-6dfb, D-b3bb); Δ₃ is dropped with RQ3.

**Feasibility gate.** On 2027-01-04 the K3 rule in Section 4.4 is applied to the 902 pilot windows of the validation period (D-55cc). It is a separate check from the minimum bar: K3 asks whether the LLM separates benign from failing windows at all (J), and the bar asks whether the cascade is worth using on the test split.

### 4.7 Reporting

- Every table states the dataset, split, seeds and threshold method; LLM tables also state the model, inference provider, precision and run dates.
- Percentages are always shown next to counts.
- Existing rows are never replaced: the Stage 7 rows (DeepLog `min_prob`, BGL F1 0) stay, and every new score, routing or policy variant is an added row (D-3500). One exception: the diagnostic `count_outside_topg` row on BGL was replaced by the one from the retrained checkpoints (D-85ea).

**Results layout.** Each item is one table or figure in `results/`, per dataset unless noted:

| ID | Content | Protocol | Answers |
|---|---|---|---|
| A | Trivial baselines, keyword, PCA, DeepLog (= detector-only), detector + filter, routing-only, LLM-only, cascade; plus Spec_flag, Rec_flag and J with the counts behind them | Ours: chronological split, label-free threshold, 3 seeds | RQ1 |
| A-fig | v0.3 cascade, appendix (`results/figures/v03_f1_cost.svg`): F1 and J versus calls and input tokens for each registry policy on BGL, with routing-only and LLM-only as the two ends, and keyword as a rule without calls | Ours | RQ2 |
| B | Reported numbers next to our runs under the same protocol (HDFS: random split; BGL: chronological 80/20, 100-line windows) | Reference | Comparability |
| C | Stage-1 ablations and diagnostics: end-of-session target × decision rule, gate-1 score, flag-rate grid, parser, A2′ | Ours | RQ1, RQ4 |
| D | Stage-2 controls and LLM ablations (Section 4.5) | Ours | RQ1, RQ2 |
| ~~E~~ | Retrieved context: dropped with RQ3 | – | – |
| F | v0.3 cascade, appendix (`results/tables/v03_registry.md`): new-template windows on BGL with false alarms cleared, anomalies lost and J per registry policy; registry statistics; damage of wrong states | Ours | RQ4, H4 |
| App. | Reproduction check (Section 4.4) | Reference, g tuned on test labels | Implementation check |
| G | v0.4 on BGL: keyword, severity, LLM alone, same model again, two models, LLM with severity, v0.3 cascade; windows and templates | Ours | H1-T, H1-S, H2-T, H4-T |
| H | Thunderbird: the same rows without severity; rolling folds, then the 70/10/20 split | Ours, frozen from BGL | H4-T |

On BGL the reference protocol matches ours, so table B adds only the reported rows to table A.

## 5. Data

The experiments use three public Loghub datasets: BGL as the main benchmark, Thunderbird as a second log for gate 2, and HDFS for comparison with the literature and as the test of the lightweight model together with the LLM. All are known to have weaknesses, listed in 5.3, and the evaluation is designed around them. Thunderbird was dropped in v0.3 (D-086d) and returns in v0.4 because it records no severity, unlike BGL [Oliner & Stearley, 2007]: without it, every conclusion about the second source would hold for one log only.

### 5.1 Source and handling

- **Source:** Loghub [Zhu et al., 2023], downloaded from Zenodo record 8196385 with checksum verification.
- **Storage:** raw files stay in `data/raw/<dataset>/` and are never committed. Parsed and processed data are cached under a hash of the configuration that produced them, so every result can be traced to its exact preprocessing.
- **Development slice:** the first 100,000 lines of each dataset, used only to develop and test code. No reported result comes from it.

### 5.2 Dataset statistics

Figures below come from the cited papers. Our own counts are printed by the pipeline's `[data]` log section and replace these once Stage 3 and Stage 7 runs exist. The BGL column already uses ours (run `2026-12-03_bgl_prepare_seed0`, E-f3e8, see `docs/full_bgl_prepare.md`); the BGL line count and anomalous-line count match the paper.

| | HDFS_v1 | BGL | Thunderbird, first 10M lines (ours) | Thunderbird, lines 160M–170M (Guan et al.) |
|---|---|---|---|---|
| System | Hadoop file system, 203 EC2 nodes [Xu et al., 2009] | BlueGene/L supercomputer, LLNL | Thunderbird supercomputer, Sandia | same |
| Lines | 11,175,629 | 4,747,963 | 10,000,000 | 10,000,000 |
| Anomalous lines | – (labels per session) | 348,460 (7.34%) | 353,794 (3.54%) | 4,937 (0.049%); our count agrees |
| Label level | Session (`block_id`), from `anomaly_label.csv` | Line: first field `-` = normal, otherwise an alert category | Line, same convention as BGL | same |
| Grouping | 575,061 sessions | 100-line windows: 47,479 (ours, 63 tail lines dropped; Guan et al.: 47,135) | 100-line windows: 100,000 | 100-line windows: 99,997 |
| Anomalous sequences | 16,838 (2.93%) | Ours: train part 3,369 (11.28%), val 628, test 805 (8.48%); Guan et al.: train part 4,009 (10.63%), test 817 (8.67%) | 38,262 (38.3%); 31,278 in the 70,000 scored windows | Train part 837 (1.05%); test 29 (0.15%) |
| Test sequences (last 20%) | ≈ 115,000 | 9,497 (ours); Guan et al.: 9,427 | – (rolling folds) | 20,000 |

Sources: Guan et al. (2025) for line counts and window statistics; Xu et al. (2009) for HDFS system details.

### 5.3 Known issues and how the evaluation handles them

| Dataset | Issue | Consequence | Handling |
|---|---|---|---|
| HDFS | 575K sessions reduce to about 680 distinct event-count vectors in the original data, and labels were assigned per distinct vector [Xu et al., 2009] | Near-perfect scores are easy, especially under a random split, where identical sequences fall in both train and test | HDFS is secondary; we report a run with sequences deduplicated between train and test |
| HDFS | Sessions span time, so a session can start before the split point and end after it | A strict "every test timestamp after every train timestamp" split is impossible | Split by session start time (Section 3.3) |
| HDFS | Published numbers almost all use a random split | Our chronological results are not comparable to them | A second, random-split run is kept for that comparison only |
| BGL | Labels mark alert categories, which are largely tied to specific templates. They were assigned with the administrators' rules, often regular expressions, plus manual work [Oliner & Stearley, 2007, Section 3.2] | Novelty alone, or reading for error words, may solve much of the benchmark | The unseen-sequence, routing-only and keyword baselines (Section 4.3) measure this directly |
| BGL | A few templates dominate: E1315 and E1316 are the only new templates in 52% of the test windows with a new template id, almost all in one burst on 2005-12-01 | One verdict can decide the result, and windows are far from independent | Three verdicts before a template settles; intervals by day; results with the largest groups left out (Section 4.2) |
| BGL | The validation period differs from the test split: 70% against 16% of the new-template windows are anomalous (exploratory) | Precision and F1 do not carry over from one to the other | Go/no-go and hypothesis thresholds use shares inside each class (Sections 4.4 and 4.6) |
| BGL | Drain can merge a new message into a known template | A new failure can hide behind a known id | Widened templates count as new (Section 3.5) |
| BGL | Severity is tied to the labels: every alert category assigned by the experts is logged as FATAL or FAILURE [Oliner & Stearley, 2007, Table 5], although 59% of the lines with these severities are not alerts | The severity rule is strong on BGL for a reason that need not hold elsewhere | The rule is a required baseline (H1-S), and Thunderbird tests the method without it |
| BGL | Some labels differ from the plain meaning of the line: "ASSERT condition" of idoproxydb reads as a failure but is labelled normal | An LLM that reads correctly is counted wrong | Reported in the error analysis; the prompt is not changed for it |
| BGL, Thunderbird | A window is anomalous if any one of its lines is | Larger windows inflate the anomaly ratio (for example 18% on BGL with 1-hour windows [Le & Zhang, 2022]) | Fixed 100-line windows, the same as the reference papers |
| Thunderbird, first 10M lines | One InfiniBand template holds 353,659 of the 353,794 alert lines and also occurs on 59 lines labelled normal | Recall at window level is decided by whether that one template counts as known | Counts per template next to the window table (Section 4.3); reported as a failure of gate 2 |
| Thunderbird, lines 160M–170M | Only 29 anomalous windows in the test split of the reference papers | One wrong window changes recall by about 3 points | The rolling folds of Section 4.1 score most of the slice instead; no conclusion rests on the 20% test split alone |
| Thunderbird, lines 160M–170M | The anomaly ratio falls from 1.05% in the training part to 0.15% in the test split | Thresholds and detectors see a different distribution at test time | Stated as a threat to validity |
| All | The datasets have been public for years | An LLM may have seen them during pre-training | Contamination check (Section 4.4) |

### 5.4 Preprocessing

1. **Content extraction:** each dataset's header fields (timestamp, node, level, component) are separated from the message content. Since v0.4 the severity (level) of each BGL line is read separately, for the severity rule and the confirmation step; it never enters the content, the templates or a prompt. Parameter values stay in the content.
2. **Parsing:** Drain runs online over the stream in time order (`fit_on=stream`, assumption A5). Template ids are fixed when each line is processed.
3. **Grouping and splitting:** as in Sections 3.2 and 3.3. The proportions are 70% train, 10% validation and 20% test, all chronological. The test split is therefore identical to the reference papers, and validation is taken from what those papers used as training data.
4. **Filtering:** anomalous sequences are removed from train and validation under assumption A2 and kept under A2′.
5. **Vocabulary:** built from training templates only; any other template maps to `<UNK>`.
6. **Normalization for the filter, cache and registry:** parameter values are replaced by type tokens (IP, path, number, block id), following RAPID [No et al., 2023]. The verifier still receives the original content.

## 6. Method

**Version 0.4** keeps the two gates and replaces the inside of gate 2: each new template is judged once, from its first line, by a frozen LLM, and flagged only if an independent source agrees (Section 3.5.1; reasons in Section 6.2.1). The rest of this section describes the parts shared by both versions and the window-level gate 2 of v0.3.

The method is a two-gate cascade (D-e443). In v0.3 a template registry routes every window: windows that hold an unsettled new template go straight to the LLM (gate 2); the rest are scored by DeepLog (gate 1), and only its top-ρ% reach the LLM. A cheap filter and cache remove sequences that need no LLM call, and a frozen open-weight LLM verifies the rest, zero-shot. The registry acts on a verdict only after it has been confirmed on several windows. Section 3.5 gives the formal pipeline; this section fixes each component and explains why it was chosen over the alternative.

### 6.1 Gate 1: lightweight detector

- **Role:** DeepLog detects sequence anomalies over known templates: events out of order, missing events, sessions that stop early. These are anomalies that no view of single templates can see. New templates are not its job in v0.3; they are routed to gate 2. On BGL this leaves gate 1 almost nothing to find: with widened templates also routed to gate 2, no anomalous test window remains for it (exploratory). HDFS, where almost no event is new, is the dataset on which DeepLog and the LLM work together (D-102f).
- **Model:** DeepLog [Du et al., 2017]: a 2-layer LSTM with 64 units that predicts the next template id from the previous h = 10. Defaults follow the original paper (g = 9). On HDFS the trained Stage 7 checkpoints are reused. On BGL DeepLog was retrained once with the end-of-session target off (3 seeds, D-85ea), because the Stage 7 BGL runs had it on, against D-a402; gate 1 uses the new checkpoints.
- **Sequence score:** the score of a sequence is 1 − min p(eᵢ | previous h events) over its positions, so one very unlikely event is enough to raise it (`window_score=min_prob`). The count of events outside the top-g predictions (`count_outside_topg`) is kept as an alternative and is run as a diagnostic row (D-8206). A template unseen in training (`<UNK>`) has probability 0 and always counts as outside the top-g.
- **ALLOWED events:** events of templates the registry has ALLOWED are deleted from the sequence before scoring; no vocabulary id is added and the model is not retrained (D-c442). A window left empty scores 0; a shorter one is padded with `<PAD>` as usual.
- **End of session:** for session-grouped data (HDFS) the model also predicts an end-of-session class after the last event, so a session that stops early gets a low p(end) (D-a402). It is off for fixed windows, whose end is arbitrary.
- **Threshold:** the flag-rate quantile on validation scores, taken over the validation windows without a new template (Section 3.5, D-700e), ρ = 1% in the main setting (D-b3bb), never a fixed top-g rule.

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
- **Registry:** one row per new template, keyed by its Drain id, or by the pair (Drain id, text) for a widened template: state, counters of normal, anomalous and uncertain verdicts, first and last time seen. The rules are in Section 3.5, step 7: K = 3 normal verdicts on three different normalized windows make a template ALLOWED, A = 3 anomalous verdicts on three different normalized windows that cite one of its lines make it FLAGGED, and U = 3 uncertain verdicts on three different normalized windows make it ESCALATED (D-3d01).

Why:
- **An exact match rather than a similarity threshold.** A threshold would have to be tuned, and tuning it well needs labels. An exact match to a known-normal sequence needs no tuning.
- **A cache.** Normalized windows repeat often in system logs, and at temperature 0 the LLM would return the same verdict anyway. The cache changes cost, not accuracy, which the registry-and-cache ablation (Section 4.5) checks.
- **A registry of templates rather than one verdict per window.** BGL's test split has 647 distinct new templates but 4,897 windows that hold one, and the 50 most frequent templates cover 98.8% of the new events (`docs/bgl_unk_investigation.md`). Settling each template with a small number of verdicts is what keeps calls low on drifting logs (RQ2). The price is that a few verdicts decide most windows, which is why they are confirmed (RQ4).
- **Three anomalous verdicts rather than one (D-b2fe).** With one, a benign template must pass K = 3 checks in a row to be allowed, but a single false alarm blocks it for the rest of the stream. If the LLM wrongly calls a normal window anomalous with probability f, independently each time, the template is allowed with probability (1 − f)³: 53% at the 19% false-alarm rate seen on random smoke-test windows. Asking for A = K = 3 gives both answers the same weight. A failing template loses nothing while its verdicts are being counted, because each of its windows is still flagged by its own verdict. In a replay on the validation period with a simulated verifier at that rate, the median J rises from about 0.6 (A = 1; half of the runs lie between 0.24 and 0.77) to 0.90 (A = 3; 0.88 to 0.91), with 69 calls instead of 41 (exploratory).
- **Each normalized window counts once (D-b2fe).** A repeated window gets its stored verdict back from the cache. If repeats counted, one wrong answer seen three times would settle a template, and A = 3 would work like A = 1. The same holds for K.
- **What confirmation cannot fix.** If the LLM is wrong about a template every time, three verdicts agree on the error. The leave-one-group-out rows (Section 4.2) show how much rests on such a template.
- **Only cited templates are updated (D-b2fe).** An anomalous window can hold benign new templates next to the failing one. Flagging all of them would spread one failure to its neighbours. With no citation of a new template nothing is updated, and the window keeps its own verdict.
- **Widened templates count as new (D-d13b).** Drain keeps the id when it turns a word into a wildcard, so a check on ids alone calls a new message known. The rule sends 44 more test windows and 60 more validation windows to gate 2 (exploratory). It was found by looking at test anomalies that ids alone had missed, and then confirmed on the validation period, where it reaches 2 of the 3 anomalous windows that ids alone miss.
- **K checks on different windows.** The same prompt sent K times at temperature 0, behind a cache, is one piece of evidence; K windows in different contexts that are all judged normal are K pieces.
- **The memory lives in the pipeline, not in the LLM.** Each LLM call is independent and is not told earlier verdicts, so the K checks stay independent and the LLM cannot anchor on its own past answers.
- **No re-check of settled templates (D-12a4).** A time-to-live adds parameters and cost that the short test span does not need; the number of templates settled by mistake, and the windows they decide wrongly, are measured instead.

### 6.2.1 Gate 2 in v0.4: judge and confirm

Why:
- **One line rather than a window.** The label rule makes a window anomalous through one line, so the question that matters is about a line. In a 100-line window the LLM nearly always finds something suspicious (896 of 902 pilot windows). What is lost is order and context, which gate 1 covers for known templates only.
- **The first line rather than the template text.** It is available when the decision is needed and keeps parameter values. Under `fit_on=stream` it is also what the template looks like at that moment.
- **Three classes rather than two.** Most false alarms of the pilot were problems the machine had corrected or was counting; one such template alone covered 147 of 270. A yes/no question forces them into "failure" or hides real ones. Class B gives them a place.
- **A second source rather than a second vote.** Asking the same frozen model again repeats its errors. A severity written by the program that logged the line, or a model from another family, can be wrong too, but not for the same reason. H4-T tests this. Outcome: this held for the severity on BGL, not reliably for a second model. Two models − same model again is +0.072 [−0.004, +0.176] on BGL test, and −0.016 and +0.159 on the two Thunderbird slices. The severity is not free of shared errors either: dump lines logged as FATAL mislead both sources (Section 4.3).
- **Both must agree.** The severity alone flags 49 normal validation windows, the LLM alone 65, both together 30. The price is that a miss of either source is a miss of the method (8 misses against 1 for severity alone).
- **Averaged probabilities where two LLMs are combined.** One model misses, the other over-flags. Agreement of both would inherit every miss, either-or every false alarm. Averaging has no parameter to tune.
- **Tried and rejected on the training folds (exploratory):** showing the severity in the prompt, and dropping flags of templates that recur often, an idea from Prospector [Zhou et al., 2026]. Real faults on BGL recur too, and F1 fell at every threshold tried.
- **Not claimed as new:** asking per template and storing the answer (LogPrompt, Photon, LogPipe).

### 6.3 Stage 2: LLM verifier

**Models and prompt of v0.4**
- Main model: **Qwen3.5-9B**. Second model: **Llama 3.1 8B Instruct**. Both are 4-bit files (Q4_K_M, GGUF) run on CPU with llama.cpp, pinned by SHA-256 in the config: `03b74727…` and `15f25f7d…` in the exploratory runs. The server build is recorded with every run. A run that finds another file stops.
- Request: temperature 0, one output token, the 20 most likely tokens with their probabilities, thinking off. The probabilities of A, B and C are summed over their spellings (with or without a leading space) and rescaled to 1.
- The prompt is a new version file and is frozen in the wording used in the exploratory runs. It is neutral: it does not say that the template is new or flagged, and it does not show the severity.
- Every call goes through the cached client and logs tokens and latency; a call takes about 1 to 2 seconds on 4 CPU cores. The price is 0 USD, so cost is reported as calls and tokens.
- The answers of the 4-bit files may differ from those of the full-precision weights used in v0.3. The v0.3 row keeps its hosted model, and the table says so; H2-T therefore compares two complete systems, not one changed component.

The remainder of this section describes the window-level verifier of v0.3.

**Model (D-0d09, D-1e64, D-b744)**
- Main model: **Qwen3.5-9B**, open weights under Apache 2.0, instruction-tuned, frozen, queried at temperature 0 through a hosted inference provider (assumption A4): `Qwen/Qwen3.5-9B` on DeepInfra, called through OpenRouter as `qwen/qwen3.5-9b`. The request is pinned to DeepInfra's bfloat16 endpoints with fallbacks off, and only to endpoints that support every parameter sent. A response that names another provider, or none, raises an error and is not cached (D-b744).
- Thinking mode is turned off with `reasoning.enabled = false` in the request (D-c479), confirmed in the smoke test with 0 reasoning tokens (D-675c); the short `reason` field in the output plays its role. A response that still contains reasoning raises an error. Output is constrained with the provider's JSON mode, and `max_tokens` is 512.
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
- Prompt v1 tells the LLM that the window was flagged or holds a new message type, so it does not meet D-280c. It stays unedited (D-dd1a), and the neutral wording is a new version, frozen and logged before the pilot (Section 4.4). The pilot's verdicts are compared with validation labels, so after it the prompt may change only for output format; any other change needs a new decision and is reported (D-6367).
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
- **Hosted inference rather than a local GPU in v0.3 (D-0d09).** No local GPU is available, and the deadline is the end of January 2027. BGL and HDFS are public datasets, so sending them to a provider exposes nothing new; for private logs, a deployment would serve the same weights locally, and serving them locally is planned for a later version (D-d589). The provider's serving stack (precision, batching) can still make outputs differ slightly across runs; the determinism check (Section 4.4) measures this.
- **An "uncertain" verdict that keeps the alert.** The LLM never clears an alert it cannot decide, so recall is not lost to indecision; the uncertain rate is reported so that over-use is visible.
- **Keeping the alert on a format failure, without counting it as uncertain.** No recall is lost to an output error. A malformed answer says nothing about the template, so it does not push the template towards ESCALATED. Format errors are reported separately.
- **One neutral prompt.** The same window gives the same prompt in LLM-only and in the cascade, so the cascade is replayed from LLM-only's cache. The comparison then differs only in routing, not in wording.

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
| Gate 2, v0.4 | One question per template, three classes, confirmed by severity or a second LLM | Window verdicts confirmed three times by the same LLM (v0.3) | The severity removes most false-alarm windows of the LLM on BGL (1,135 to 43 on test); one short question per template, but more calls than v0.3 (663 against 187 to 247) |
| New-template memory | Registry by Drain id, K = 3, A = 3, U = 3, cited templates only | One LLM call per window; flag on the first verdict; new vocab ids with retraining | Few calls; one wrong verdict settles nothing; no LLM-labelled training |
| What counts as new | Id not in V, or a known template widened since training | Id not in V only | Drain hides new messages inside known ids |
| Detector | DeepLog | LogBERT; embedding model | Same F1 on BGL, much cheaper; sees order, which embeddings of single templates do not |
| Sequence score | Continuous (min probability) | Top-g yes/no | Ranking is needed to control ρ |
| Threshold | Flag-rate quantile (ρ = 1%) on validation windows without a new template | Best F1; quantile over all validation windows | No labels, fixed cost; validation routed like test |
| Filter | Exact normalized match | Similarity threshold | No tuning, no labels |
| Verifier input | Content with parameters, whole window | Templates, one at a time | Keeps parameter values and order |
| Reasoning | Reason before verdict | Verdict only | Better decisions, measurable evidence |
| Verdict | normal / anomalous / uncertain (kept as alert) | normal / anomalous | No recall lost to indecision |
| LLM | Qwen3.5-9B, open weights, frozen, hosted | Fine-tuned, closed API, or local GPU | No labels, reproducibility; no local GPU before the deadline |
| ~~Retrieved context~~ | Dropped in v0.3 | – | – |

## 7. Related work and gap

Prior work detects cheaply without semantics, uses semantics with labels, runs an LLM on every log, or puts a cheap first stage in front of an LLM. The last group already routes unseen logs to an LLM and reuses its verdicts. None of the works reviewed tests how to confirm a stored verdict when the errors are those of a real LLM.

### 7.1 Six groups of methods

**Lightweight detectors without anomaly labels.** PCA [Xu et al., 2009] flags sessions whose event-count vectors fall outside the normal subspace. DeepLog [Du et al., 2017], LogAnomaly [Meng et al., 2019] and LogBERT [Guo et al., 2021] learn normal event sequences and flag unlikely events; LogGPT [Han et al., 2023] replaces the LSTM with a small GPT-2 tuned by reinforcement learning. All of them work on template ids, are cheap to run, and under a chronological split reach high recall but low precision on BGL. DeepLog's own remedy for false positives is a human who labels them at runtime [Du et al., 2017].

**Supervised detectors.** LogRobust [Zhang et al., 2019] adds semantic template vectors and attention to resist log evolution. NeuralLog [Le & Zhang, 2021] and LogLLM [Guan et al., 2025] read log text with pretrained language models; LogLLM couples BERT with a fine-tuned Llama-3-8B and reaches the best published BGL F1. All need labeled anomalies; 1% wrong labels cuts LogRobust's F1 by about 37% [Le & Zhang, 2022], and LogLLM needs about 18 hours of training on a 48 GB GPU.

**LLM prompting.** LogPrompt [Liu et al., 2023] prompts ChatGPT zero-shot on each template and adds natural-language explanations, rated by human experts. Qi et al. (2023) prompt ChatGPT on whole windows. RAGLog [Pan et al., 2023] retrieves normal log entries for an LLM to compare against. These methods need no training data but run the LLM on every log, and used alone they over-flag (Section 1.3).

**Training-free retrieval.** RAPID [No et al., 2023] compares each test log with its nearest normal log in a pretrained encoder's embedding space, with no LLM and no training. Under the reference protocol its precision is high but its recall is low.

**A cheap first stage plus an LLM.** KRONE [Ma et al., 2026] matches execution chunks against normal training patterns and sends only the unmatched ones to an LLM; a stored prediction is reused when the same chunk returns, and detection quality is reported against the share of data given to the LLM. CoLA [Zhu et al., 2025] trains a small model with labels, sends suspicious logs to an LLM and answers repeated logs from a hash table. CoorLog [Xiao et al., 2025] sends logs that have evolved to the LLM and the rest to a small model (read from its abstract only). FlexLog [Hadadi et al., 2026] combines trained models and an LLM by one majority vote per sequence and caches the result. Superlog Photon [Shishaev & Magnante, 2026] asks an investigator, human or LLM, at most once per template and keeps the verdict for good; when verdicts are flipped at random at rates of 5 to 15%, its mean F1 falls from 0.989 to between 0.726 and 0.860, and one wrong verdict on a frequent template spreads over thousands of windows. It names caches that expire or ask for several confirmations as future work. LLMLogAnalyzer [Dabbaghi, M.Sc. thesis code] runs a frozen Qwen3.5 35B on BGL line by line, reuses the first valid answer for a template, and notes without measuring it that a wrong first answer can propagate. LogPipe [Tao et al., 2026] keeps a knowledge base of discrete, semantic and dynamic patterns learned from normal and labelled anomalous sequences, asks an LLM about what the knowledge base cannot decide, and stores pattern, status and explanation. It needs 2,000 labelled anomalous sequences and sets its thresholds by grid search on validation F1. Under a chronological 80/20 split it reports F1 0.951 on BGL (100-line windows) and 0.980 on Thunderbird (200 lines; 0.968 with 100). On average over its datasets, the LLM alone reaches 0.542 and the knowledge base alone 0.842. It does not re-check a stored answer or measure the damage of wrong ones. Prospector [Zhou et al., 2026] lets an LLM write rules from templates without labels and drops rules that fire too often. DA-MLAD [Tan et al., 2026] asks an LLM once per template for a fault concept (memory error, network timeout and so on) with a confidence it states itself. Answers with confidence of at least 0.7 are stored for good; weaker ones are set aside and checked again if the template persists. The concepts steer how strongly a supervised detector adapts to drift; the detector learns from labels for 2.5% of the sequences in each phase, and the LLM does not decide whether a window is anomalous. Mapping noise of 20% costs it 0.9 F1 points. On BGL it reports F1 85.3 to 90.2 over ten chronological phases, a protocol that is not ours.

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
| LogPipe† | Supervised | Yes (2,000 anomalous sequences) | Yes | 0.931 | 0.971 | 0.951 |
| LogPrompt* | LLM prompting | No | Yes (per template) | 0.249 | 0.834 | 0.384 |

\* Different protocol: baselines trained on the first 4,000 lines only [Liu et al., 2023]; shown for scale, not for direct comparison.

† From its own paper [Tao et al., 2026], chronological 80/20 and 100-line windows; not from Guan et al.

### 7.3 Closest works and how this work differs

| Closest work | What it does | Difference here |
|---|---|---|
| DeepLog with online update [Du et al., 2017] | A human labels the detector's false positives | An LLM replaces the human; no labels at runtime |
| LogPrompt [Liu et al., 2023], Qi et al. (2023) | An LLM labels every log or window | The LLM sees only the windows that the registry or the detector sends to it, zero-shot |
| RAPID [No et al., 2023] | Nearest-normal comparison decides alone | A frozen LLM reads the window and decides; no retrieval in v0.3 |
| LogLLM [Guan et al., 2025] | Fine-tuned LLM with labels | Frozen LLM, no labels, a fraction of the compute |
| KRONE [Ma et al., 2026] | Pattern matching, then an LLM on unmatched chunks; stored predictions are reused | A stored verdict acts only after three confirmations; the effect of wrong stored verdicts is measured; a keyword baseline is added |
| CoLA [Zhu et al., 2025] | A small model trained with labels filters; an LLM checks; repeated logs come from a cache | No anomaly labels in training; confirmation before reuse |
| FlexLog [Hadadi et al., 2026] | One vote across several models per sequence, then cached; needs labeled data | One LLM asked on several windows that hold the same template; no labeled training data |
| Superlog Photon [Shishaev & Magnante, 2026] | One permanent verdict per template; damage of wrong verdicts studied with random flips | Confirmation rules are implemented and tested, with the errors of a real LLM |
| LLMLogAnalyzer [Dabbaghi] | Frozen LLM on BGL lines, first answer cached per template, rules written for BGL | Windows, three confirmations, no BGL-specific rules, chronological split |
| LogPipe [Tao et al., 2026] | Knowledge base from labelled anomalies, then an LLM; answers stored per pattern | No labelled anomaly at run time; a stored answer needs a second, independent source; damage of wrong answers measured. LogPipe is supervised and is a reference, not a baseline to beat |
| Prospector [Zhou et al., 2026] | An LLM writes rules from templates, no labels; noisy rules dropped | A second source instead of a frequency cut, which lowered F1 on BGL |
| DA-MLAD [Tan et al., 2026] | Stores one fault concept per template, trusted when the LLM's own confidence is at least 0.7; a detector adapts with 2.5% labels per phase | The stored answer decides the label here, so its errors matter directly; it is confirmed by a source outside the LLM, and the LLM's own confidence is one of the compared alternatives; no label at run time. The severity beats own confidence on BGL test (+0.238 [+0.117, +0.346]); a second LLM does not (+0.009 [−0.176, +0.173]) |

### 7.4 Gap

**Gap of v0.4.** Systems that store LLM answers on log patterns trust the first answer, take one vote across models, or rely on the confidence the LLM states about itself (DA-MLAD). Among the works read, none measures how much damage the wrong stored answers of a real LLM do and then compares ways of confirming them without labels: the model's own confidence, the same model again, a second model, or the severity the log already carries. This is what the thesis contributes:

1. **A measurement of the damage of wrong stored answers of a real LLM.** It is concentrated: on BGL test four templates touch 1,036 of the 1,135 false-alarm windows of the LLM alone. Asking the same model again helps unevenly (F1 0.690 to 0.689 on the training folds, 0.585 to 0.671 on test).
2. **A comparison of ways to confirm a stored answer without labels at run time.** On BGL the severity is the source that works. Over the three test periods (BGL test and the two Thunderbird slices), a second LLM beats the model's own confidence in none and asking the same model again in one, where "beats" means an interval above 0.
3. **A severity rule on new templates as a baseline that needs no LLM.** It reaches 0.949 on BGL test, so an LLM result on BGL that omits it can overstate the LLM. Among the works read, none reports it.

Not claimed: that a second LLM replaces a missing severity, that v0.4 is cheaper than v0.3, that any LLM will do, or that v0.4 beats supervised methods, whose published numbers use another split. Nor that v0.4 works with no labels at all: every result above removes anomalous windows from the training history (A2), and without that filter (A2′) F1 on BGL test falls from 0.972 to 0.877, no better than severity alone (Section 4.3).

The paragraph below is the v0.3 gap, which asked only about repeated confirmation.

**Main gap (D-64a7): stored LLM verdicts are trusted too early.** Several systems store an LLM's verdict on a log pattern and reuse it. Among the works reviewed, a stored verdict is trusted after a single call or a single vote across models. The damage from wrong stored verdicts has been measured only with randomly flipped verdicts, and confirmation by several calls has been proposed but not tested. This work tests how confirmation rules limit that damage when the errors come from a real open-weight LLM and no anomaly label trains any part of the pipeline (RQ4).

Two smaller gaps:

1. **What the LLM adds over simple rules (RQ1).** KRONE, CoLA and FlexLog do not compare with a keyword rule. Photon does, but its first stage is trained with labels from other systems. Here the comparison is a required baseline and the central question, not a claim of novelty.
2. **Explanations judged by impression.** LogPrompt's explanations were rated for usefulness and readability, not checked against which lines were truly anomalous (Section 4.2).

Not claimed: a first cascade of a cheap stage and an LLM, or a first accuracy–cost curve. Both exist (KRONE, CoLA, CoorLog).

LogPipe and DA-MLAD have been read in full (Q13). LogPipe does not check stored answers; DA-MLAD checks again only those the LLM itself calls uncertain, and does not describe or test how, so neither confirms a confident wrong answer. Before submission the search is extended to model cascades and routing in other domains.

## 8. Scope

The thesis builds and evaluates one cascade (a template registry with confirmed verdicts, DeepLog and a frozen open-weight LLM) on three public datasets, offline; it does not aim to beat supervised methods or to build a production monitoring system.

### 8.1 In scope

- **Pipeline:** the two-gate routing with the template registry, DeepLog as the gate-1 detector, the filter and cache, and a frozen open-weight LLM verifier, zero-shot (Section 6).
- **Gate 2 of v0.4:** one question per template, confirmed by severity or a second LLM; the v0.3 cascade as a comparison row.
- **Data:** BGL, Thunderbird (first 10M lines) and HDFS, under the protocol in Section 4.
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
| LLM size ablation, injection tests for RQ4, LLM-only on HDFS | Dropped for the January 2027 deadline (D-086d) |
| Other stage-1 detectors as main results (LogBERT, LogGPT, PCA) | DeepLog is enough to answer the research questions; other detectors appear only as baselines or as reported numbers |
| Log parsing research | Drain is used as-is; a second parser appears only as an ablation |
| Root-cause analysis and repair suggestions | The task stops at detecting and justifying an anomaly |
| Closed commercial LLMs | Reproducibility, privacy in deployment and cost (Section 6.3). Hosted inference of open weights is used (D-0d09) |
| New or private datasets | Only public Loghub datasets, so results can be reproduced |
| Serving the LLM on a local GPU | No GPU is available before the deadline; v0.4 runs 4-bit files on CPU instead. Calls and tokens, the main cost figures, stay the same (D-d589) |
| Real-time streaming deployment | Experiments run offline on recorded logs; latency is measured per sequence instead |
| Multi-modal signals (metrics, traces) | Only log text is used |

### 8.3 Non-goals

- **Beating supervised methods in F1.** LogLLM (BGL F1 0.916) uses labels and hours of fine-tuning; the aim is to move a label-free pipeline from the normal-only range (F1 ≈ 0.28–0.30) toward the supervised range at a controlled cost.
- **Finding the best LLM.** One open model of about 9B parameters is used; whether a different size would do better is left open (the size ablation is dropped in v0.3).
- **Optimizing prompts for accuracy.** Prompt changes are limited to format and clear failures (Section 6.3).
- **Proving the method generalizes to all systems.** Results hold for the datasets used; Section 9 discusses what may not transfer.

### 8.4 Reductions if time runs short

In this order:

0. v0.4: drop DeepLog and PCA on Thunderbird first, then the larger model, then Thunderbird itself.
1. ~~Drop Thunderbird; keep HDFS and BGL.~~ Applied in v0.3 (D-086d), reversed in v0.4.
2. Run LogPrompt only on BGL, or report it as a published number with its protocol noted.
3. ~~Reduce RQ4 to the natural-evolution analysis on BGL, without injection.~~ Applied in v0.3.
4. ~~Reduce the LLM size ablation to two models.~~ Applied further in v0.3: one model.
5. ~~Run retrieval with k = 1 and 3 only.~~ Applied further in v0.3: RQ3 dropped.
6. Drop the HDFS cascade run and report HDFS for the baselines only (trigger: K4 in Section 10.2).

RQ1 and RQ2 on BGL, the minimum bar in Section 4.6, the RQ4 analysis on BGL, the A2′ ablation on BGL (D-c7a2), and the demo are never reduced. The A2′ ablation means gate 2 of v0.4 only (D-f188). The main RQ4 result is the confirmation ablation of v0.4; the policy table of v0.3 is a secondary result.

## 9. Risks and fallbacks

The largest risk is that the LLM does not remove enough false positives, because zero-shot LLMs over-flag logs (Section 1.3); every other risk has a cheaper fallback, and a negative result on the main risk still yields a complete thesis (9.2).

### 9.1 Risks

| ID | Risk | Early signal | Mitigation | Fallback |
|---|---|---|---|---|
| R1 | The LLM labels most flagged windows anomalous, removing few false positives | The LLM's share of "anomalous" verdicts in the pilot (Section 4.4) is close to 100% | The prompt is neutral (it does not say the window was flagged, D-280c) and states that normal logs contain error words | K3 no-go (J ≤ 0, D-55cc): report as a negative result with error analysis (9.2) |
| R2 | The LLM removes true anomalies, so recall falls more than precision rises | In the pilot, the share of true positives lost is at least the share of false positives cleared (J ≤ 0; K3, D-55cc) | "Uncertain" verdict kept as an alert (D-6591); reasoning before the verdict | Report the trade-off between policies; recommend the cascade only if the bar holds |
| R3 | Prompts are too long or the LLM is too slow | Prompt length and latency in the smoke test (Section 6.3) | Collapse repeated lines; registry and cache; parallel calls across templates; capped output | LLM-only on a sample only |
| R4 | Not enough GPU memory or time | No local GPU (2026-12) | Hosted inference of open weights (D-0d09) | Fallback model Llama 3.1 8B; reductions in Section 8.4 |
| R5 | DeepLog does not reproduce the reference numbers | The reproduction check (Section 4.4) fails | Compare with deep-loglizer and LogADEmpirical under the same split | Use the LogADEmpirical implementation as stage 1 and document the gap |
| R6 | Novelty alone solves most of BGL | The unseen-sequence baseline reaches an F1 close to DeepLog or higher | Report results separately for windows with only known templates; give more weight to RQ4 | Reframe the contribution around cost and verified explanations. **Triggered** (Stage 7, 2026-12-10): unseen-sequence F1 0.241 against DeepLog 0.000 on BGL; v0.3 routes new templates to the LLM and makes RQ4 central (D-e443, D-086d) |
| R7 | The LLM has seen the datasets in pre-training | Exact-match rate of at least 5% in the contamination check, on lines with a new number in the second half (Section 4.4, D-8b3f). **Not triggered** (2026-12-23): 0% on BGL and HDFS | Rename identifiers and perturb parameter values, then re-run a subset | Report as a threat to validity with the measured rate |
| R8 | The LLM is not deterministic at temperature 0 | Label agreement between the 3 runs on new-template windows (D-205e), always reported; no threshold (D-0d1d) | Mean ± std over the 3 runs in every cascade row | Report agreement and the F1 range across runs |
| R9 | Many outputs fail to parse | More than 3 format errors in the 150 smoke-test windows (K2, D-5c2b) | The provider's JSON mode; one retry with a format reminder | The window stays flagged with `format_error = true` and no uncertain count (D-f18d); format errors reported; Llama 3.1 8B if K2 triggers |
| R10 | The schedule slips | A milestone in Section 10 missed by more than one week | Reductions in Section 8.4, in order | Kill criteria in Section 10 |
| R11 | A template is allowed by mistake and its later failures are never seen | Templates wrongly allowed (Section 4.2, evaluation only) | K = 3 checks on different windows; uncertain never counts toward K | Report the count and the anomalies missed through them. Drain can also widen a template after it is ALLOWED; this is not tracked (Section 3.5) and counts here |
| R12 | The LLM over-uses "uncertain", so the cascade falls back to detector-only | Uncertain share in the pilot | Prompt states when uncertain is allowed; after U = 3 uncertain verdicts on different normalized windows the template no longer goes to the LLM | Report the uncertain rate as the reason for a negative result |
| R14 | One frequent template decides the result: a wrong state on it mislabels thousands of windows | J or F1 changes sign when one of the five largest groups is left out (Section 4.2) | A = K = 3; only cited templates updated (D-b2fe) | Report results with and without the group, and do not claim a general gain |
| R15 | The LLM adds nothing over the keyword rule | On the pilot windows, the cascade's F1 is not above the keyword baseline's | None by design: the prompt is not tuned for accuracy | Report it as the answer to RQ1; the RQ4 analysis stands on its own |
| R16 | The severity rule alone is as good as v0.4 on BGL | Validation interval of the difference already includes 0 | None: the rule and the prompt are frozen | Report H1-S as failed; the claim moves to logs without a severity (Thunderbird) and to the damage measurement. **Not triggered** (2026-12-28): H1-S held by a small margin. The claim does not move to Thunderbird, where H4-T failed |
| R17 | The answer depends on the model: Llama with severity reaches 0.659 on the training folds, Qwen 0.958 | Model rows of table G | Average two models where there is no severity | Report both models everywhere; do not claim that any LLM will do. **Outcome:** averaging did not help reliably (Section 6.2.1) |
| R18 | Thunderbird has few distinct failing templates, so its result rests on few decisions | Number of new templates with an anomalous line, at evaluation | Rolling folds; counts per template | **Occurred 2026-12-28** (23 new faulty templates; one known template is behind 30,395 of 30,399 misses). Report it as a case study; Spirit is the next candidate if the user agrees |
| R13 | The hosted provider changes the model or its serving | Model name, precision or determinism agreement differs between runs | Log provider, precision and dates per run; run the main experiments in one short period | Re-run the new-template windows of the 3 runs (D-205e); report the difference |

H3 or H4 being false is not a risk to the thesis: either is a valid answer to its research question and is reported as such. The same holds if the LLM loses to detector + filter on HDFS (Section 4.4).

### 9.2 If the main hypothesis fails

If the cascade fails the minimum bar in Section 4.6, the thesis still delivers:

1. **A strict re-evaluation** of trivial baselines, PCA and DeepLog under a chronological, label-free protocol on HDFS and BGL.
2. **A comparison of LLM verification with rules that need no LLM** (novelty, keywords, the exact-match filter), with accuracy and cost, showing where the LLM helps and where it does not.
3. **An error analysis of the LLM's decisions** on flagged windows, grouping failures by cause (for example error-word bias, missing context, unseen templates) with examples.
4. **Guidance** on when LLM verification of log alerts is not worth its cost.

### 9.3 Threats to validity

**Internal validity**
- Assumption A2 uses labels once to filter training data. This also decides which templates count as new. The A2′ ablation measures how much results depend on it: a lot (Section 4.3). A deployment without labelled history should expect the A2′ numbers, not the main ones.
- The chat template of Llama 3.1 puts the current date in the prompt, so an answer of the second model depends on the day it was asked: probabilities moved by up to 0.09 between 28 and 29 December 2026 on 12 checked lines. The 7 new answers of the A2′ runs were asked under the date of the stored ones, 28 December. On the 70/10/20 split of Thunderbird, 2 and 46 answers were asked on 29 December and the others on 28 December. Qwen's answers do not depend on the date.
- v0.4 was designed on labels of the BGL training period, and class B after reading pilot errors on the validation period. Numbers on both periods are optimistic. The evidence for v0.4 is the BGL test split and Thunderbird, on which nothing was chosen.
- Validation labels decide go or no-go and set the hypothesis thresholds (D-dd63). They never reach the detector, its threshold or the prompt.
- The prompt is checked on a labeled development slice. Changes are limited to format and clear failures, and every version is logged (Section 6.3).
- The pilot (Section 4.4) runs on all 902 new-template windows of the validation period, with the prompt frozen before it. The validation period has a different share of anomalies and different templates from the test split, so its J need not hold there; the test result is reported whatever the pilot shows.
- **The design has seen aggregate test results.** On 2026-12-24 a review script read BGL and HDFS test labels, before any cascade run, to score fixed rules (keywords, the exact-match filter), simulated verifiers and interval lengths. Three changes in v0.3.5 followed from it: A = 3 with cited templates only, widened templates as new, and the stricter minimum bar. The first two were then checked on the validation period and point the same way there. No label statistic per template was computed, except that one simulation set E1315 and E1316 to the wrong state and so shows that most of their windows are normal. No LLM verdict on a test window existed, apart from 5 windows of the long-prompt check whose labels were not read (D-f84a), and the prompt was not changed. The rules are still not independent of the test split, and the thesis says so.
- The K3 rule, the pilot sample and the smoke-test limit were changed on 2026-12-22, before any LLM verdict existed (D-5c2b, D-77c2, D-5d8a). The reason for the K3 change uses the test label counts of windows with `<UNK>` (4,101 normal, 796 anomalous), known from Stage 7. They were changed again on 2026-12-24, before the pilot: it moves to the validation period and K3 uses J only (D-55cc).
- The gate-1 threshold and score variants were revised, and DeepLog on BGL was retrained without the end-of-session target (D-85ea), after the Stage 7 test results were seen. The retraining applies a rule set before those runs (D-a402) and leaves F1 at 0. The threshold and score revision rests on a mechanism visible without labels (the `<UNK>` share of val and test windows and the tie at score 1.0), every change is recorded before its run, and the Stage 7 rows stay in the tables unchanged (D-3500).
- Deleting ALLOWED events hides an allowed template that suddenly floods the log; rate anomalies of allowed templates are not detected in v0.3.
- An anomalous verdict on a window with several new templates must be attributed to some of them; the rule (Section 3.5, step 7, D-b2fe) relies on the cited evidence lines, which may be wrong.
- Implementation errors are guarded by the tests in each stage of `plan.md` and by reproducing published baseline numbers.
- The purge of the chronological split leaves val skewed toward short-lived blocks (full HDFS: 50.5% of val blocks purged, against 11.3% of train; `docs/full_hdfs_prepare.md`, `docs/pca_hdfs_check.md`). Every threshold computed from val scores (PCA and DeepLog `val_percentile`, POT) may therefore not represent the test score distribution, for example the very different F1 of PCA on HDFS chrono (0.047) and random (0.736). On BGL the val and test `<UNK>` rates differ (5.3% and 51.6% of windows), which puts the val threshold at the `<UNK>` score and flags nothing (`docs/stage7_baselines.md`). The results report AU-PR and recall at fixed flag rates next to threshold-based F1 for this reason (D-06d2).

**Construct validity**
- A window is labeled anomalous if any one line is, which ties the difficulty of the task to the window size.
- BGL labels mark alert categories, which are close to template identity, so they may reward novelty more than understanding (R6). They were partly assigned with regular expressions [Oliner & Stearley, 2007], which also favours keyword rules.
- Hit@k measures whether the LLM points at anomalous lines, not whether its reasoning is correct or useful.
- Cost depends on the hardware and serving library; both are reported with every cost figure. With hosted inference, latency also depends on the provider's load, so call and token counts are the main cost measure.

**External validity**
- The datasets come from two supercomputers (BGL, Thunderbird) and a Hadoop cluster (HDFS) recorded years ago. Results may not transfer to modern microservice logs, whose formats, volumes and failure types differ.
- One detector and two open-weight LLMs are tested, and the two LLMs give very different results (R17); other combinations may behave differently.
- The main result of v0.4 needs a log with a severity field, and BGL is the only one here. The severity rule alone finds 804 of the 805 anomalous test windows, so severity and labels are close on this log; the gain may not carry over to logs that record severity differently.
- The experiments send public logs to a hosted provider. A deployment on private logs would need the same weights served locally; its latency and cost would differ.
- Experiments replay recorded logs offline; a live system adds concerns, such as bursts and back-pressure, that are not measured.

**Conclusion validity**
- Trained detectors use 3 seeds, and the LLM runs 3 times on the new-template windows of BGL (D-205e). Differences are judged by paired bootstrap intervals, not by point estimates alone.
- On BGL the result rests on few independent units: 61 test days, and a registry that settles most windows with a small number of verdicts. Intervals by day are wide, so a real but moderate gain may not pass the bar.
- Possible data contamination of the LLM (R7) may inflate LLM results. In the contamination check (Section 4.4, D-1054) no line with a new number was completed exactly (0 of 133 on BGL, 0 of 200 on HDFS); over all lines the rates are 1 of 200 and 0 of 200. This shows no verbatim recall, but it does not prove that the LLM never saw the data. The check is also weak (D-3258). Of the 133 BGL lines with a new number, 54 answers ran into the token limit in a repetition loop, 42 only repeated the first half or its last words, and 37 were real attempts. Of the 200 HDFS lines the counts are 31, 61 and 108. With 0 exact completions in 37 real attempts, the 95% upper bound of the rate is about 8% on BGL, above the 5% limit of R7; on HDFS it is about 3%. The sampled lines also share prompts (154 distinct on BGL, 132 on HDFS), so the attempts are not fully independent.

## 10. Plan, milestones and kill criteria

Version 0.3 moves the deadline to the end of January 2027 (D-086d, D-6367). The feasibility of the LLM step is tested first, in a pilot that ends with a go/no-go decision on 2027-01-04. Each milestone ends with a dated decision. Implementation stages and their tests are in `docs/plan.md`. A milestone that finishes early lets the next one start early. The writing of the background, data and baseline chapters runs in parallel from M2 on, since those results exist.

### 10.1 Milestones

| Milestone | Target date | Deliverables | Done when |
|---|---|---|---|
| M0. Data pipeline | Done (2026-11-10) | Plan stages 0–3 merged | Leakage tests pass; follow-up branch `fix/stage-1-3-protocol` merged before Stage 5 |
| M1. Baselines | Done (2026-12-10; target was 2026-11-30) | Plan stages 4–7: trivial baselines, PCA and DeepLog on HDFS and BGL, 3 seeds | Baseline table in `results/tables/`; DeepLog passes the reproduction check (Section 4.4). Hypothesis thresholds moved to M4 (D-3500) |
| M2. Verifier setup | 2026-12-28 | LLM smoke test (prompt length, latency, format errors) and the model decision; contamination check; v0.3 decisions recorded; gate-1 diagnostics (D-8206); keyword and detector + filter rows (D-53d4) | Smoke figures logged; model, provider and precision recorded in the decision log |
| M3. Pilot | 2027-01-04 | Verifier on the 902 new-template windows of the validation period, prompt frozen first (Section 4.4, D-55cc); LogPipe and DA-MLAD read in full (Q13) | Go/no-go recorded in the decision log; gap in Section 7.4 confirmed or changed |
| M4. Cascade build and LLM-only | 2027-01-11 | Registry, two-gate routing and causal replay with tests; hypothesis thresholds from the validation period; A2′ on BGL (D-c7a2); LLM-only on the BGL test set, then runs 2 and 3 on its new-template windows (D-205e) | Hypothesis thresholds recorded before LLM-only runs on test; LLM-only results logged with cost figures |
| M5. Cascade runs (RQ1, RQ2) | 2027-01-18 | Cascade on BGL over the 3 replicates; registry policy grid (replay); routing-only and no-registry controls; HDFS on every gate-1 flagged session that the filter leaves | RQ1 and RQ2 tables and the figure of F1 and J against cost per policy; minimum bar checked |
| M6. Analysis and demo (RQ4) | 2027-01-25 | RQ4 table per policy; registry statistics and damage of wrong states; results with the largest groups left out; uncertain sensitivity row; error analysis; demo (Section 11) | RQ4 table filled; demo runs end to end on BGL |
| M7. Write-up | 2027-01-31 | Full thesis draft | Draft sent to the advisor |
| Defense | Date set by the faculty | Slides and rehearsal | – |

Rough compute check: LLM-only on BGL needs one call per test window (9,497) before the cache; at the median latency of the smoke test (2.07 seconds, D-675c) that is about 5.5 hours sequentially. Runs 2 and 3 add 4,941 calls each, about 5.7 hours together. Parallel calls (allowed by D-12a4) shorten both. The pilot needs 902 calls (about 0.5 hours), an estimated 0.2–0.4 USD, and HDFS about 2,300 per detector seed. In the cascade, a template is settled after at most (K − 1) + (A − 1) + (U − 1) + 1 = 7 counted verdicts; verdicts that update no counter are not bounded, so they are reported (Section 4.2). Most new templates appear in one or two windows and never settle.

**Schedule of v0.4** (replaces the open parts of M4 to M6; M7 is unchanged).

| Dates | Work | Done when |
|---|---|---|
| 2026-12-28 to 2027-01-03 | Spec v0.4; severity reader and rule; template judge; Thunderbird loader and download; training folds and validation re-run through `ex` | Logged runs replace the exploratory table of Section 4.3; prompt, models and rules frozen |
| 2027-01-04 to 2027-01-10 | LLM answers for BGL test and Thunderbird; Thunderbird parsed; BGL test labels joined once, with the user's yes | Tables G and H filled from logged runs |
| 2027-01-11 to 2027-01-18 | Confirmation and model ablations; HDFS; damage per template | Ablation tables filled |
| 2027-01-19 to 2027-01-25 | Intervals, figures, error analysis, demo | Results freeze (K5) |

### 10.2 Kill criteria and decision points

The v0.2 criteria K2–K5 are replaced by the ones below (D-6367).

| ID | Date | Condition | Decision |
|---|---|---|---|
| K1 | 2026-11-30 | DeepLog is still outside the reference ranges | Switch stage 1 to the LogADEmpirical implementation (R5), allow at most one extra week, document the gap. **Not triggered** (2026-11-30): reproduction check F1 0.910 versus 0.908 (D-0a1b) |
| K2 | 2026-12-28 | In the smoke test, Qwen3.5-9B's thinking mode cannot be turned off, or more than 3 of the 150 windows end in a format error (D-5c2b). A provider failure is not K2: it means Together with the same model (D-1e64) | Switch to Llama 3.1 8B Instruct (D-0d09); if it also fails, run the pilot and LLM-only on samples only |
| K3 | 2027-01-04 | No-go in the pilot: J ≤ 0 (Section 4.4, D-55cc) | Stop building the method; follow the negative-result path in Section 9.2 and use the remaining time for analysis, the error study and writing. Go needs the lower 95% CI bound of J above 0. In between, LLM-only runs on the full BGL test split and the same rule decides; a CI of J that still contains 0 there is a no-go |
| K4 | 2027-01-14 | The registry and cascade build is more than 3 days behind M4 | Drop the HDFS cascade run (Section 8.4, item 6) |
| K5 | 2027-01-25 | Results freeze | No new runs; only analysis of logged outputs, writing, figures and the demo |

### 10.3 Working rules

- Every decision that changes the protocol, a threshold or the scope is recorded in `notes/decisions.md` with its date and reason.
- Every reported number comes from a logged run in `experiments/runs.jsonl`; no number is typed into the thesis by hand.
- The spec is updated when a decision changes it, and its version and date are bumped.

## 11. Demo

The demo replays the BGL test windows through gate 2 of v0.4 and shows, for each window, which templates are new, what the LLM answered and which lines raised the alert, next to the ground truth. It runs offline on a laptop from frozen results, so it does not depend on a GPU or network at the defense.

### 11.1 Purpose

- Show the committee how the cascade works on real logs, one window at a time.
- Make the trade-off between the rules of table G concrete.
- Show the lines behind an alert next to the true anomalous lines, including cases where the LLM is wrong.

### 11.2 Views

1. **Stream view.** BGL test windows play in time order. Each window shows its route: no new template; new templates seen for the first time, so the LLM is called; or templates already judged, so the stored answers are used. Running counters show windows processed, LLM calls, templates flagged, and the alerts of v0.4, severity, keyword and routing-only.
2. **Window view.** For one window: the numbered content lines; the new templates in it, each with the line shown to the LLM, the probabilities of A, B and C, its severity and whether v0.4 flags it; the lines of flagged templates and the ground-truth anomalous lines, marked separately. v0.4 stores no written reason, and gate 1 is not run behind it on BGL (Section 4.3), so neither is shown.
3. **Trade-off view.** A selector that compares v0.4 with any other row of table G: precision, recall, F1 with its interval, false alarms, misses, and LLM calls where a run stored them.

### 11.3 Cases shown

Four kinds of window are prepared, each picked by a fixed rule (a seeded random draw within its category) rather than by hand, so the demo does not cherry-pick:

| Case | What it shows |
|---|---|
| True anomaly kept | v0.4 flags a real anomaly; the flagged lines can be compared with the true ones |
| False positive removed | v0.4 clears a normal window that holds a new template |
| True anomaly lost | v0.4 raises no alert on a real anomaly, shown openly |
| False positive kept | The LLM and the severity are wrong together |

### 11.4 Data and modes

- **Replay only:** the page reads the stored run E-cfff and table G (E-3e7d). No model runs. Labels come from the stored `evidence.parquet`; the raw log gives only the text and time of the lines.

### 11.5 Implementation

- One static HTML file with its data inside, opened in a browser without a server (D-a7ac).
- `python scripts/build_demo.py` builds it (`configs/demo.yaml`) and stops if the stored files disagree with each other or with the run index.
- No new results are computed for the demo; every number shown is traceable to a logged run.

### 11.6 Done when

- The page opens on a laptop with no GPU and no network.
- All three views work on the frozen BGL results.
- Each of the four cases in 11.3 has at least one example, picked by the fixed rule.
- A 5-minute walkthrough script exists (`docs/demo_walkthrough.md`) and has been rehearsed once.

## 12. Open questions

Four questions remain open. Each has a date or milestone by which it must be answered. Once answered, a question is removed from this list and recorded in `notes/decisions.md` with its date, the decision, the alternatives considered and the reason. Answered in v0.3: Q1 (hosted inference, D-0d09), Q6 (Qwen3.5-9B, fallback Llama 3.1 8B, D-0d09), Q7 (uncertain from the start, D-6591), and the format-error half of Q10 (more than 3 of 150 smoke-test windows, D-5c2b). Dropped with the scope cut (D-086d): Q9 (retrieval encoder) and Q11 (Thunderbird). Dropped on 2026-12-23: Q2 (milestone owners, D-1de1). Answered on 2026-12-24: Q4 (ρ = 1%, the 99th percentile, in every main table; the grid is a diagnostic, D-b3bb), Q8 (every gate-1 flagged HDFS session that the filter leaves, D-102f) and Q15 (only templates with a cited line, D-b2fe). Answered on 2026-12-25: Q3 (the 70 / 10 / 20 split is final, D-b90a) and the rest of Q10 (no agreement threshold, D-0d1d). Answered on 2026-12-29: Q14 (a static HTML page, D-a7ac).

| # | Question | Why it matters | Decide by |
|---|---|---|---|
| Q5 | What values do Δc, Δr, k and Δ₄ take? | They turn H1, H2 and H4 into testable claims | After the pilot, from the validation period, before LLM-only runs on the test split (M4, D-dd63) |
| Q12 | Is LogPrompt run under our protocol, or only reported with its protocol noted? | Adds the strongest published zero-shot LLM baseline | 2027-01-11 (M4) |
| Q13 | Does a wider search find confirmation rules for stored LLM answers, in logs or in other tasks? (LogPipe and DA-MLAD: answered on 2026-12-28, Section 7.4.) | Decides whether the gap in Section 7.4 stands | Before the thesis draft, 2027-01-25 |
| ~~Q16~~ | Does the v0.3 comparison row on BGL test use LLM run 1 only, or are runs 2 and 3 (D-205e) completed first? | **Answered 2026-12-28: run 1 only (D-2dfb).** Run 2 stopped at the provider's budget limit; the row is reported without a spread between LLM runs | Closed |

## References

- Xu et al. (2009). Detecting Large-Scale System Problems by Mining Console Logs. SOSP.
- Du et al. (2017). DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning. CCS.
- Meng et al. (2019). LogAnomaly: Unsupervised Detection of Sequential and Quantitative Anomalies in Unstructured Logs. IJCAI.
- Zhang et al. (2019). Robust Log-Based Anomaly Detection on Unstable Log Data (LogRobust). ESEC/FSE.
- Le & Zhang (2021). Log-based Anomaly Detection Without Log Parsing (NeuralLog). ASE.
- Guo et al. (2021). LogBERT: Log Anomaly Detection via BERT. IJCNN.
- He et al. (2021). A Survey on Automated Log Analysis for Reliability Engineering. ACM Computing Surveys.
- Le & Zhang (2022). Log-based Anomaly Detection with Deep Learning: How Far Are We? ICSE, pp. 1356–1367. doi:10.1145/3510003.3510155.
- Liu et al. (2023). LogPrompt: Prompt Engineering Towards Zero-Shot and Interpretable Log Analysis. arXiv:2308.07610 (official version: ICSE 2024 Companion / ICPC 2024).
- Qi et al. (2023). LogGPT: Exploring ChatGPT for Log-Based Anomaly Detection. arXiv:2309.01189.
- Han, Yuan & Trabelsi (2023). LogGPT: Log Anomaly Detection via GPT. IEEE BigData. arXiv:2309.14482.
- Pan, Wong & Yuan (2023). RAGLog: Log Anomaly Detection using Retrieval Augmented Generation. arXiv:2311.05261.
- No et al. (2023). RAPID: Training-free Retrieval-based Log Anomaly Detection with PLM considering Token-level information. arXiv:2311.05160.
- Zhu et al. (2023). Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics. ISSRE.
- Jiang et al. (2024). A Large-scale Evaluation for Log Parsing Techniques: How Far are We? (Loghub-2.0). ISSTA.
- Guan et al. (2025). LogLLM: Log-based Anomaly Detection Using Large Language Models. arXiv:2411.08561.
- Ali, Boufaied, Bianculli, Branco & Briand (2025). A Comprehensive Study of Machine Learning Techniques for Log-Based Anomaly Detection. Empirical Software Engineering 30, 129. arXiv:2307.16714. doi:10.1007/s10664-025-10669-3.
- Collot, Fraser, Zhao, Shen, Willi & Leontiadis (2026). Balanced Accuracy: The Right Metric for Evaluating LLM Judges – Explained through Youden's J statistic. EACL 2026 (Industry Track), pp. 927–936. arXiv:2512.08121.
- Oliner & Stearley (2007). What Supercomputers Say: A Study of Five System Logs. DSN, pp. 575–584. doi:10.1109/DSN.2007.103.
- Zhu et al. (2025). CoLA: Model Collaboration for Log-based Anomaly Detection. PVLDB 18(11): 3979–3987. doi:10.14778/3749646.3749668.
- Xiao et al. (2025). CoorLog: Efficient-Generalizable Log Anomaly Detection via Adaptive Coordinator in Software Evolution. ASE, pp. 1119–1131. doi:10.1109/ASE63991.2025.00097. (Listed in the conference programme as CollaborLog.)
- Hadadi, Xu, Bianculli & Briand (2026). LLM Meets ML: Data-efficient Anomaly Detection on Unstable Logs (FlexLog). ACM TOSEM 35(8): 1–48. arXiv:2406.07467. doi:10.1145/3771283.
- Ma et al. (2026). KRONE: Scalable LLM-Augmented Log Anomaly Detection via Hierarchical Abstraction. Accepted at ICDE 2026. arXiv:2602.07303.
- Tao, Zhang, Le & Xiao (2026). Knowledge-Augmented Log Anomaly Detection with Large Language Models (LogPipe). ICSE, pp. 131–143. doi:10.1145/3744916.3773248.
- Zhou, Chaudhary, Yan, Liu, Arzani, Kakarla & Beckett (2026). Prospector: Synthesizing Log Alerting Rules with LLMs. arXiv:2612.27255.
- Tan et al. (2026). DA-MLAD: Drift-Decomposed Meta-Learning for Continual Log Anomaly Detection in Supercomputing Systems. ICS, pp. 675–686. doi:10.1145/3797905.3807873.
- Shishaev & Magnante (2026). Superlog Photon 1.0: Matching Frontier LLM Accuracy in Log Anomaly Detection at 65,000× Lower Latency on CPU. arXiv:2612.04258 (company report; no peer review stated).
- Dabbaghi. LLMLogAnalyzer, code of an M.Sc. thesis, Islamic Azad University, Science and Research Branch. github.com/masoudd2159/LLMLogAnalyzer (year to be added).
- Zamanzadeh Darban et al. (2024). Deep Learning for Time Series Anomaly Detection: A Survey. ACM Computing Surveys.
- Li et al. (2025). A survey of deep learning for industrial visual anomaly detection. Artificial Intelligence Review.
- De la Cruz Cabello, Prince Sales & Machado (2025). AIOps for log anomaly detection in the era of LLMs: A systematic literature review. Intelligent Systems with Applications.

**Statistics (metrics, Section 2; bootstrap, Sections 4.2 and 4.4).**
- Youden (1950). Index for rating diagnostic tests. Cancer 3(1): 32–35. doi:10.1002/1097-0142(1950)3:1<32::AID-CNCR2820030106>3.0.CO;2-3.
- Efron (1979). Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics 7(1): 1–26. doi:10.1214/aos/1176344552.
- Efron & Tibshirani (1993). An Introduction to the Bootstrap. Chapman & Hall.
- Field & Welsh (2007). Bootstrapping Clustered Data. Journal of the Royal Statistical Society: Series B 69(3): 369–390. doi:10.1111/j.1467-9868.2007.00593.x.
- Künsch (1989). The Jackknife and the Bootstrap for General Stationary Observations. The Annals of Statistics 17(3): 1217–1241. doi:10.1214/aos/1176347265.
- Liu & Singh (1992). Moving Blocks Jackknife and Bootstrap Capture Weak Dependence. In LePage & Billard (eds.), Exploring the Limits of Bootstrap, Wiley.
- Politis & Romano (1992). A Circular Block-Resampling Procedure for Stationary Data. In LePage & Billard (eds.), Exploring the Limits of Bootstrap, Wiley.
- Hall, Horowitz & Jing (1995). On Blocking Rules for the Bootstrap with Dependent Data. Biometrika 82(3): 561–574. doi:10.1093/biomet/82.3.561.
- Politis & White (2004). Automatic Block-Length Selection for the Dependent Bootstrap. Econometric Reviews 23(1): 53–70.
- Patton, Politis & White (2009). Correction to "Automatic Block-Length Selection for the Dependent Bootstrap". Econometric Reviews 28(4): 372–375. doi:10.1080/07474930802459016.
- Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP, pp. 388–395 (ACL Anthology W04-3250).

*Verified against the source PDF: Xu 2009, Du 2017 (Fig. 10 on BGL), Zhang 2019, Le & Zhang 2022, Liu 2023, Qi 2023, No 2023, Guan 2025, Han 2023, Zamanzadeh Darban 2024, Li 2025, De la Cruz Cabello 2025, Loghub. RAGLog checked on its arXiv page only. Meng 2019, Le & Zhang 2021, Guo 2021, He 2021 and Jiang 2024 are from memory or secondary sources; verify before submission. Myriad is cited through Li et al. (2025); read the primary source. Added in v0.3.5 and read through a text-extraction tool, not line by line: KRONE, CoLA, FlexLog (first half), Photon, LLMLogAnalyzer, Oliner & Stearley 2007. LogPipe and DA-MLAD: read in full from the PDFs on 2026-12-28. Abstract or excerpts only: CoorLog. Collot 2026: read through the same tool. Field & Welsh 2007: abstract only. Ali 2025: one passage only. Youden 1950: bibliographic record only, its content through later papers. Check the source sentences before quoting any of them.*

*Statistics references, checked 2026-11-20 by web search (bibliographic records only, no full text read). Confirmed via Project Euclid / publisher / ACL Anthology records: Efron 1979, Künsch 1989, Hall, Horowitz & Jing 1995 (venue, volume, pages, DOI), Politis & White 2004 and Patton, Politis & White 2009, Koehn 2004. To check: (a) Politis & Romano 1992 and Liu & Singh 1992 are attributed to the LePage & Billard volume by secondary sources and memory; the search confirmed the book (Wiley, 1992, ISBN 9780471536314) but not the chapter titles or pages; (b) the n^(1/3) claim for Hall et al. 1995 comes from citing reviews and the R package `blocklength`, not the paper itself; (c) Efron & Tibshirani 1993 was not searched; (d) no log anomaly detection paper using a block bootstrap for F1/recall intervals was found; nearby uses: blockwise bootstrap for ASR (arXiv:1912.09508) and paired bootstrap F1 intervals in time-series anomaly detection (arXiv:2608.24113). Claim "first in log anomaly detection" only after a systematic search.*
