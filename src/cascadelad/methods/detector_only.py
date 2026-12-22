"""Detector-only method: score every window, threshold, evaluate (invariants 3-5, 7).

This is the only place in a Stage 5 run where labels meet scores. The detector and the threshold
policy never see them: labels are stripped before fit/score, thresholds come from val scores,
and the test labels are read once, after predictions exist, by `evaluation.report.evaluate`.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cascadelad.detectors.base import WINDOW_COLUMNS, Detector
from cascadelad.evaluation.cost import Timer, ms_per_item
from cascadelad.evaluation.report import evaluate
from cascadelad.evaluation.thresholds import apply_threshold, compute_decision

RULE = "rule"
LOGGER = logging.getLogger(__name__)


@dataclass
class MethodResult:
    name: str
    threshold_method: str
    threshold: float
    val_flag_rate: float
    val_scores: np.ndarray
    test_scores: np.ndarray
    test_pred: np.ndarray
    infer_ms_per_window: float
    metrics: dict
    threshold_inclusive: bool = False  # True: flag score >= threshold (tie rule, D-f7a6)
    val_target_flag_rate: float | None = None  # None for the fixed rule: it has no target
    val_diagnostics: dict[str, np.ndarray] = field(default_factory=dict)
    test_diagnostics: dict[str, np.ndarray] = field(default_factory=dict)
    dedup_metrics: dict | None = None  # metrics on the dedup subset of test (D-8293), if asked


def dedup_subset_metrics(
    y_true: np.ndarray,
    pred: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
    full_metrics: Mapping,
    eval_cfg: Mapping,
) -> dict:
    """`evaluate` on the test windows kept by `mask`, plus `n_sessions` and `n_anomalies`.

    Same function and bootstrap settings as the main table; pred and scores are the ones already
    computed (threshold unchanged). An empty subset gives nan for every metric and a warning;
    a subset with no anomaly goes through `evaluate`, which returns nan or 0 for those entries.
    """
    n_kept = int(mask.sum())
    if n_kept == 0:
        LOGGER.warning("dedup: no test window is unseen in train; dedup metrics are nan")
        out = {key: float("nan") for key in full_metrics}
    else:
        boot = eval_cfg["bootstrap"]
        out = evaluate(
            y_true[mask],
            pred[mask],
            scores[mask],
            eval_cfg["flag_rates"],
            ci_metrics=boot["metrics"],
            n_resamples=boot["n_resamples"],
            seed=boot["seed"],
            ci_level=boot["ci_level"],
            block_length=boot["block_length"],
        )
        if int(y_true[mask].sum()) == 0:
            LOGGER.warning("dedup: the unseen-in-train test subset has no anomaly")
    out["n_sessions"] = n_kept
    out["n_anomalies"] = int(y_true[mask].sum())
    return out


def strip_labels(windows: pd.DataFrame) -> pd.DataFrame:
    """Only the columns a detector may see (labels and per-line extras are dropped)."""
    return windows[list(WINDOW_COLUMNS)]


def run_detector_only(
    name: str,
    detector: Detector,
    splits: Mapping[str, pd.DataFrame],
    threshold_cfg: Mapping,
    rule_threshold: float | None,
    eval_cfg: Mapping,
    eval_mask: np.ndarray | None = None,
    fit: bool = True,
) -> MethodResult:
    """Fit on train (+ val for early stopping), score val and test, threshold, evaluate on test.

    A detector with `decision == "rule"` flags `score > rule_threshold` (trivial baselines,
    D-47fc); every other detector gets tau from the threshold policy applied to val scores.
    `eval_mask` (one bool per test window, built from event ids only) adds a dedup view of the
    test metrics (D-8293); it changes neither scores, threshold nor the main metrics.
    `fit=False` skips training: the detector already holds loaded weights (score-only, D7-0).
    """
    train, val, test = (strip_labels(splits[s]) for s in ("train", "val", "test"))
    if fit:
        detector.fit(train, val)
    val_scores = detector.score(val)
    with Timer() as timer:
        test_scores = detector.score(test)

    if detector.decision == RULE:
        if rule_threshold is None:
            raise ValueError(f"{name}: decision 'rule' needs a rule_threshold")
        method, tau, inclusive, target = RULE, float(rule_threshold), False, None
    else:
        decision = compute_decision(val_scores, threshold_cfg)
        method, tau, inclusive, target = (
            decision.method,
            decision.tau,
            decision.inclusive,
            decision.target,
        )
    pred = apply_threshold(test_scores, tau, inclusive=inclusive)
    val_diagnostics, test_diagnostics = detector.diagnostics(val), detector.diagnostics(test)

    boot = eval_cfg["bootstrap"]
    metrics = evaluate(
        splits["test"]["label"].to_numpy(),
        pred,
        test_scores,
        eval_cfg["flag_rates"],
        ci_metrics=boot["metrics"],
        n_resamples=boot["n_resamples"],
        seed=boot["seed"],
        ci_level=boot["ci_level"],
        block_length=boot["block_length"],
    )
    dedup_metrics = None
    if eval_mask is not None:
        dedup_metrics = dedup_subset_metrics(
            splits["test"]["label"].to_numpy(), pred, test_scores, eval_mask, metrics, eval_cfg
        )
    return MethodResult(
        name=name,
        threshold_method=method,
        threshold=tau,
        val_flag_rate=float(apply_threshold(val_scores, tau, inclusive=inclusive).mean()),
        threshold_inclusive=inclusive,
        val_target_flag_rate=target,
        val_scores=val_scores,
        test_scores=test_scores,
        test_pred=pred,
        infer_ms_per_window=ms_per_item(timer.elapsed_ms, len(test)),
        metrics=metrics,
        val_diagnostics=val_diagnostics,
        test_diagnostics=test_diagnostics,
        dedup_metrics=dedup_metrics,
    )
