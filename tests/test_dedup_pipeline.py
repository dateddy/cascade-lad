"""Dedup view wiring (D-8293): run_detector_only with a mask, and test_dedup in metrics.json."""

import json
import math

import numpy as np
import pandas as pd

from cascadelad.detectors.base import Detector
from cascadelad.methods.detector_only import run_detector_only
from cascadelad.methods.outputs import metrics_json

EVAL_CFG = {
    "bootstrap": {
        "n_resamples": 20,
        "seed": 0,
        "ci_level": 0.95,
        "block_length": None,
        "metrics": ["f1", "recall"],
    },
    "flag_rates": [0.1, 0.2],
}
POLICY = {"method": "val_percentile", "percentile": 90}


class ByPosition(Detector):
    decision = "threshold"

    def fit(self, train, val=None):
        pass

    def score(self, windows):
        return np.arange(len(windows), dtype=float)


def window_frame(n, labels, start=0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group_id": [f"g{start + i}" for i in range(n)],
            "event_ids": [[2, 3]] * n,
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
            "label": labels,
        }
    )


def make_splits():
    labels = [0, 1] * 20
    return {
        "train": window_frame(30, [0] * 30),
        "val": window_frame(50, [0] * 50, start=100),
        "test": window_frame(40, labels, start=200),
    }


def run(mask):
    return run_detector_only(
        "d", ByPosition(), make_splits(), POLICY, None, EVAL_CFG, eval_mask=mask
    )


def test_detector_only_dedup_metrics_on_subset():
    mask = np.zeros(40, dtype=bool)
    mask[20:] = True  # last 20 test windows: 10 anomalous
    res, plain = run(mask), run(None)
    assert plain.dedup_metrics is None
    assert res.dedup_metrics["n_sessions"] == 20
    assert res.dedup_metrics["n_anomalies"] == 10
    assert res.dedup_metrics["n"] == 20
    assert "f1_ci_low" in res.dedup_metrics and "au_pr" in res.dedup_metrics
    # the main metrics, scores, threshold and predictions do not depend on the mask
    assert res.metrics == plain.metrics
    assert res.threshold == plain.threshold
    assert (res.test_pred == plain.test_pred).all()


def test_metrics_json_has_test_dedup_only_when_enabled():
    with_mask = metrics_json(run(np.ones(40, dtype=bool)), {}, max_lines=None)
    without = metrics_json(run(None), {}, max_lines=None)
    assert with_mask["test_dedup"]["n_sessions"] == 40
    assert "test_dedup" not in without
    json.dumps(with_mask)  # serializable


def test_dedup_empty_mask_nan():
    res = run(np.zeros(40, dtype=bool))
    assert res.dedup_metrics["n_sessions"] == 0
    assert res.dedup_metrics["n_anomalies"] == 0
    assert math.isnan(res.dedup_metrics["f1"])
    json.dumps(metrics_json(res, {}, max_lines=None))  # nan is accepted by json.dumps


def test_dedup_subset_without_anomaly_does_not_crash():
    mask = np.zeros(40, dtype=bool)
    mask[0] = True  # window 0 has label 0
    res = run(mask)
    assert res.dedup_metrics["n_sessions"] == 1
    assert res.dedup_metrics["n_anomalies"] == 0
