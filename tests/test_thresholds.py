import inspect
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from cascadelad.evaluation.thresholds import (
    THRESHOLDS,
    apply_threshold,
    choose_inclusive,
    compute_decision,
    compute_threshold,
    flag_rate,
    target_flag_rate,
    val_percentile,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
LABEL_NAMES = {"label", "labels", "y", "y_true", "y_label"}


def test_threshold_signatures_have_no_labels():
    # S5-1: thresholds see scores and config only.
    for name, fn in [*THRESHOLDS.items(), ("compute_threshold", compute_threshold)]:
        params = set(inspect.signature(fn).parameters)
        assert not params & LABEL_NAMES, f"{name} takes a label argument: {params}"


def test_val_percentile_flags_one_percent():
    # S5-2: 99th percentile of normal-only val scores flags 1% +- 0.2% of val.
    scores = np.random.default_rng(0).normal(size=10_000)
    tau = val_percentile(scores, percentile=99)
    share = float(apply_threshold(scores, tau).mean())
    assert 0.008 <= share <= 0.012


def test_flag_rate_on_fresh_test():
    # S5-2: tau from val, applied to a fresh draw of the same distribution.
    rng = np.random.default_rng(1)
    val, test = rng.normal(size=10_000), rng.normal(size=10_000)
    tau = flag_rate(val, rate=0.1)
    share = float(apply_threshold(test, tau).mean())
    assert 0.09 <= share <= 0.11


def test_apply_threshold_is_strictly_greater():
    pred = apply_threshold(np.array([0.5, 1.0, 1.5]), 1.0)
    assert pred.tolist() == [0, 0, 1]
    assert pred.dtype == np.int8


@pytest.mark.parametrize(
    "fn", [lambda s: val_percentile(s, percentile=99), lambda s: flag_rate(s, rate=0.1)]
)
@pytest.mark.parametrize("bad", [[], [1.0, np.nan], [1.0, np.inf]])
def test_threshold_rejects_empty_and_nan(fn, bad):
    with pytest.raises(ValueError):
        fn(np.array(bad, dtype=float))


def test_apply_threshold_rejects_nan():
    with pytest.raises(ValueError):
        apply_threshold(np.array([1.0, np.nan]), 0.5)


def test_compute_threshold_dispatch():
    scores = np.arange(101, dtype=float)
    assert compute_threshold(scores, {"method": "val_percentile", "percentile": 90}) == 90.0
    assert compute_threshold(scores, {"method": "flag_rate", "rate": 0.1}) == 90.0
    with pytest.raises(KeyError):
        compute_threshold(scores, {"method": "nope"})


@pytest.mark.parametrize("method", ["val_percentile", "flag_rate"])
def test_threshold_configs_compose(method):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(config_name="config", overrides=[f"threshold={method}", "run_name=x"])
    assert cfg.threshold.method == method
    assert method in THRESHOLDS


VAL_PERCENTILE = {"method": "val_percentile", "percentile": 99}


def _decision_distances(scores, d):
    """|flag rate - target| for strict and inclusive comparison at d.tau, computed independently."""
    strict = float(np.mean(scores > d.tau))
    incl = float(np.mean(scores >= d.tau))
    return abs(strict - d.target), abs(incl - d.target)


def test_apply_threshold_inclusive():
    pred = apply_threshold(np.array([0.5, 1.0, 1.5]), 1.0, inclusive=True)
    assert pred.tolist() == [0, 1, 1]
    assert pred.dtype == np.int8


def test_target_flag_rate_per_policy():
    assert target_flag_rate({"method": "val_percentile", "percentile": 99}) == pytest.approx(0.01)
    assert target_flag_rate({"method": "flag_rate", "rate": 0.1}) == 0.1
    assert target_flag_rate({"method": "pot", "risk": 0.001}) == 0.001


def test_tie_all_tied_scores_picks_strict():
    # all tied: '>' flags 0, '>=' flags 100%; target 1% is nearer 0.
    scores = np.full(100, 5.0)
    d = compute_decision(scores, VAL_PERCENTILE)
    assert (d.tau, d.inclusive, d.val_flag_rate) == (5.0, False, 0.0)


def test_tie_constant_scores_flags_nothing():
    scores = np.full(50, 0.3)
    d = compute_decision(scores, {"method": "flag_rate", "rate": 0.1})
    assert apply_threshold(scores, d.tau, inclusive=d.inclusive).sum() == 0


def test_tie_pca_two_values_nearer_comparison():
    # 980 x 0.1, 20 x 1.0; flag_rate 5%: tau = 0.1, '>' flags 2% (|d|=0.03), '>=' flags 100%.
    scores = np.r_[np.full(980, 0.1), np.full(20, 1.0)]
    d = compute_decision(scores, {"method": "flag_rate", "rate": 0.05})
    assert (d.tau, d.inclusive) == (0.1, False)
    assert d.val_flag_rate == pytest.approx(0.02)
    # tau on the top value: '>' flags 0 (|d|=0.05), '>=' flags 2% (|d|=0.03) -> inclusive.
    assert choose_inclusive(scores, 1.0, 0.05) is True


def test_tie_equal_distance_prefers_strict():
    # rates 0.25 ('>') and 0.75 ('>=') are both 0.25 from target 0.5.
    scores = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    assert choose_inclusive(scores, 1.0, 0.5) is False


@pytest.mark.parametrize("rate", [0.01, 0.05, 0.10, 0.20])
def test_tie_deeplog_many_values_nearer_comparison(rate):
    scores = np.round(np.random.default_rng(3).random(10_000), 2)  # ~101 distinct values
    d = compute_decision(scores, {"method": "flag_rate", "rate": rate})
    strict_dist, incl_dist = _decision_distances(scores, d)
    assert d.target == rate
    assert abs(d.val_flag_rate - rate) == (incl_dist if d.inclusive else strict_dist)
    assert abs(d.val_flag_rate - rate) <= min(strict_dist, incl_dist)


def test_tie_row_order_invariant():
    rng = np.random.default_rng(4)
    scores = np.round(rng.random(2_000), 2)
    perm = rng.permutation(scores.size)
    a = compute_decision(scores, VAL_PERCENTILE)
    b = compute_decision(scores[perm], VAL_PERCENTILE)
    assert a == b
    flags_a = apply_threshold(scores, a.tau, inclusive=a.inclusive)
    flags_b = apply_threshold(scores[perm], b.tau, inclusive=b.inclusive)
    assert flags_a[perm].tolist() == flags_b.tolist()


def test_compute_decision_val_flag_rate_matches_apply():
    scores = np.round(np.random.default_rng(5).random(3_000), 1)
    d = compute_decision(scores, {"method": "flag_rate", "rate": 0.2})
    assert d.val_flag_rate == float(apply_threshold(scores, d.tau, inclusive=d.inclusive).mean())
    assert d.method == "flag_rate"


def test_default_threshold_is_val_percentile():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(config_name="config", overrides=["run_name=x"])
    assert cfg.threshold.method == "val_percentile"
    assert cfg.threshold.percentile == 99
