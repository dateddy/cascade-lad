import numpy as np
import pytest
from sklearn import metrics as skm

from cascadelad.evaluation.metrics import (
    _block_indices,
    average_precision,
    bootstrap_ci,
    calendar_days,
    classification_metrics,
    confusion,
    paired_bootstrap_diff,
    recall_at_flag_rate,
    resolve_block_length,
    top_k_mask,
    undefined_j_resamples,
    youden_j,
)

Y_TRUE = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 0])
Y_PRED = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0, 1])
# Counted by hand: tp = idx {0,2,7}, fn = idx {1}, fp = idx {3,9}, tn = idx {4,5,6,8}.
TP, FN, FP, TN = 3, 1, 2, 4


def test_confusion_hand_values():
    assert confusion(Y_TRUE, Y_PRED) == {"tp": TP, "fp": FP, "fn": FN, "tn": TN}


def test_metrics_hand_values_1e9():
    m = classification_metrics(Y_TRUE, Y_PRED)
    precision = 3 / 5
    recall = 3 / 4
    f1 = 2 * precision * recall / (precision + recall)
    specificity = 4 / 6
    mcc = (3 * 4 - 2 * 1) / np.sqrt((3 + 2) * (3 + 1) * (4 + 2) * (4 + 1))
    assert m["precision"] == pytest.approx(precision, abs=1e-9)
    assert m["recall"] == pytest.approx(recall, abs=1e-9)
    assert m["f1"] == pytest.approx(f1, abs=1e-9)
    assert m["specificity"] == pytest.approx(specificity, abs=1e-9)
    assert m["mcc"] == pytest.approx(mcc, abs=1e-9)


def test_counts_sum_to_n():
    m = classification_metrics(Y_TRUE, Y_PRED)
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == m["n"] == len(Y_TRUE)


def test_no_positive_predictions():
    m = classification_metrics(Y_TRUE, np.zeros(10, dtype=int))
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0
    assert m["flag_rate"] == 0.0


def test_all_positive_predictions():
    m = classification_metrics(Y_TRUE, np.ones(10, dtype=int))
    assert m["specificity"] == 0.0
    assert m["recall"] == 1.0
    assert m["flag_rate"] == 1.0


def test_mcc_zero_denominator():
    m = classification_metrics(np.zeros(5, dtype=int), np.zeros(5, dtype=int))
    assert m["mcc"] == 0.0


def test_flag_rate():
    assert classification_metrics(Y_TRUE, Y_PRED)["flag_rate"] == pytest.approx(0.5)


def test_rejects_length_mismatch():
    with pytest.raises(ValueError):
        confusion(np.array([0, 1]), np.array([0, 1, 1]))


def test_rejects_non_binary():
    with pytest.raises(ValueError):
        confusion(np.array([0, 2]), np.array([0, 1]))


def test_rejects_empty():
    with pytest.raises(ValueError):
        confusion(np.array([], dtype=int), np.array([], dtype=int))


def test_matches_sklearn_on_random():
    rng = np.random.default_rng(0)
    y_true = (rng.random(1000) < 0.2).astype(int)
    y_pred = (rng.random(1000) < 0.3).astype(int)
    m = classification_metrics(y_true, y_pred)
    assert m["precision"] == pytest.approx(skm.precision_score(y_true, y_pred), abs=1e-9)
    assert m["recall"] == pytest.approx(skm.recall_score(y_true, y_pred), abs=1e-9)
    assert m["f1"] == pytest.approx(skm.f1_score(y_true, y_pred), abs=1e-9)
    assert m["mcc"] == pytest.approx(skm.matthews_corrcoef(y_true, y_pred), abs=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_au_pr_matches_sklearn_random(seed):
    rng = np.random.default_rng(seed)
    y_true = (rng.random(500) < 0.15).astype(int)
    scores = rng.random(500)
    assert average_precision(y_true, scores) == pytest.approx(
        skm.average_precision_score(y_true, scores), rel=1e-9
    )


def test_au_pr_matches_sklearn_with_ties():
    rng = np.random.default_rng(7)
    y_true = (rng.random(400) < 0.2).astype(int)
    scores = rng.integers(0, 4, size=400).astype(float)  # many tied scores
    assert average_precision(y_true, scores) == pytest.approx(
        skm.average_precision_score(y_true, scores), rel=1e-9
    )


def test_au_pr_no_positives_nan():
    assert np.isnan(average_precision(np.zeros(5, dtype=int), np.arange(5.0)))


def test_au_pr_rejects_non_finite_scores():
    with pytest.raises(ValueError):
        average_precision(np.array([0, 1]), np.array([0.1, np.nan]))


def test_top_k_exact_count():
    assert top_k_mask(np.random.default_rng(0).random(100), 0.1).sum() == 10
    assert top_k_mask(np.random.default_rng(0).random(95), 0.1).sum() == 10  # ceil(9.5)


def test_top_k_flags_highest_scores():
    scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    assert top_k_mask(scores, 0.4).tolist() == [False, True, False, True, False]


def test_top_k_ties_stable():
    mask = top_k_mask(np.zeros(10), 0.3)
    assert mask.sum() == 3
    assert mask.tolist() == [True] * 3 + [False] * 7  # earlier rows win ties


def test_recall_at_flag_rate_hand_value():
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.1, 0.2, 0.4, 0.5, 0.6])
    # top 20% = 2 windows (idx 0, 2) -> both anomalous; 3 anomalies in total
    assert recall_at_flag_rate(y_true, scores, 0.2) == pytest.approx(2 / 3)


def test_recall_at_flag_rate_constant_scores_equals_rate():
    # every window tied: the expected share of anomalies in any k flagged windows is k/n
    y_true = np.array([1] * 10 + [0] * 90)  # all anomalies in the first rows (early burst)
    for rate in (0.1, 0.2, 0.5):
        assert recall_at_flag_rate(y_true, np.zeros(100), rate) == pytest.approx(rate, abs=1e-12)


def test_recall_at_flag_rate_row_order_invariant():
    rng = np.random.default_rng(4)
    y_true = (rng.random(300) < 0.1).astype(int)
    scores = rng.integers(0, 3, size=300).astype(float)  # heavy ties
    perm = rng.permutation(300)
    for rate in (0.1, 0.2):
        assert recall_at_flag_rate(y_true, scores, rate) == pytest.approx(
            recall_at_flag_rate(y_true[perm], scores[perm], rate), abs=1e-12
        )


def test_recall_at_flag_rate_partial_tie_hand_value():
    # n=10, rate 0.3 -> k=3. One window above the tie (0.9, anomalous); 2 slots left for the
    # tied group at 0.5 (4 windows, 1 anomalous) -> expected tp = 1 + 2 * 1/4 = 1.5
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 0, 1, 0])
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert recall_at_flag_rate(y_true, scores, 0.3) == pytest.approx(1.5 / 3, abs=1e-12)


def test_recall_at_flag_rate_no_positives_zero():
    assert recall_at_flag_rate(np.zeros(10, dtype=int), np.arange(10.0), 0.2) == 0.0


@pytest.mark.parametrize("rate", [0.0, -0.1, 1.5])
def test_rate_out_of_range_raises(rate):
    with pytest.raises(ValueError):
        top_k_mask(np.arange(10.0), rate)


def _fixture(n=500, pos=0.1, seed=3):
    rng = np.random.default_rng(seed)
    y_true = (rng.random(n) < pos).astype(int)
    # a noisy detector: finds ~70% of positives, ~5% false alarms
    y_pred = np.where(y_true == 1, rng.random(n) < 0.7, rng.random(n) < 0.05).astype(int)
    return y_true, y_pred


KW = {"n_resamples": 200, "seed": 0, "ci_level": 0.95, "block_length": None}


def test_bootstrap_deterministic_with_seed():
    y_true, y_pred = _fixture()
    a = bootstrap_ci(y_true, y_pred, ("f1", "recall"), **KW)
    b = bootstrap_ci(y_true, y_pred, ("f1", "recall"), **KW)
    assert a == b


def test_bootstrap_different_seed_differs():
    y_true, y_pred = _fixture()
    a = bootstrap_ci(y_true, y_pred, ("f1",), **KW)
    b = bootstrap_ci(y_true, y_pred, ("f1",), **{**KW, "seed": 1})
    assert a["f1"][1:] != b["f1"][1:]


def test_bootstrap_lower_le_point_le_upper():
    y_true, y_pred = _fixture()
    out = bootstrap_ci(y_true, y_pred, ("f1", "recall"), **{**KW, "n_resamples": 1000})
    for point, lower, upper in out.values():
        assert lower <= point <= upper


def test_bootstrap_point_matches_classification_metrics():
    y_true, y_pred = _fixture()
    m = classification_metrics(y_true, y_pred)
    out = bootstrap_ci(y_true, y_pred, ("f1", "recall", "precision", "mcc"), **KW)
    for name in out:
        assert out[name][0] == pytest.approx(m[name], abs=1e-12)


def test_bootstrap_resample_metrics_match_scalar_formulas():
    # the vectorized formulas must agree with classification_metrics on every resample
    y_true, y_pred = _fixture(n=60)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 60, size=(50, 60))
    expected = [classification_metrics(y_true[i], y_pred[i])["f1"] for i in idx]
    lo, hi = np.percentile(expected, [2.5, 97.5])
    out = bootstrap_ci(
        y_true, y_pred, ("f1",), n_resamples=50, seed=0, ci_level=0.95, block_length=1
    )
    assert out["f1"][1] == pytest.approx(lo, abs=1e-12)
    assert out["f1"][2] == pytest.approx(hi, abs=1e-12)


def test_bootstrap_perfect_predictor_zero_width():
    y_true, _ = _fixture()
    out = bootstrap_ci(y_true, y_true, ("f1", "recall"), **KW)
    assert out["f1"] == (1.0, 1.0, 1.0)
    assert out["recall"] == (1.0, 1.0, 1.0)


def test_bootstrap_rejects_unknown_metric():
    y_true, y_pred = _fixture()
    with pytest.raises(ValueError):
        bootstrap_ci(y_true, y_pred, ("auc",), **KW)


def test_paired_diff_identical_systems_is_zero():
    y_true, y_pred = _fixture()
    assert paired_bootstrap_diff(y_true, y_pred, y_pred, "f1", **KW) == (0.0, 0.0, 0.0)


def test_paired_diff_better_system_positive_interval():
    y_true, y_pred = _fixture(n=2000)
    rng = np.random.default_rng(9)
    worse = np.where(rng.random(2000) < 0.5, 1 - y_true, y_true)  # flips half the labels
    point, lower, upper = paired_bootstrap_diff(y_true, y_pred, worse, "f1", **KW)
    assert point > 0
    assert lower > 0  # interval excludes 0
    assert lower <= point <= upper


def test_paired_diff_rejects_length_mismatch():
    y_true, y_pred = _fixture()
    with pytest.raises(ValueError):
        paired_bootstrap_diff(y_true, y_pred, y_pred[:-1], "f1", **KW)


@pytest.mark.parametrize(("n", "expected"), [(115_013, 49), (9_427, 22), (1_000, 10), (1_001, 11)])
def test_resolve_block_length_auto(n, expected):
    assert resolve_block_length(n, None) == expected


def test_resolve_block_length_explicit():
    assert resolve_block_length(100, 7) == 7


@pytest.mark.parametrize("block_length", [0, -1, 11])
def test_resolve_block_length_rejects_out_of_range(block_length):
    with pytest.raises(ValueError):
        resolve_block_length(10, block_length)


def test_block_indices_contiguous_circular():
    idx = _block_indices(np.random.default_rng(0), n=10, block_length=4, rows=20)
    assert idx.shape == (20, 10)
    for row in idx:
        for start in range(0, 10, 4):  # blocks begin at columns 0, 4, 8 (last one cut to 2)
            block = row[start : start + 4]
            assert np.array_equal(np.diff(block) % 10, np.ones(len(block) - 1))


def test_block_length_one_equals_iid():
    idx = _block_indices(np.random.default_rng(5), n=30, block_length=1, rows=7)
    assert np.array_equal(idx, np.random.default_rng(5).integers(0, 30, size=(7, 30)))


def test_block_ci_wider_on_bursty_errors():
    # anomalies come in bursts of 40 windows and the detector misses whole bursts:
    # neighbouring windows are correlated, so the block CI must be wider than the iid CI
    rng = np.random.default_rng(11)
    bursts = rng.random(100) < 0.3
    y_true = np.repeat(bursts, 40).astype(int)
    caught = np.repeat(rng.random(100) < 0.6, 40)
    y_pred = (y_true.astype(bool) & caught).astype(int)
    kw = {"n_resamples": 500, "seed": 0, "ci_level": 0.95}
    _, lo_iid, hi_iid = bootstrap_ci(y_true, y_pred, ("recall",), **kw, block_length=1)["recall"]
    _, lo_blk, hi_blk = bootstrap_ci(y_true, y_pred, ("recall",), **kw, block_length=40)["recall"]
    assert hi_blk - lo_blk > 2 * (hi_iid - lo_iid)


def test_paired_diff_block_identical_systems_is_zero():
    y_true, y_pred = _fixture()
    out = paired_bootstrap_diff(y_true, y_pred, y_pred, "f1", **{**KW, "block_length": 25})
    assert out == (0.0, 0.0, 0.0)


# S8-8 / D-76fa: cluster bootstrap by calendar day, and Youden's J (D-8981).

CKW = {"n_resamples": 200, "seed": 0, "ci_level": 0.95, "block_length": None}
ALL_METRICS = ("precision", "recall", "f1", "specificity", "mcc", "j")


def _clustered():
    """Unequal, interleaved clusters whose first-appearance order is not the sorted order."""
    labels = np.array([7] * 9 + [2] * 3 + [5] * 14 + [7] * 4 + [1] * 2 + [2] * 8)
    rng = np.random.default_rng(21)
    y_true = (rng.random(labels.size) < 0.4).astype(int)
    a = np.where(rng.random(labels.size) < 0.25, 1 - y_true, y_true)
    b = (rng.random(labels.size) < 0.5).astype(int)
    return labels, y_true, a, b


def _slow_resamples(labels, n_resamples, seed):
    """Window indices of every cluster resample, built one cluster at a time."""
    order = list(dict.fromkeys(labels.tolist()))
    members = [np.flatnonzero(labels == label) for label in order]
    draws = np.random.default_rng(seed).integers(0, len(order), size=(n_resamples, len(order)))
    return [np.concatenate([members[c] for c in row]) for row in draws]


def test_s8_8_one_window_per_cluster_equals_iid():
    y_true, y_pred = _fixture(n=80)
    other = np.roll(y_pred, 3)
    labels = np.arange(80)[::-1]  # distinct labels, sorted order opposite to appearance
    iid = {**CKW, "block_length": 1}
    assert bootstrap_ci(y_true, y_pred, ALL_METRICS, **CKW, clusters=labels) == bootstrap_ci(
        y_true, y_pred, ALL_METRICS, **iid
    )
    assert paired_bootstrap_diff(
        y_true, y_pred, other, "j", **CKW, clusters=labels
    ) == paired_bootstrap_diff(y_true, y_pred, other, "j", **iid)


def test_s8_8_clusters_are_resampled_whole(monkeypatch):
    labels, y_true, y_pred, _ = _clustered()
    resamples = _slow_resamples(labels, CKW["n_resamples"], CKW["seed"])
    out = bootstrap_ci(y_true, y_pred, ("precision", "f1", "j"), **CKW, clusters=labels)
    for name in ("precision", "f1"):
        values = [classification_metrics(y_true[i], y_pred[i])[name] for i in resamples]
        assert out[name][1:] == pytest.approx(np.percentile(values, [2.5, 97.5]), abs=1e-12)
    values = [youden_j(y_true[i], y_pred[i]) for i in resamples]
    assert out["j"][1:] == pytest.approx(np.nanpercentile(values, [2.5, 97.5]), abs=1e-12)
    # drawing in several chunks must not change the result
    monkeypatch.setattr("cascadelad.evaluation.metrics._MAX_INDEX_CELLS", 30)
    assert bootstrap_ci(y_true, y_pred, ("precision", "f1", "j"), **CKW, clusters=labels) == out


def test_s8_8_cluster_ci_wider_on_day_bursts():
    rng = np.random.default_rng(11)
    bursts = rng.random(100) < 0.3
    y_true = np.repeat(bursts, 40).astype(int)
    y_pred = (y_true.astype(bool) & np.repeat(rng.random(100) < 0.6, 40)).astype(int)
    days = np.repeat(np.arange(100), 40)
    kw = {"n_resamples": 500, "seed": 0, "ci_level": 0.95}
    _, lo_iid, hi_iid = bootstrap_ci(y_true, y_pred, ("recall",), **kw, block_length=1)["recall"]
    _, lo_day, hi_day = bootstrap_ci(
        y_true, y_pred, ("recall",), **kw, block_length=None, clusters=days
    )["recall"]
    assert hi_day - lo_day > 2 * (hi_iid - lo_iid)


def test_s8_8_paired_uses_same_days():
    labels, y_true, a, b = _clustered()
    same = paired_bootstrap_diff(y_true, a, a, "f1", **CKW, clusters=labels)
    assert same == (0.0, 0.0, 0.0)
    resamples = _slow_resamples(labels, CKW["n_resamples"], CKW["seed"])
    diffs = [youden_j(y_true[i], a[i]) - youden_j(y_true[i], b[i]) for i in resamples]
    point, lower, upper = paired_bootstrap_diff(y_true, a, b, "j", **CKW, clusters=labels)
    assert point == pytest.approx(youden_j(y_true, a) - youden_j(y_true, b), abs=1e-12)
    assert (lower, upper) == pytest.approx(np.nanpercentile(diffs, [2.5, 97.5]), abs=1e-12)


def test_s8_8_j_hand_value():
    expected = TP / (TP + FN) + TN / (TN + FP) - 1  # 3/4 + 4/6 - 1 = 5/12
    assert youden_j(Y_TRUE, Y_PRED) == pytest.approx(expected, abs=1e-12)
    assert bootstrap_ci(Y_TRUE, Y_PRED, ("j",), **CKW)["j"][0] == pytest.approx(5 / 12)
    assert youden_j(Y_TRUE, np.ones(10, dtype=int)) == 0.0
    assert np.isnan(youden_j(np.zeros(4, dtype=int), np.array([0, 1, 0, 1])))
    assert np.isnan(youden_j(np.ones(4, dtype=int), np.array([0, 1, 0, 1])))
    assert "j" not in classification_metrics(Y_TRUE, Y_PRED)  # metrics.json keys unchanged


def test_s8_8_j_undefined_resamples_excluded_and_counted():
    # one all-anomalous day and one all-normal day: a resample that draws a day twice has no J,
    # every other resample has J = 3/4 + 3/4 - 1
    days = np.repeat([0, 1], 4)
    y_true = np.repeat([1, 0], 4)
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    draws = np.random.default_rng(0).integers(0, 2, size=(200, 2))
    n_undefined = int((draws[:, 0] == draws[:, 1]).sum())
    assert 0 < n_undefined < 200
    assert undefined_j_resamples(y_true, 200, 0, None, clusters=days) == n_undefined
    assert bootstrap_ci(y_true, y_pred, ("j",), **CKW, clusters=days)["j"] == (0.5, 0.5, 0.5)
    always = np.ones(8, dtype=int)
    paired = paired_bootstrap_diff(y_true, y_pred, always, "j", **CKW, clusters=days)
    assert paired == (0.5, 0.5, 0.5)
    # no anomalous window at all: no resample has J
    none = np.zeros(8, dtype=int)
    assert undefined_j_resamples(none, 200, 0, None, clusters=days) == 200
    assert np.isnan(bootstrap_ci(none, y_pred, ("j",), **CKW, clusters=days)["j"]).all()
    # block draws: the count matches the very index matrix that bootstrap_ci uses
    rare = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    idx = _block_indices(np.random.default_rng(0), n=8, block_length=2, rows=200)
    assert undefined_j_resamples(rare, 200, 0, 2) == int((rare[idx].sum(axis=1) == 0).sum())


def test_s8_8_clusters_with_block_length_raises():
    y_true, y_pred = _fixture(n=20)
    days = np.repeat(np.arange(4), 5)
    for bad in (
        {"block_length": 2, "clusters": days},
        {"block_length": None, "clusters": days[:-1]},
        {"block_length": None, "clusters": days.reshape(4, 5)},
    ):
        kw = {"n_resamples": 10, "seed": 0, **bad}
        with pytest.raises(ValueError):
            bootstrap_ci(y_true, y_pred, ("f1",), ci_level=0.95, **kw)
        with pytest.raises(ValueError):
            paired_bootstrap_diff(y_true, y_pred, y_pred, "f1", ci_level=0.95, **kw)
        with pytest.raises(ValueError):
            undefined_j_resamples(y_true, **kw)


def test_s8_8_calendar_days_split_at_midnight():
    stamps = np.array(
        ["2005-06-03T00:00:00", "2005-06-03T23:59:59.999", "2005-06-04T00:00:00"],
        dtype="datetime64[ns]",
    )
    days = calendar_days(stamps)
    assert days.astype(str).tolist() == ["2005-06-03", "2005-06-03", "2005-06-04"]
    with pytest.raises(ValueError):
        calendar_days(np.array([1117756800, 1117843200]))
