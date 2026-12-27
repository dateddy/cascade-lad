"""S9-8: the rules that judge H1, H2, H4 and the minimum bar, with hand values."""

import dataclasses

import pytest

from cascadelad.evaluation.replicates import (
    HypothesisThresholds,
    beats,
    judge_h1,
    judge_h2,
    judge_h4,
    minimum_bar,
    run_agreement,
)

T = HypothesisThresholds(delta_c=0.5, delta_r=0.25, k=10, delta_4=0.125)
NAN = float("nan")


def diff(mean, *lows):
    """A paired difference with one interval per replicate."""
    seeds = {f"seed{i}": {"diff": mean, "ci_low": x, "ci_high": 1.0} for i, x in enumerate(lows)}
    return {"diff": mean, **seeds}


GOOD = diff(0.2, 0.1, 0.1, 0.1)


def cost(calls, tokens, complete=True):
    return {"calls": calls, "prompt_tokens": tokens, "tokens_complete": complete}


def passed(result):
    return {name: part["passed"] for name, part in result["parts"].items()}


# ---- H1 --------------------------------------------------------------------------------------


def test_s9_8_h1_needs_all_three_parts():
    # means: spec 0.6, recall lost 1 - 0.9 = 0.1
    result = judge_h1([0.5, 0.6, 0.7], [0.8, 0.9, 1.0], GOOD, T)
    assert result["passed"] is True
    assert result["parts"]["spec_flag"]["value"] == pytest.approx(0.6)
    assert result["parts"]["recall_lost"]["value"] == pytest.approx(0.1)
    assert result["parts"]["f1_vs_keyword"]["value"] == 0.2

    cases = {
        "spec_flag": ([0.4, 0.5, 0.5], [0.9] * 3, GOOD),  # mean 0.467 < 0.5
        "recall_lost": ([0.6] * 3, [0.7, 0.7, 0.8], GOOD),  # mean lost 0.267 > 0.25
        "f1_vs_keyword": ([0.6] * 3, [0.9] * 3, diff(-0.1, -0.2, -0.2, -0.2)),
    }
    for failing, arguments in cases.items():
        result = judge_h1(*arguments, T)
        assert result["passed"] is False
        assert [name for name, ok in passed(result).items() if not ok] == [failing]


def test_s9_8_h1_threshold_is_inclusive():
    result = judge_h1([0.5], [0.75], GOOD, T)  # exactly delta_c, exactly delta_r lost
    assert result["passed"] is True


def test_s9_8_interval_must_be_above_zero_in_every_replicate():
    assert beats(diff(0.2, 0.01, 0.01, 0.01))["passed"] is True
    assert beats(diff(0.2, 0.01, 0.01, 0.0))["passed"] is False  # one bound is 0
    assert beats(diff(0.2, -0.01, 0.1, 0.1))["passed"] is False
    assert beats(diff(0.0, 0.1, 0.1, 0.1))["passed"] is False  # the mean must be above 0 too
    assert beats(diff(0.2, 0.01, 0.02))["ci_lows"] == {"seed0": 0.01, "seed1": 0.02}
    with pytest.raises(ValueError, match="at least one replicate"):
        beats({"diff": 0.2})
    assert judge_h1([0.6], [0.9], diff(0.2, 0.1, 0.1, -0.1), T)["passed"] is False


# ---- H2 --------------------------------------------------------------------------------------


def test_s9_8_h2_ratio_uses_calls_and_tokens():
    # mean calls (8 + 10 + 12) / 3 = 10, mean tokens (90 + 100 + 110) / 3 = 100
    main = [cost(8, 90), cost(10, 100), cost(12, 110)]
    result = judge_h2([0.5, 0.6, 0.7], 0.6, main, cost(100, 1000), T)  # both ratios are 10
    assert result["passed"] is True
    assert result["parts"]["calls_ratio"]["value"] == pytest.approx(10)
    assert result["parts"]["prompt_tokens_ratio"]["value"] == pytest.approx(10)

    few_calls = judge_h2([0.6], 0.6, [cost(10, 100)], cost(99, 1000), T)
    assert passed(few_calls) == {
        "f1_vs_llm_only": True, "calls_ratio": False, "prompt_tokens_ratio": True
    }  # fmt: skip
    few_tokens = judge_h2([0.6], 0.6, [cost(10, 100)], cost(100, 999), T)
    assert passed(few_tokens)["prompt_tokens_ratio"] is False and not few_tokens["passed"]
    low_f1 = judge_h2([0.6, 0.5], 0.6, main, cost(100, 1000), T)  # mean 0.55
    assert passed(low_f1)["f1_vs_llm_only"] is False and not low_f1["passed"]


def test_s9_8_h2_incomplete_tokens_raise():
    with pytest.raises(ValueError, match="unanswered"):
        judge_h2([0.6], 0.5, [cost(1, 1), cost(1, 1, complete=False)], cost(100, 100), T)


# ---- H4 and the bar --------------------------------------------------------------------------


def test_s9_8_h4_needs_margin_and_interval():
    assert judge_h4(diff(0.125, 0.01, 0.01, 0.01), T)["passed"] is True  # exactly delta_4
    assert judge_h4(diff(0.12, 0.01, 0.01, 0.01), T)["passed"] is False  # real, but too small
    assert judge_h4(diff(0.3, 0.01, -0.01, 0.01), T)["passed"] is False


def test_s9_8_undefined_value_does_not_pass():
    assert beats(diff(NAN, 0.1, 0.1))["passed"] is False
    assert beats(diff(0.2, 0.1, NAN))["passed"] is False
    assert judge_h1([0.6, NAN], [0.9, 0.9], GOOD, T)["passed"] is False
    assert judge_h1([0.6, 0.6], [0.9, NAN], GOOD, T)["passed"] is False
    assert judge_h2([NAN], 0.5, [cost(1, 1)], cost(100, 100), T)["passed"] is False


def test_s9_8_minimum_bar_fails_when_one_baseline_is_not_beaten():
    assert minimum_bar({"a": GOOD, "b": GOOD})["passed"] is True
    result = minimum_bar({"a": GOOD, "b": diff(0.1, -0.01, 0.01, 0.01)})
    assert result["passed"] is False and passed(result) == {"a": True, "b": False}
    with pytest.raises(ValueError, match="at least one baseline"):
        minimum_bar({})


# ---- agreement -------------------------------------------------------------------------------


def test_s9_8_run_agreement_hand_value():
    # w1 agrees; w2 differs in verdict, not in label (both flagged); w3 differs in label between
    # run 1 and the others; w4: a format error is flagged like "anomalous"
    runs = [
        {"w1": "normal", "w2": "anomalous", "w3": "normal", "w4": None},
        {"w4": "anomalous", "w1": "normal", "w2": "uncertain", "w3": "anomalous"},
        {"w1": "normal", "w2": "uncertain", "w3": "anomalous", "w4": "anomalous"},
    ]
    result = run_agreement(runs)
    assert result["n_windows"] == 4
    assert result["same_verdict"] == {"count": 1, "share": 0.25}
    assert result["same_label"] == {"count": 3, "share": 0.75}
    counts = {
        pair: (value["same_verdict"]["count"], value["same_label"]["count"])
        for pair, value in result["pairs"].items()
    }
    assert counts == {"run1_run2": (1, 3), "run1_run3": (1, 3), "run2_run3": (4, 4)}


def test_s9_8_run_agreement_needs_equal_ids():
    with pytest.raises(ValueError, match="same, non-empty windows"):
        run_agreement([{"w1": "normal"}, {"w2": "normal"}])
    with pytest.raises(ValueError, match="same, non-empty windows"):
        run_agreement([{}, {}])
    with pytest.raises(ValueError, match="at least two runs"):
        run_agreement([{"w1": "normal"}])


def test_s9_8_thresholds_are_validated():
    for key, value in (("delta_c", 0), ("delta_r", 1), ("delta_4", -0.1), ("k", 1)):
        with pytest.raises(ValueError, match=key):
            dataclasses.replace(T, **{key: value})
