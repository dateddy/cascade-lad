"""Cost of the LLM calls of one system (spec 4.2 Cost, D-3500, D-d589)."""

from dataclasses import dataclass

import numpy as np
import pytest

from cascadelad.evaluation.cost import llm_cost


@dataclass(frozen=True)
class Usage:
    calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


JUDGED = [Usage(1, 100, 10, 200.0), Usage(2, 300, 30, 800.0), Usage(1, 200, 20, 400.0)]


def test_s9_6_cost_counts_calls_reminders_and_tokens():
    out = llm_cost(JUDGED, n_windows=2000, n_lines=40000, verified_lines=60)
    assert (out["calls"], out["answered"], out["unanswered"]) == (3, 3, 0)
    assert out["reminder_calls"] == 1
    assert (out["prompt_tokens"], out["completion_tokens"]) == (600, 60)
    assert out["tokens_complete"] is True
    assert out["calls_per_1000_windows"] == pytest.approx(1.5)
    assert out["prompt_tokens_per_1000_windows"] == pytest.approx(300.0)
    assert out["completion_tokens_per_1000_windows"] == pytest.approx(30.0)
    assert out["latency_ms_median"] == pytest.approx(400.0)
    assert out["latency_ms_p95"] == pytest.approx(np.percentile([200.0, 800.0, 400.0], 95))


def test_s9_6_cost_unanswered_windows_count_as_calls():
    out = llm_cost(JUDGED, n_windows=1000, n_lines=1000, verified_lines=60, n_unanswered=2)
    assert (out["calls"], out["answered"], out["unanswered"]) == (5, 3, 2)
    assert out["reminder_calls"] == 1
    assert out["prompt_tokens"] == 600
    assert out["tokens_complete"] is False
    assert out["calls_per_1000_windows"] == pytest.approx(5.0)


def test_s9_6_cost_without_any_verdict():
    out = llm_cost([], n_windows=10, n_lines=100, verified_lines=0, n_unanswered=4)
    assert (out["calls"], out["answered"], out["reminder_calls"]) == (4, 0, 0)
    assert (out["prompt_tokens"], out["completion_tokens"]) == (0, 0)
    assert out["latency_ms_median"] is None and out["latency_ms_p95"] is None
    assert out["prompt_tokens_per_verified_line"] is None
    for n_windows, n_lines in ((0, 100), (10, 0)):
        with pytest.raises(ValueError):
            llm_cost([], n_windows=n_windows, n_lines=n_lines, verified_lines=0)


def test_s9_6_tokens_per_log_line():
    out = llm_cost(JUDGED, n_windows=100, n_lines=2000, verified_lines=60)
    assert out["prompt_tokens_per_verified_line"] == pytest.approx(10.0)
    assert out["prompt_tokens_per_period_line"] == pytest.approx(0.3)
