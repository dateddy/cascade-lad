"""Routing, gate 1 and the causal replay (S9-1 to S9-4, S9-7; spec 3.5). No label anywhere."""

import dataclasses
import inspect
import json
import random

import numpy as np
import pandas as pd
import pytest
import torch

from cascadelad.detectors.deeplog import DeepLogDetector
from cascadelad.evaluation.thresholds import Decision, apply_threshold
from cascadelad.methods import cascade, llm_only
from cascadelad.methods.cascade import (
    CascadePolicy,
    Gate1,
    PeriodWindows,
    allowed_events,
    replay,
    route,
)
from cascadelad.methods.gate_baselines import routing_only_flags
from cascadelad.verifiers.judgements import Judgement
from cascadelad.verifiers.registry import RegistryPolicy, State, TemplateRegistry

A = ("7", None)
B = ("8", None)
C = ("9", None)
W = ("2", "failed <*> error")  # widened template: its id is in the train vocabulary

UNK, W_ID, KNOWN = 1, 2, 3
TAU = 0.5
VERDICTS = ("normal", "anomalous", "uncertain", None)


def win(wid, keys, digest=None, score=0.1, in_train=False):
    """One synthetic window; keys has one entry per line (None for a known line)."""
    events = [KNOWN if k is None else (UNK if k[1] is None else W_ID) for k in keys]
    return {
        "id": wid,
        "keys": list(keys),
        "events": np.asarray(events, dtype=np.int64),
        "digest": (digest or wid).encode(),
        "score": score,
        "in_train": in_train,
    }


def period(specs) -> PeriodWindows:
    n = len(specs)
    return PeriodWindows(
        group_ids=[s["id"] for s in specs],
        timestamps=np.arange(n),
        first_line=np.arange(n) * 100,
        event_ids=[s["events"] for s in specs],
        keys=[s["keys"] for s in specs],
        digests=[s["digest"] for s in specs],
        in_train=np.asarray([s["in_train"] for s in specs], dtype=bool),
    )


def decision(tau=TAU, inclusive=False) -> Decision:
    return Decision(tau, inclusive, "flag_rate", 0.01, 0.01)


class FakeScore:
    """score_fn that records its calls and always returns `value`."""

    def __init__(self, value=0.9):
        self.value = value
        self.seen: list[tuple[str, list[int]]] = []

    def __call__(self, frame: pd.DataFrame) -> np.ndarray:
        assert list(frame.columns) == ["group_id", "event_ids", "timestamp"]
        assert len(frame) == 1
        self.seen.append((frame["group_id"].iloc[0], list(frame["event_ids"].iloc[0])))
        return np.asarray([self.value])


def judgement(spec, verdict, cited=()) -> Judgement:
    """A verdict on `spec`; `cited` are 0-based line offsets."""
    groups = tuple((o,) for o in range(len(spec["keys"])))
    return Judgement(spec["id"], verdict, tuple((o,) for o in cited), groups, 1, 10, 2, 1.0)


def judge(specs, verdicts: dict) -> dict:
    """{window id: verdict} -> judgements that cite every new-template line."""
    by_id = {s["id"]: s for s in specs}
    out = {}
    for wid, verdict in verdicts.items():
        cited = [o for o, k in enumerate(by_id[wid]["keys"]) if k is not None]
        out[wid] = judgement(by_id[wid], verdict, cited)
    return out


def policy(k=3, a=3, u=3, cache=True) -> CascadePolicy:
    return CascadePolicy(RegistryPolicy(k, a, u, cited_only=True), cache)


def run(specs, judgements, pol=None, score_fn=None, dec=None, missing="error"):
    windows = period(specs)
    stored = np.asarray([s["score"] for s in specs], dtype=float)
    gate1 = Gate1(score_fn or FakeScore(), windows, stored, dec or decision())
    return replay(windows, judgements, gate1, pol or policy(), missing)


def rows(result) -> pd.DataFrame:
    return result.decisions.set_index("group_id")


def keys_json(keys) -> list:
    return [list(k) for k in keys]


def assert_same(left, right):
    pd.testing.assert_frame_equal(left.decisions, right.decisions)
    assert left.judged == right.judged
    assert left.unanswered == right.unanswered
    assert left.no_counter == right.no_counter


# ---- routing (step 2) ---------------------------------------------------------------------


def test_s9_3_flagged_or_escalated_goes_to_registry_without_verdict():
    for verdict, pol, state in [
        ("anomalous", policy(a=1), State.FLAGGED),
        ("uncertain", policy(u=1), State.ESCALATED),
    ]:
        specs = [win("w0", [A, None]), win("w1", [None, A])]
        result = run(specs, judge(specs, {"w0": verdict}), pol)
        row = rows(result).loc["w1"]
        assert result.registry.state(A) is state
        assert (row["route"], row["pred"], row["decided_by"]) == ("registry", 1, "state")
        assert row["verdict"] is None and row["judged_by"] is None
        assert json.loads(row["deciding_keys"]) == keys_json([A])
        assert np.isnan(row["gate1_score"])
        assert result.judged == ["w0"]


def test_s9_3_new_or_pending_goes_to_gate2():
    registry = TemplateRegistry(RegistryPolicy(2, 3, 3, True))
    assert route(frozenset({A}), registry) == "gate2"  # never observed
    registry.observe([A], "w0")
    assert route(frozenset({A}), registry) == "gate2"  # NEW
    registry.update([A], b"d", "normal", frozenset(), "w0")
    assert registry.state(A) is State.PENDING
    assert route(frozenset({A}), registry) == "gate2"
    assert route(frozenset({A}), None) == "gate2"

    specs = [win("w0", [A]), win("w1", [A])]
    result = run(specs, judge(specs, {"w0": "normal", "w1": "normal"}), policy(k=2))
    assert result.decisions["route"].tolist() == ["gate2", "gate2"]
    assert result.decisions["deciding_keys"].tolist() == ["[]", "[]"]


def test_s9_3_known_or_allowed_goes_to_gate1():
    registry = TemplateRegistry(RegistryPolicy(1, 3, 3, True))
    assert route(frozenset(), registry) == "gate1"
    assert route(frozenset(), None) == "gate1"

    specs = [win("w0", [A]), win("w1", [A, None]), win("w2", [None])]
    result = run(specs, judge(specs, {"w0": "normal"}), policy(k=1), FakeScore(0.1))
    table = rows(result)
    assert table["route"].tolist() == ["gate2", "gate1", "gate1"]
    assert json.loads(table.loc["w1", "deciding_keys"]) == keys_json([A])
    assert table.loc["w2", "deciding_keys"] == "[]"
    assert table["decided_by"].tolist() == ["llm", "below_threshold", "below_threshold"]


def test_s9_3_widened_template_is_routed_like_a_new_one():
    specs = [win("w0", [W, None]), win("w1", [W])]
    result = run(specs, judge(specs, {"w0": "anomalous"}), policy(a=1))
    assert result.decisions["route"].tolist() == ["gate2", "registry"]
    assert json.loads(result.decisions["deciding_keys"][1]) == keys_json([W])
    assert result.registry.state(("2", None)) is State.NEW
    assert list(result.registry.rows) == [W]


def test_s9_3_flagged_wins_over_open_template():
    specs = [win("w0", [A]), win("w1", [B, A])]
    result = run(specs, judge(specs, {"w0": "anomalous"}), policy(a=1))
    row = rows(result).loc["w1"]
    assert (row["route"], row["pred"]) == ("registry", 1)
    assert json.loads(row["deciding_keys"]) == keys_json([A])
    assert result.registry.state(B) is State.NEW
    assert result.registry.rows[B].n_verified == 0


# ---- causality (D-12a4) -------------------------------------------------------------------


def test_s9_2_registry_starts_empty_on_every_replay():
    specs = [win("w0", [A]), win("w1", [A])]
    judgements = judge(specs, {"w0": "anomalous"})
    first = run(specs, judgements, policy(a=1))
    second = run(specs, judgements, policy(a=1))
    assert_same(first, second)
    assert first.registry is not second.registry
    assert second.decisions["route"].tolist() == ["gate2", "registry"]
    assert second.registry.rows[A].anomalous == 1


def test_s9_2_verdict_changes_only_later_windows():
    specs = [win("w0", [A, None]), win("w1", [A, None])]
    score = FakeScore(0.1)
    result = run(specs, judge(specs, {"w0": "normal"}), policy(k=1), score)
    # w0 itself is routed with the registry as it was before its verdict
    assert result.decisions["route"].tolist() == ["gate2", "gate1"]
    assert result.decisions["n_deleted"].tolist() == [0, 1]
    assert [wid for wid, _ in score.seen] == ["w1"]

    result = run(specs, judge(specs, {"w0": "anomalous"}), policy(a=1))
    assert result.decisions["decided_by"].tolist() == ["llm", "state"]


def mixed_scenario():
    """Repeated templates and digests, several open templates per window, gate-1 windows."""
    specs = [
        win("w00", [A, None], "d1"),
        win("w01", [B, None], "d2"),
        win("w02", [A, B, None], "d3"),
        win("w03", [None, None], "g1", score=0.9),
        win("w04", [A, None], "d1"),
        win("w05", [B, C], "d4"),
        win("w06", [C, W], "d5"),
        win("w07", [None, None], "g1", score=0.9),
        win("w08", [A, W], "d6"),
        win("w09", [A, B, C], "d7"),
        win("w10", [W, None], "d8"),
        win("w11", [B, None], "d2"),
        win("w12", [A, None, B], "d9"),
    ]
    start = ["normal", "anomalous", "normal", "normal", "uncertain", "normal", "anomalous"]
    start += ["anomalous", "normal", "anomalous", "uncertain", "normal", "normal"]
    return specs, judge(specs, {s["id"]: v for s, v in zip(specs, start, strict=True)})


def test_s9_2_future_verdicts_do_not_change_earlier_decisions():
    specs, judgements = mixed_scenario()
    for limit in (1, 2):
        pol = policy(k=limit, a=limit, u=limit)
        base = run(specs, judgements, pol)
        changed_something = False
        for t in range(len(specs)):
            for verdict in VERDICTS:
                later = {s["id"]: verdict for s in specs[t + 1 :]}
                altered = run(specs, {**judgements, **judge(specs, later)}, pol)
                pd.testing.assert_frame_equal(
                    altered.decisions.iloc[: t + 1], base.decisions.iloc[: t + 1]
                )
                changed_something |= not altered.decisions.equals(base.decisions)
        assert changed_something  # the later verdicts do matter, so the check can fail


def test_s9_2_judgement_order_does_not_matter():
    specs, judgements = mixed_scenario()
    rng = random.Random(0)
    for limit in (1, 2, 3):
        pol = policy(k=limit, a=limit, u=limit)
        base = run(specs, judgements, pol)
        items = list(judgements.items())
        for _ in range(10):
            rng.shuffle(items)
            assert_same(run(specs, dict(items), pol), base)


def test_s9_2_unordered_windows_raise():
    specs = [win("w0", [None]), win("w1", [None])]
    good = period(specs)
    dataclasses.replace(good, timestamps=np.asarray([5, 5]))  # ties are ordered by first_line
    bad = [
        {"timestamps": np.asarray([1, 0])},
        {"first_line": np.asarray([100, 100])},
        {"first_line": np.asarray([100, 0])},
        {"group_ids": ["w0", "w0"]},
        {"keys": [[None], [None, None]]},
        {"digests": [b"x"]},
        {"in_train": np.asarray([False])},
    ]
    for change in bad:
        with pytest.raises(ValueError):
            dataclasses.replace(good, **change)


# ---- gate 1 (steps 3 and 4) ---------------------------------------------------------------


def small_deeplog(tmp_path) -> DeepLogDetector:
    cfg = {
        "name": "deeplog",
        "decision": "threshold",
        "history": 3,
        "top_g": 2,
        "num_layers": 1,
        "hidden_size": 16,
        "window_score": "min_prob",
        "end_token": False,
        "device": "cpu",
        "training": {
            "batch_size": 4,
            "eval_batch_size": 8,
            "lr": 0.05,
            "max_epochs": 3,
            "patience": 100,
            "min_delta": 0.0,
            "resume": False,
        },
    }
    train = pd.DataFrame(
        {
            "group_id": [f"g{i}" for i in range(6)],
            "event_ids": [[2, 3, 4, 5] * 4 for _ in range(6)],
            "timestamp": np.arange(6),
        }
    )
    torch.manual_seed(0)
    detector = DeepLogDetector(cfg, 6)
    detector.attach_run_dir(tmp_path)
    detector.fit(train, train)
    return detector


def test_s9_4_score_equals_deeplog_on_window_without_allowed_events(tmp_path):
    detector = small_deeplog(tmp_path)
    spec = win("w0", [None, A, None, A, None])
    spec["events"] = np.asarray([2, UNK, 3, UNK, 4])
    windows = period([spec])
    frame = pd.DataFrame({"group_id": ["w0"], "event_ids": [spec["events"]], "timestamp": [0]})
    stored = detector.score(frame)
    gate1 = Gate1(detector.score, windows, stored, decision())

    deleted = np.asarray([False, True, False, True, False])
    frame["event_ids"] = [[2, 3, 4]]
    expected = detector.score(frame)[0]
    assert expected != stored[0]
    assert gate1.score(0, deleted) == expected
    assert gate1.score(0, np.zeros(5, dtype=bool)) == stored[0]
    assert windows.event_ids[0].tolist() == [2, UNK, 3, UNK, 4]


def test_s9_4_only_changed_windows_are_rescored():
    specs = [
        win("w0", [A], score=0.111),
        win("w1", [None, None], score=0.222),
        win("w2", [A, None], score=0.333),
        win("w3", [None], score=0.444),
    ]
    score = FakeScore(0.25)
    result = run(specs, judge(specs, {"w0": "normal"}), policy(k=1), score)
    assert score.seen == [("w2", [KNOWN])]
    table = rows(result)
    assert table.loc[["w1", "w2", "w3"], "gate1_score"].tolist() == [0.222, 0.25, 0.444]
    assert np.isnan(table.loc["w0", "gate1_score"])

    score = FakeScore(0.25)
    windows = period(specs)
    gate1 = Gate1(score, windows, np.zeros(4), decision())
    deleted = np.asarray([True, False])
    assert gate1.flags(2, deleted) == (0.25, False)
    assert gate1.score(2, deleted) == 0.25
    assert len(score.seen) == 1


def test_s9_4_emptied_window_scores_zero_and_is_not_flagged():
    def no_call(frame):
        raise AssertionError("an emptied window must not be scored")

    specs = [win("w0", [A]), win("w1", [A, A], score=1.0), win("w2", [None], score=0.0)]
    judgements = judge(specs, {"w0": "normal", "w2": "anomalous"})
    at_zero = decision(tau=0.0, inclusive=True)
    result = run(specs, judgements, policy(k=1), no_call, at_zero)
    row = rows(result).loc["w1"]
    assert (row["gate1_score"], row["pred"], row["decided_by"]) == (0.0, 0, "below_threshold")
    assert row["emptied"] and row["n_deleted"] == 2
    # a window that is not emptied but scores 0 is flagged by the inclusive threshold
    assert rows(result).loc["w2", "pred"] == 1
    assert not rows(result).loc["w2", "emptied"]

    gate1 = Gate1(no_call, period(specs), np.ones(3), at_zero)
    assert gate1.flags(1, np.asarray([True, True])) == (0.0, False)


def test_s9_4_widened_allowed_events_are_kept():
    specs = [
        win("w0", [A, W]),
        win("w1", [A, W, None], score=0.1),
        win("w2", [W, W], score=0.2),
    ]
    score = FakeScore(0.3)
    result = run(specs, judge(specs, {"w0": "normal"}), policy(k=1), score)
    assert result.registry.state(W) is State.ALLOWED
    assert allowed_events(specs[1]["keys"], result.registry).tolist() == [True, False, False]
    assert score.seen == [("w1", [W_ID, KNOWN])]
    table = rows(result)
    assert table.loc["w2", ["n_deleted", "gate1_score"]].tolist() == [0, 0.2]
    assert json.loads(table.loc["w1", "deciding_keys"]) == keys_json([W, A])


def test_s9_4_filter_clears_gate1_flag():
    specs = [
        win("w0", [None], score=0.9, in_train=True),
        win("w1", [None], score=0.9),
        win("w2", [A], score=0.9, in_train=True),
    ]
    result = run(specs, judge(specs, {"w1": "anomalous", "w2": "anomalous"}))
    table = rows(result)
    assert table["decided_by"].tolist() == ["filter", "llm", "llm"]
    assert table["pred"].tolist() == [0, 1, 1]  # the filter never clears a new-template window
    assert result.judged == ["w1", "w2"]


def test_s9_1_gate1_verdict_never_updates_registry():
    specs = [win("w0", [A]), win("w1", [A, None], score=0.1)]
    result = run(specs, judge(specs, {"w0": "normal", "w1": "anomalous"}), policy(k=1, a=1))
    row = result.registry.rows[A]
    assert rows(result).loc["w1", ["route", "decided_by", "pred"]].tolist() == ["gate1", "llm", 1]
    assert (row.state, row.normal, row.anomalous, row.n_verified) == (State.ALLOWED, 1, 0, 1)
    assert result.judged == ["w0", "w1"]
    assert result.no_counter == {}


# ---- cache (step 5) -----------------------------------------------------------------------


def test_s9_2_cache_hit_uses_first_verdict_and_counts_no_call():
    specs = [win("w0", [A], "d"), win("w1", [A], "d")]
    judgements = judge(specs, {"w0": "normal", "w1": "anomalous"})
    result = run(specs, judgements)
    row = rows(result).loc["w1"]
    assert (row["pred"], row["decided_by"], row["verdict"]) == (0, "cache", "normal")
    assert row["judged_by"] == "w0" and row["own_verdict_differs"]
    assert result.judged == ["w0"]
    assert result.registry.rows[A].n_verified == 1
    assert result.registry.rows[A].normal == 1

    off = run(specs, judgements, policy(cache=False))
    assert off.judged == ["w0", "w1"]
    assert off.decisions["pred"].tolist() == [0, 1]
    assert off.registry.rows[A].n_verified == 2

    # a format error is not cached: the next window reads its own verdict and costs a call
    broken = run(specs, judge(specs, {"w0": None, "w1": "normal"}))
    assert broken.judged == ["w0", "w1"]
    assert broken.decisions["decided_by"].tolist() == ["llm", "llm"]
    assert broken.no_counter == {"format_error": 1}

    # gate 1 has its own cache on n(S), with the same rules
    flagged = [win("g0", [None], "d", score=0.9), win("g1", [None], "d", score=0.9)]
    hit = run(flagged, judge(flagged, {"g0": "normal", "g1": "anomalous"}))
    assert hit.decisions["decided_by"].tolist() == ["llm", "cache"]
    assert hit.decisions["pred"].tolist() == [0, 0]
    assert hit.judged == ["g0"]
    assert run(flagged, {}, missing="keep_flag").unanswered == ["g0"]
    uncached = run(flagged, {}, policy(cache=False), missing="keep_flag")
    assert uncached.unanswered == ["g0", "g1"]
    assert uncached.decisions["pred"].tolist() == [1, 1]


def test_s9_2_cache_with_many_templates_hits_on_any_open_one():
    many = [(str(100 + n), None) for n in range(44)] + [A]

    def same_n(wid, new):  # equal n(S) means an equal number of lines
        return win(wid, new + [None] * (45 - len(new)), "d")

    specs = [
        same_n("w0", [A]),
        same_n("w1", [B]),
        same_n("w2", [C, B, A]),
        same_n("w3", [C]),
        same_n("w4", many),
        same_n("w5", [many[0]]),
    ]
    result = run(specs, judge(specs, {"w0": "normal", "w1": "uncertain"}))
    table = rows(result)
    assert result.judged == ["w0", "w1"]
    # A was judged before B, so A's verdict wins in w2 and is stored for C as well
    assert table.loc[["w2", "w3", "w4", "w5"], "judged_by"].tolist() == ["w0"] * 4
    assert table.loc[["w2", "w3", "w4", "w5"], "pred"].tolist() == [0] * 4
    assert result.registry.rows[C].normal == 1
    assert len(result.registry.rows) == 47

    # "judged first" whatever order the open keys are looked up in: the last window is the
    # same in both judging orders, so taking the first hit is wrong in one of the two
    for n in range(10):
        x, y = (f"x{n}", None), (f"y{n}", None)
        for first, second in ((x, y), (y, x)):
            specs = [
                win("p0", [first, None], "p"),
                win("p1", [second, None], "p"),
                win("p2", [x, y], "p"),
            ]
            result = run(specs, judge(specs, {"p0": "normal", "p1": "uncertain"}))
            assert result.judged == ["p0", "p1"]
            assert rows(result).loc["p2", "judged_by"] == "p0"


def test_s9_2_cached_citation_uses_offsets_of_this_window():
    specs = [win("w0", [A, B], "d"), win("w1", [B, A], "d")]
    result = run(specs, {"w0": judgement(specs[0], "anomalous", cited=[0])}, policy(a=2))
    assert result.judged == ["w0"]
    assert result.registry.rows[A].anomalous == 1
    assert result.registry.rows[B].anomalous == 1  # offset 0 is B in w1


def test_s9_2_missing_gate2_verdict_raises():
    specs = [win("w0", [A]), win("w1", [B])]
    for on_missing in ("keep_flag", "error"):
        with pytest.raises(ValueError, match="w1"):
            run(specs, judge(specs, {"w0": "normal"}), missing=on_missing)


def test_s9_2_missing_gate1_verdict_follows_the_policy():
    specs = [win("w0", [None], score=0.9)]
    result = run(specs, {}, missing="keep_flag")
    row = rows(result).loc["w0"]
    assert (row["pred"], row["decided_by"], row["verdict"]) == (1, "unverified", None)
    assert result.unanswered == ["w0"] and result.judged == []
    with pytest.raises(ValueError, match="w0"):
        run(specs, {}, missing="error")
    quiet = [win("w0", [None], score=0.1)]
    with pytest.raises(ValueError, match="on_missing_gate1"):
        run(quiet, {}, missing="drop")


# ---- fake verifiers (S9-7) ----------------------------------------------------------------


def fake_llm_scenario():
    """Widened and multi-template windows, gate-1 windows flagged, filtered and quiet."""
    many = [(str(100 + n), None) for n in range(45)]
    specs = []
    for n in range(5):
        specs += [
            win(f"a{n}", [A, None], f"a{n}"),
            win(f"w{n}", [W, None], f"w{n}"),
            win(f"m{n}", many + [B], f"m{n}"),
            win(f"mix{n}", [A, W, B], f"mix{n % 2}"),
            win(f"g{n}", [None, None], f"g{n % 2}", score=0.9),
            win(f"f{n}", [None], f"f{n}", score=0.9, in_train=True),
            win(f"q{n}", [None], f"q{n}", score=0.1),
        ]
    return specs


def routing_only(specs) -> np.ndarray:
    has_new = np.asarray([any(k is not None for k in s["keys"]) for s in specs])
    gate1 = apply_threshold([s["score"] for s in specs], TAU)
    return routing_only_flags(has_new, gate1, np.asarray([s["in_train"] for s in specs]))


def fake_judgements(specs, verdict, cite=True) -> dict:
    if cite:
        return judge(specs, {s["id"]: verdict for s in specs})
    return {s["id"]: judgement(s, verdict) for s in specs}


def test_s9_7_llm_always_anomalous_equals_routing_only():
    specs = fake_llm_scenario()
    for cite in (True, False):
        result = run(specs, fake_judgements(specs, "anomalous", cite))
        np.testing.assert_array_equal(result.decisions["pred"], routing_only(specs))
        if cite:
            assert {result.registry.state(k) for k in (A, B, W)} == {State.FLAGGED}
            assert "state" in set(result.decisions["decided_by"])
    assert result.no_counter["no_cited_open_template"] > 0
    assert all(row.anomalous == 0 for row in result.registry.rows.values())


def test_s9_7_llm_always_normal_flags_nothing():
    specs = fake_llm_scenario()
    result = run(specs, fake_judgements(specs, "normal"))
    assert result.decisions["pred"].tolist() == [0] * len(specs)
    assert result.registry.state(A) is State.ALLOWED


def test_s9_7_llm_always_uncertain_escalates_and_equals_routing_only():
    specs = fake_llm_scenario()
    result = run(specs, fake_judgements(specs, "uncertain"))
    np.testing.assert_array_equal(result.decisions["pred"], routing_only(specs))
    assert {result.registry.state(k) for k in (A, B, W)} == {State.ESCALATED}
    assert "state" in set(result.decisions["decided_by"])


def test_s9_7_llm_always_format_error_equals_routing_only_and_leaves_registry_new():
    specs = fake_llm_scenario()
    result = run(specs, fake_judgements(specs, None))
    np.testing.assert_array_equal(result.decisions["pred"], routing_only(specs))
    for row in result.registry.rows.values():
        assert (row.state, row.normal, row.anomalous, row.uncertain) == (State.NEW, 0, 0, 0)
    assert result.no_counter == {"format_error": result.no_counter["format_error"]}
    assert len(result.judged) == sum(routing_only(specs))  # nothing is cached


def test_s9_7_no_registry_uses_each_verdict_once():
    specs = [win(f"w{n}", [A, None], f"d{n}") for n in range(8)]
    verdicts = ["normal", "anomalous"] * 4
    judgements = judge(specs, {s["id"]: v for s, v in zip(specs, verdicts, strict=True)})
    result = run(specs, judgements, CascadePolicy(None, cache=True))
    assert result.registry is None
    assert result.judged == [s["id"] for s in specs]
    assert result.decisions["route"].tolist() == ["gate2"] * 8
    assert result.decisions["pred"].tolist() == [0, 1] * 4
    assert result.no_counter == {}

    repeat = [win("r0", [A], "d"), win("r1", [B], "d")]
    cached = run(repeat, judge(repeat, {"r0": "normal"}), CascadePolicy(None, cache=True))
    assert cached.judged == ["r0"]
    assert cached.decisions["decided_by"].tolist() == ["llm", "cache"]


# ---- no label -----------------------------------------------------------------------------


def test_s9_3_no_label_argument():
    names = []
    for module in (cascade, llm_only):
        for name, obj in vars(module).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != module.__name__:
                continue
            if inspect.isfunction(obj):
                names += list(inspect.signature(obj).parameters)
                continue
            if dataclasses.is_dataclass(obj):
                names += [f.name for f in dataclasses.fields(obj)]
            for attr, member in vars(obj).items():
                if inspect.isfunction(member) and (attr == "__init__" or attr[0] != "_"):
                    names += list(inspect.signature(member).parameters)
    assert {"windows", "judgements", "group_ids"} <= set(names)
    assert not [n for n in names if "label" in n.lower()]
