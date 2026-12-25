"""S9-7: replay evaluation with validation labels, on a small synthetic replay run.

Windows (keys: offset -> new template; y: window label; four lines each). Days: w0-w4 on the
3rd, w5-w9 on the 4th, w10-w14 on the 5th of June. F, A, E end ALLOWED; B, D, G FLAGGED;
C (widened) ESCALATED; H (widened) stays PENDING after a format error.

  id   keys              line labels  y   main policy (k3_a3)
  w0   0:A 2:F           0000         0   gate2 llm normal            pred 0
  w1   1:A               0001         1   gate2 llm anomalous         pred 1
  w2   0:B               0000         0   gate2 llm uncertain         pred 1
  w3   0:B 1:G 3:C       0101         1   state (B, C, G)             pred 1
  w4   2:C   widened     0000         0   state (C)                   pred 1
  w5   1:A               0010         1   gate1 filter (A)            pred 0
  w6   0:E 1:E           1000         1   gate1 below threshold (E)   pred 0
  w7   0:D               0000         0   state (D)                   pred 1
  w8   -                 0000         0   gate1 below threshold       pred 0
  w9   -                 1100         1   gate1 llm anomalous         pred 1
  w10  -                 0000         0   gate1 llm anomalous         pred 1
  w11  -                 0010         1   gate1 below threshold       pred 0
  w12  0:A 2:C           0010         1   gate2 llm anomalous         pred 1
  w13  0:B               0000         0   gate2 cache uncertain (w2)  pred 1
  w14  0:H   widened     0000         0   gate2 llm format error      pred 1
"""

import json
import logging
import math

import numpy as np
import pandas as pd
import pytest
from test_llm_pilot import compose_cfg

from cascadelad.data.prepare import processed_key
from cascadelad.evaluation import cascade_eval
from cascadelad.evaluation.metrics import paired_bootstrap_diff
from cascadelad.utils.run import setup_logging

SEEDS = [0, 1, 2]
IDS = [f"w{i}" for i in range(15)]
DAYS = [3] * 5 + [4] * 5 + [5] * 5
A, B, D, E, F, G = (("1", None), ("2", None), ("4", None), ("5", None), ("6", None), ("7", None))
C, H = ("3", "c <*>"), ("8", "h <*>")
KEYS = {
    "w0": {0: A, 2: F},
    "w1": {1: A},
    "w2": {0: B},
    "w3": {0: B, 1: G, 3: C},
    "w4": {2: C},
    "w5": {1: A},
    "w6": {0: E, 1: E},
    "w7": {0: D},
    "w12": {0: A, 2: C},
    "w13": {0: B},
    "w14": {0: H},
}
WIDENED_ONLY = {"w4", "w14"}
LINE_LABELS = ["0000", "0001", "0000", "0101", "0000", "0010", "1000", "0000", "0000", "1100",
               "0000", "0010", "0010", "0000", "0000"]  # fmt: skip
LABELS = [int("1" in line) for line in LINE_LABELS]
KEYWORD = [int(i in ("w1", "w3", "w9")) for i in IDS]

# the verdict of each window that any policy sends to the LLM
VERDICTS = {
    "w0": "normal", "w1": "anomalous", "w2": "uncertain", "w3": "anomalous", "w4": "normal",
    "w5": "normal", "w6": "anomalous", "w7": "normal", "w9": "anomalous", "w10": "anomalous",
    "w12": "anomalous", "w13": "uncertain", "w14": None,
}  # fmt: skip
# cited prompt lines, as groups of offsets; w3 and w13 are never called by the main policy
CITED = {"w1": [[1], [3]], "w3": [[0]], "w9": [[0, 1], [2]], "w10": [[0]]}


def llm(route, verdict, judged_by=None, by="llm"):
    pred = 0 if verdict == "normal" else 1
    return {"route": route, "decided_by": by, "verdict": verdict, "pred": pred,
            "judged_by": judged_by}  # fmt: skip


def state(*deciding):
    return {"route": "registry", "decided_by": "state", "pred": 1, "deciding": deciding}


def no_call(by, *deciding):
    return {"route": "gate1", "decided_by": by, "pred": 0, "deciding": deciding}


MAIN = {
    "w0": llm("gate2", "normal"),
    "w1": llm("gate2", "anomalous"),
    "w2": llm("gate2", "uncertain"),
    "w3": state(B, C, G),
    "w4": state(C),
    "w5": no_call("filter", A),
    "w6": no_call("below_threshold", E),
    "w7": state(D),
    "w8": no_call("below_threshold"),
    "w9": llm("gate1", "anomalous"),
    "w10": llm("gate1", "anomalous"),
    "w11": no_call("below_threshold"),
    "w12": llm("gate2", "anomalous"),
    "w13": llm("gate2", "uncertain", judged_by="w2", by="cache"),
    "w14": llm("gate2", None),
}
# k3_a1: w5 and w7 are verified (normal) instead of being decided without a call
A1 = {**MAIN, "w5": llm("gate2", "normal"), "w7": llm("gate2", "normal")}
NO_REGISTRY = {
    i: MAIN[i] if i in ("w8", "w11") else llm("gate1" if i in ("w9", "w10") else "gate2", v)
    for i in IDS
    for v in [VERDICTS.get(i)]
}
POLICIES = {"k3_a3": MAIN, "k3_a1": A1, "no_registry": NO_REGISTRY}
REGISTRY = {A: "ALLOWED", B: "FLAGGED", C: "ESCALATED", D: "FLAGGED", E: "ALLOWED",
            F: "ALLOWED", G: "FLAGGED", H: "PENDING"}  # fmt: skip
COUNT_NAMES = ("n_registry", "n_gate2", "n_gate1", "n_cache", "n_filter", "n_unverified",
               "n_shortened", "n_emptied", "n_own_verdict_differs")  # fmt: skip
COST = {
    "registry_cache": {"seed0": {"calls": 7, "latency_ms_p95": None}},
    "llm_only": {"calls": 15, "prompt_tokens": None, "available": False},
    "no_counter": {"seed0": {"format_error": 1}},
}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def routed(window_id, seed):
    """routing-only flags: every new-template window, w9, w10, and w8 for seed 1 only."""
    return int(window_id in KEYS or window_id in ("w9", "w10") or (window_id == "w8" and seed == 1))


def build(root, policies=POLICIES, labels=LINE_LABELS):
    """Replay run dir in the step-5 file format, plus the D_val+ label file."""
    replay, processed = root / "runs" / "replay", root / "processed" / "key"
    replay.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    decisions, calls = [], []
    for name, rows in policies.items():
        for seed in SEEDS:
            position = 0
            for window_id in IDS:
                row = rows[window_id]
                judged_by = row.get("judged_by") or (window_id if "verdict" in row else None)
                decisions.append(
                    {
                        "policy": name,
                        "seed": seed,
                        "group_id": window_id,
                        "pred": row["pred"],
                        "route": row["route"],
                        "decided_by": row["decided_by"],
                        "verdict": row.get("verdict"),
                        "judged_by": judged_by,
                        "own_verdict_differs": False,
                        "deciding_keys": json.dumps([list(k) for k in row.get("deciding", ())]),
                        "n_deleted": 0,
                        "emptied": False,
                        "gate1_score": np.nan,
                    }
                )
                if row["decided_by"] == "llm":
                    calls.append(
                        {
                            "policy": name,
                            "seed": seed,
                            "position": position,
                            "group_id": window_id,
                            "answered": True,
                        }  # fmt: skip
                    )
                    position += 1
    pd.DataFrame(decisions).to_parquet(replay / "decisions.parquet", index=False)
    pd.DataFrame(calls).to_parquet(replay / "calls.parquet", index=False)
    pd.DataFrame(
        [
            {"policy": name, "drain_id": key[0], "text": key[1], "state": state_}
            for name in policies
            if name != "no_registry"
            for key, state_ in REGISTRY.items()
        ]
    ).to_parquet(replay / "registry.parquet", index=False)
    stamps = [pd.Timestamp(2005, 6, day, 0, 0, i) for i, day in enumerate(DAYS)]
    pd.DataFrame(
        {
            "group_id": IDS,
            "timestamp": stamps,
            "n_new": [len(set(KEYS.get(i, {}).values())) for i in IDS],
            "widened_only": [i in WIDENED_ONLY for i in IDS],
            "in_train": [i == "w5" for i in IDS],
            "keyword": KEYWORD,
            **{f"routing_only_seed{s}": [routed(i, s) for i in IDS] for s in SEEDS},
        }
    ).to_parquet(replay / "windows.parquet", index=False)
    pd.DataFrame(
        [
            {"group_id": i, "offset": offset, "drain_id": key[0], "text": key[1]}
            for i, lines in KEYS.items()
            for offset, key in lines.items()
        ]
    ).to_parquet(replay / "template_lines.parquet", index=False)
    write_jsonl(
        replay / "judgements.jsonl",
        [
            {
                "id": i,
                "verdict": verdict,
                "cited": CITED.get(i, []),
                "new_lines": [[offset] for offset in KEYS.get(i, {})],
                "calls": 1,
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "latency_ms": 5.0,
            }
            for i, verdict in VERDICTS.items()
        ],
    )
    # distinctive numbers: shortened and emptied must be these, copied per policy and seed
    counts = {**dict.fromkeys(COUNT_NAMES, 0), "n_shortened": 41, "n_emptied": 37}
    metrics = {
        "period": "validation",
        "dataset": "bgl",
        "seeds": SEEDS,
        "main": "k3_a3",
        "policies": {name: {f"seed{s}": counts for s in SEEDS} for name in policies},
        "cost": COST,
    }
    (replay / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    pd.DataFrame(
        {
            "group_id": IDS,
            "label": [int("1" in line) for line in labels],
            "line_labels": [[int(c) for c in line] for line in labels],
        }
    ).to_parquet(processed / "val.parquet", index=False)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """run(**build kwargs) builds the inputs, evaluates, returns (metrics, details)."""
    monkeypatch.setattr(cascade_eval, "processed_key", lambda cfg: "key")
    cfg = compose_cfg("evaluate_replay_bgl_val")
    cfg["paths"].update(runs_dir=str(tmp_path / "runs"), processed_dir=str(tmp_path / "processed"))
    cfg["cascade_eval"]["replay_run"] = "replay"
    cfg["evaluation"]["bootstrap"]["n_resamples"] = 40
    run_dir = tmp_path / "out"
    run_dir.mkdir()
    logger = setup_logging(run_dir)

    def read(name):
        def reject(constant):
            raise AssertionError(f"{name} holds {constant}")

        text = (run_dir / name).read_text(encoding="utf-8")
        return json.loads(text, parse_constant=reject)

    def run(prepare=True, **kwargs):
        if prepare:
            build(tmp_path, **kwargs)
        cascade_eval.run(cfg, run_dir, logger)
        return read("metrics.json"), read("details.json")

    run.cfg = cfg
    run.log = lambda: (run_dir / "run.log").read_text(encoding="utf-8")
    yield run
    for handler in list(logging.getLogger("cascadelad").handlers):
        handler.close()
        logging.getLogger("cascadelad").removeHandler(handler)
    logging.getLogger("cascadelad").propagate = True


def counts(row):
    return {k: row[k] for k in ("tp", "fp", "fn", "tn")}


def lost(view):
    return (view["n_anomalous"], view["n_normal"], view["fp_cleared"], view["tp_lost"])


def test_s9_7_stage2_counts_hand_value(setup):
    metrics, details = setup()
    main = details["systems"]["k3_a3"]
    # anomalous w1 w3 w5 w6 w9 w11 w12; flagged w1 w2 w3 w4 w7 w9 w10 w12 w13 w14
    assert counts(main["seed0"]["detection"]) == {"tp": 4, "fp": 6, "fn": 3, "tn": 2}
    assert main["seed0"]["detection"]["f1"] == pytest.approx(8 / 17)
    # routing-only flags of seed 0: all but w8, w11. Cleared normal w0; lost w5, w6.
    view = main["seed0"]["flagged"]
    assert lost(view) == (6, 7, 1, 2)
    assert view["spec_flag"] == pytest.approx(1 / 7)
    assert view["rec_flag"] == pytest.approx(4 / 6)
    assert view["j"] == pytest.approx(1 / 7 + 4 / 6 - 1)
    # seed 1 also routes w8 (normal, passed by the system)
    assert lost(main["seed1"]["flagged"]) == (6, 8, 2, 2)
    # new-template windows only: w9, w10 drop out
    new = main["seed0"]["new_template"]
    assert lost(new) == (5, 6, 1, 2)
    assert new["j"] == pytest.approx(1 / 6 + 3 / 5 - 1)
    assert lost(main["seed1"]["new_template"]) == (5, 6, 1, 2)
    mean = metrics["validation"]["systems"]["k3_a3"]["flagged"]
    assert mean["fp_cleared"] == pytest.approx(4 / 3)
    # stage 1: route gate1 = w5 w6 w8 w9 w10 w11, of which w5 w9 w10 were above the threshold
    stage1 = main["seed0"]["stage1"]
    assert (stage1["n_gate1"], stage1["n_gate1_flagged"]) == (6, 3)
    assert stage1["gate1_flag_rate"] == pytest.approx(0.5)
    assert (stage1["n_gate2"], stage1["n_registry"]) == (6, 3)
    assert stage1["gate2_share"] == pytest.approx(6 / 15)
    assert stage1["registry_share"] == pytest.approx(3 / 15)
    assert stage1["n_gate2_widened_only"] == 1  # w14; w4 is widened only but decided by state
    assert metrics["validation"]["n_anomalous"] == 7
    assert metrics["validation"]["n_new_template"] == 11


def test_s9_7_verdict_shares_and_format_error_rate(setup):
    _, details = setup()
    seed = details["systems"]["k3_a3"]["seed0"]
    # called: w0 w1 w2 w9 w10 w12 w14; the judgements of w3, w5, w13... are not this policy's calls
    shares = seed["verdicts"]
    assert {name: v["count"] for name, v in shares.items()} == {
        "normal": 1, "anomalous": 4, "uncertain": 1, "none": 1}  # fmt: skip
    assert shares["anomalous"]["share"] == pytest.approx(4 / 7)
    assert shares["anomalous"]["anomaly_rate"] == pytest.approx(3 / 4)  # w10 is normal
    assert shares["normal"]["anomaly_rate"] == 0.0
    assert seed["n_format_errors"] == 1
    assert seed["format_error_rate"] == pytest.approx(1 / 7)


def test_s9_7_evidence_precision_and_hit_at_k_hand_value(setup):
    _, details = setup()
    llm_ = details["systems"]["k3_a3"]["seed0"]["explanation"]["llm"]
    # called anomalous: w1 (1 of 2 cited), w9 (1 of 2), w10 (0 of 1), w12 (cites nothing)
    assert llm_["n_anomalous_verdicts"] == 4
    assert llm_["n_without_citation"] == 1
    assert llm_["evidence_precision"] == pytest.approx((1 / 2 + 1 / 2 + 0) / 3)
    # true positives w1, w9, w12; w1 has its anomalous line second
    assert llm_["n_true_positives"] == 3
    assert llm_["hit_at_1"] == pytest.approx(1 / 3)
    assert llm_["hit_at_3"] == pytest.approx(2 / 3)


def test_s9_7_trivial_explainer_uses_new_template_lines(setup):
    _, details = setup()
    trivial = details["systems"]["k3_a3"]["seed0"]["explanation"]["trivial"]
    # same windows: w1 new lines [1] (normal), w12 [0], [2] (second anomalous), w9, w10 none
    assert trivial["n_anomalous_verdicts"] == 4
    assert trivial["n_without_citation"] == 2
    assert trivial["evidence_precision"] == pytest.approx((0 + 1 / 2) / 2)
    assert trivial["n_true_positives"] == 3
    assert trivial["hit_at_1"] == 0.0
    assert trivial["hit_at_3"] == pytest.approx(1 / 3)


def test_s9_7_template_states_and_wrong_states_hand_value(setup):
    metrics, details = setup()
    registry = details["registry"]["k3_a3"]
    assert registry["states"] == {
        "NEW": 0, "PENDING": 1, "ALLOWED": 3, "FLAGGED": 3, "ESCALATED": 1}  # fmt: skip
    # A: windows w1, w5, w12 are anomalous, its own lines are not; E: own line in w6; F: clean
    wrong = registry["wrong_allowed"]
    assert (wrong["count"], wrong["n_own_line_anomalous"]) == (2, 1)
    assert [t["drain_id"] for t in wrong["templates"]] == ["1", "5"]
    # B and D have no anomalous line of their own (w3 is anomalous, but not on B's line); G has
    assert registry["wrong_flagged"]["count"] == 2
    assert [t["drain_id"] for t in registry["wrong_flagged"]["templates"]] == ["2", "4"]
    assert metrics["validation"]["registry"] == registry
    assert sum(details["registry"]["no_registry"]["states"].values()) == 0


def test_s9_7_damage_counts_only_windows_without_a_call(setup):
    metrics, details = setup()
    damage = details["systems"]["k3_a3"]["seed0"]["damage"]
    # false alarms of a state: w4, w7 (w3 is anomalous; w2, w10, w13, w14 had verdicts)
    # missed: w5, w6 (w11 has no new template)
    assert (damage["false_alarms"], damage["missed"]) == (2, 2)
    assert damage["by_state"] == {
        "ALLOWED": {"false_alarms": 0, "missed": 2},
        "FLAGGED": {"false_alarms": 1, "missed": 0},
        "ESCALATED": {"false_alarms": 1, "missed": 0},
    }
    by_template = {t["drain_id"]: (t["false_alarms"], t["missed"]) for t in damage["by_template"]}
    assert by_template == {"3": (1, 0), "4": (1, 0), "1": (0, 1), "5": (0, 1)}
    assert metrics["validation"]["damage"]["mean"]["missed"] == 2
    # the same window decided by a verdict is not damage of a state
    verified = {**POLICIES, "k3_a3": {**MAIN, "w5": llm("gate1", "normal")}}
    _, details = setup(policies=verified)
    assert details["systems"]["k3_a3"]["seed0"]["damage"]["missed"] == 1


def test_s9_7_leave_out_largest_groups(setup):
    _, details = setup()
    rows = details["leave_one_group_out"]
    # N(S) groups: {A} = w1, w5; {B} = w2, w13; then singletons by first window
    assert [r["n_removed"] for r in rows] == [2, 2, 1, 1, 1]
    assert [r["new_templates"] for r in rows[:3]] == [
        [["1", None]], [["2", None]], [["1", None], ["6", None]]]  # fmt: skip
    assert [r["n_anomalous_removed"] for r in rows[:2]] == [2, 0]
    assert set(rows[0]["systems"]) == {"k3_a3", "no_registry", "routing_only", "keyword"}
    first, second = (rows[n]["systems"]["k3_a3"]["seed0"] for n in (0, 1))
    # without w1, w5: tp 3 (w3 w9 w12), fp 6, fn 2; flagged view loses only w6 of 4 anomalies
    assert first["f1"] == pytest.approx(6 / 14)
    assert first["j"] == pytest.approx(1 / 7 + 3 / 4 - 1)
    # without w2, w13: tp 4, fp 4, fn 3; 5 normals flagged by routing, w0 cleared
    assert second["f1"] == pytest.approx(8 / 15)
    assert second["j"] == pytest.approx(1 / 5 + 4 / 6 - 1)
    assert rows[0]["systems"]["routing_only"]["seed0"]["j"] == pytest.approx(0.0)
    # keyword without w1, w5: flags w3, w9 of anomalies w3 w6 w9 w12, and no normal
    assert rows[0]["systems"]["keyword"]["seed0"]["f1"] == pytest.approx(4 / 7)


def test_s9_7_uncertain_as_normal_sensitivity_row(setup):
    metrics, details = setup()
    row = details["systems"]["k3_a3"]["seed0"]["sensitivity"]
    # w2 (llm) and w13 (cache) turn normal; the ESCALATED windows w3, w4 and the format error stay
    assert row["n_flipped"] == 2
    assert counts(row) == {"tp": 4, "fp": 4, "fn": 3, "tn": 4}
    assert metrics["validation"]["systems"]["k3_a3"]["sensitivity"]["fp"] == 4
    assert "k3_a3 (sensitivity: uncertain as normal)" in setup.log()


def test_s9_7_control_rows_present(setup):
    metrics, details = setup()
    systems = metrics["validation"]["systems"]
    assert set(systems) == {"k3_a3", "k3_a1", "no_registry", "routing_only", "keyword"}
    # routing-only seed 0 flags all but w8, w11: every normal it flags is a false positive
    assert counts(details["systems"]["routing_only"]["seed0"]["detection"]) == {
        "tp": 6, "fp": 7, "fn": 1, "tn": 1}  # fmt: skip
    assert systems["routing_only"]["flagged"]["j"] == pytest.approx(0.0)
    keyword = details["systems"]["keyword"]
    assert counts(keyword["seed0"]["detection"]) == {"tp": 3, "fp": 0, "fn": 4, "tn": 8}
    assert lost(keyword["seed0"]["flagged"]) == (6, 7, 7, 3)
    assert lost(keyword["seed1"]["flagged"]) == (6, 8, 8, 3)  # seed 1's routing adds w8
    for name in ("routing_only", "keyword"):
        assert f"| {name} |" in setup.log()


def test_s9_7_paired_differences_match_metrics_module(setup):
    metrics, details = setup()
    days = np.array([f"2005-06-0{d}" for d in DAYS], dtype="datetime64[D]")
    boot = setup.cfg["evaluation"]["bootstrap"]
    draw = (boot["n_resamples"], boot["seed"], boot["ci_level"], None)
    main = [MAIN[i]["pred"] for i in IDS]
    others = {
        "vs_routing_only": [routed(i, 1) for i in IDS],
        "vs_keyword": KEYWORD,
        "vs_no_registry": [NO_REGISTRY[i]["pred"] for i in IDS],
    }
    paired = metrics["validation"]["paired_f1"]
    assert set(paired) == set(others)
    for name, other in others.items():
        expected = paired_bootstrap_diff(LABELS, main, other, "f1", *draw, days)
        got = paired[name]["seed1"]
        assert (got["diff"], got["ci_low"], got["ci_high"]) == pytest.approx(expected)
    # J, k3_a3 minus k3_a1, on the new-template windows only
    mask = np.array([i in KEYS for i in IDS])
    y, a, b = (np.asarray(v)[mask] for v in (LABELS, main, [A1[i]["pred"] for i in IDS]))
    expected = paired_bootstrap_diff(y, a, b, "j", *draw, days[mask])
    got = metrics["validation"]["paired_j"]["k3_a3_vs_k3_a1"]
    assert got["diff"] == pytest.approx((1 / 6 + 3 / 5) - (2 / 6 + 3 / 5))
    seed0 = got["seed0"]
    assert (seed0["diff"], seed0["ci_low"], seed0["ci_high"]) == pytest.approx(expected)
    assert details["paired_j"] == metrics["validation"]["paired_j"]


def test_s9_4_emptied_and_shortened_windows_in_eval_section(setup):
    metrics, _ = setup()
    stage1 = metrics["validation"]["systems"]["k3_a3"]["stage1"]
    assert (stage1["n_shortened"], stage1["n_emptied"]) == (41, 37)
    section = setup.log().split("[eval]", 1)[1].split("[outputs]", 1)[0]
    table = section.split("stage 1:", 1)[1].split("\n\n", 1)[0]
    header, row = (
        [c.strip() for c in line.split("|")[1:-1]]
        for line in table.strip().splitlines()
        if line.startswith(("| system", "| k3_a3 | 0 "))
    )
    cells = dict(zip(header, row, strict=True))
    assert (cells["shortened"], cells["emptied"]) == ("41", "37")


def test_s9_6_cost_is_copied_from_replay_run(setup):
    metrics, _ = setup()
    assert metrics["cost"] == COST
    assert metrics["inputs"] == {"replay_run": "replay"}
    assert metrics["period"] == "validation"


def test_s9_7_undefined_values_become_null(setup):
    # no anomalous window at all: no recall side, no J, no Hit@k
    metrics, details = setup(labels=["0000"] * 15)
    main = metrics["validation"]["systems"]["k3_a3"]
    assert main["flagged"]["j"] is None and main["new_template"]["j"] is None
    assert main["explanation"]["llm"]["hit_at_1"] is None
    assert metrics["validation"]["paired_j"]["k3_a3_vs_k3_a1"]["diff"] is None
    assert details["leave_one_group_out"][0]["systems"]["k3_a3"]["seed0"]["j"] is None


def test_s9_7_labels_read_only_after_id_checks(setup, tmp_path, monkeypatch):
    build(tmp_path)
    replay = tmp_path / "runs" / "replay"
    real_read, reads = pd.read_parquet, []

    def spy(source, *args, **kwargs):
        reads.append((str(source), kwargs.get("columns")))
        return real_read(source, *args, **kwargs)

    def label_reads():
        return [
            source
            for source, columns in reads
            if source.endswith("val.parquet") or {"label", "line_labels"} & set(columns or ())
        ]

    def rewrite(name, change):
        path = replay / name
        original = path.read_bytes()
        if name.endswith(".parquet"):
            change(real_read(path)).to_parquet(path, index=False)
        else:
            path.write_text(json.dumps(change(json.loads(original))), encoding="utf-8")
        return path, original

    def drop_first(column, value):
        return lambda f: f.drop(f.index[f[column] == value][0])

    def drop_policy_seed(f):
        return f[~((f["policy"] == "k3_a1") & (f["seed"] == 2))]

    def without_policy(name):
        def change(m):
            del m["policies"][name]
            return m

        return change

    def rename_window(f):
        return f.assign(group_id=f["group_id"].replace("w3", "w99"))

    broken = [
        ("decisions.parquet", drop_first("group_id", "w3"), "decisions"),
        ("decisions.parquet", drop_policy_seed, "decisions"),
        ("decisions.parquet", rename_window, "decisions"),
        ("calls.parquet", drop_first("group_id", "w1"), "calls"),
        ("windows.parquet", drop_first("group_id", "w8"), "decisions"),
        ("metrics.json", lambda m: {**m, "main": "k9_a9"}, "k9_a9"),
        ("metrics.json", without_policy("no_registry"), "no_registry"),
        ("metrics.json", without_policy("k3_a1"), "k3_a1"),
        ("metrics.json", lambda m: {**m, "seeds": [0, 1]}, "seeds"),
        ("metrics.json", lambda m: {**m, "period": "test"}, "period"),
    ]
    monkeypatch.setattr(pd, "read_parquet", spy)
    for name, change, message in broken:
        path, original = rewrite(name, change)
        reads.clear()
        with pytest.raises(ValueError, match=message):
            setup(prepare=False)
        assert label_reads() == [], (name, message)
        path.write_bytes(original)
    reads.clear()
    setup(prepare=False)
    assert len(label_reads()) == 1


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [("gate_baselines", "period", "test"), ("split", "drop_val_anomalies", True)],
)
def test_s9_7_only_validation_period_allowed(setup, tmp_path, monkeypatch, section, key, value):
    build(tmp_path)
    setup.cfg[section][key] = value
    reads = []
    monkeypatch.setattr(pd, "read_parquet", lambda source, *a, **k: reads.append(source))
    with pytest.raises(ValueError, match=r"invariant 5\(c\), D-dd63"):
        setup(prepare=False)
    assert reads == []


def test_s9_7_evaluate_experiment_composes(tmp_path):
    cfg = compose_cfg("evaluate_replay_bgl_val")
    assert cfg["cascade_eval"] == {
        "replay_run": "???",
        "top_groups": 5,
        "hit_k": [1, 3],
        "paired_against": ["routing_only", "keyword", "no_registry"],
        "confirmation_pair": ["k3_a3", "k3_a1"],
    }
    assert cfg["gate_baselines"]["period"] == "validation"
    assert cfg["gate_baselines"]["ci_unit"] == "day"
    assert cfg["gate_baselines"]["ci_metrics"] == ["precision", "recall", "f1"]
    assert cfg["gate_baselines"]["seeds"] == SEEDS
    assert cfg["split"]["drop_val_anomalies"] is False
    assert not math.isnan(cfg["evaluation"]["bootstrap"]["ci_level"])
    # the label file is the one of D_val+, not of the training-time val split
    (tmp_path / "BGL.log").write_text("- 1 2005.06.03 n t n RAS KERNEL INFO x\n", encoding="utf-8")

    def key(experiment):
        composed = compose_cfg(experiment)
        composed["dataset"]["raw_dir"] = str(tmp_path)
        return processed_key(composed)

    assert key("evaluate_replay_bgl_val") == key("prepare_bgl_pilot") != key("prepare_bgl")
