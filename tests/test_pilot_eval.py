"""S8-10: the pilot evaluation, on small synthetic run dirs and labels."""

import inspect
import json
import logging
import math

import numpy as np
import pandas as pd
import pytest
from test_llm_pilot import compose_cfg

from cascadelad.data.prepare import processed_key
from cascadelad.evaluation import pilot
from cascadelad.evaluation.metrics import paired_bootstrap_diff
from cascadelad.utils.run import setup_logging

IDS = [f"w{i:09d}" for i in range(10)]
KNOWN_ID = "w000000010"  # no new template: not part of the pilot
# groups of equal N(S): A = w0-3, B = w4-6, C = w7-8, D = w9
NEW = [[[1, None]]] * 4 + [[[2, None]]] * 3 + [[[3, "a <*>"], [4, None]]] * 2 + [[[5, None]]]
DAYS = [3] * 4 + [4] * 3 + [5] * 3
LABELS = [0, 0, 0, 1, 1, 1, 1, 0, 0, 1]
VERDICTS = [
    "normal", "normal", "anomalous", "anomalous",
    "anomalous", "normal", "anomalous",
    "anomalous", "uncertain",
    None,  # format error
]  # fmt: skip
KEYWORD = [0, 0, 0, 1, 1, 1, 1, 1, 0, 1]


def record(window_id, verdict):
    return {"id": window_id, "verdict": verdict, "format_error": verdict is None}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def build(root, verdicts=VERDICTS, labels=LABELS):
    """Verify run, baseline run and label file of 10 new-template windows and 1 known one."""
    verify, baseline = root / "runs" / "verify", root / "runs" / "baseline"
    processed = root / "processed" / "key"
    for d in (verify, baseline, processed):
        d.mkdir(parents=True, exist_ok=True)
    write_jsonl(verify / "verdicts.jsonl", [record(*p) for p in zip(IDS, verdicts, strict=True)])
    write_jsonl(
        verify / "windows.jsonl",
        [{"id": i, "new_templates": n} for i, n in zip(IDS, NEW, strict=True)],
    )
    usage = {key: f"<{key}>" for key in pilot.USAGE_KEYS}
    (verify / "metrics.json").write_text(json.dumps({"mode": "pilot", **usage}), encoding="utf-8")
    stamps = [pd.Timestamp(2005, 6, day, 0, 0, i) for i, day in enumerate(DAYS)]
    pd.DataFrame(
        {
            "group_id": [*IDS, KNOWN_ID],
            "timestamp": [*stamps, pd.Timestamp(2005, 6, 6)],
            "n_new": [len(n) for n in NEW] + [0],
            "keyword": [*KEYWORD, 0],
            **{f"routing_only_seed{s}": [1] * 10 + [0] for s in range(3)},
        }
    ).to_parquet(baseline / "predictions.parquet", index=False)
    (baseline / "metrics.json").write_text(json.dumps({"period": "validation"}), encoding="utf-8")
    pd.DataFrame({"group_id": [KNOWN_ID, *IDS], "label": [0, *labels]}).to_parquet(
        processed / "val.parquet", index=False
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """(run, verify_dir): run(**build kwargs) builds the inputs, evaluates, returns metrics."""
    monkeypatch.setattr(pilot, "processed_key", lambda cfg: "key")
    cfg = compose_cfg("evaluate_bgl_pilot")
    cfg["paths"].update(runs_dir=str(tmp_path / "runs"), processed_dir=str(tmp_path / "processed"))
    cfg["pilot_eval"].update(verify_run="verify", baseline_run="baseline", expected_windows=10)
    run_dir = tmp_path / "out"
    run_dir.mkdir()
    logger = setup_logging(run_dir)

    def run(prepare=True, **kwargs):
        if prepare:
            build(tmp_path, **kwargs)
        pilot.run(cfg, run_dir, logger)
        return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    run.cfg = cfg
    yield run, tmp_path / "runs" / "verify"
    for handler in list(logging.getLogger("cascadelad").handlers):
        handler.close()
        logging.getLogger("cascadelad").removeHandler(handler)
    logging.getLogger("cascadelad").propagate = True


def labels_frame(ids):
    return pd.DataFrame({"group_id": ids, "label": [0] * len(ids)})


def test_s8_10_missing_verdict_raises():
    with pytest.raises(ValueError, match=r"1 missing \(e.g. c\)"):
        pilot.join_labels(["a", "b"], ["a", "b", "c"], labels_frame(["a", "b", "c"]))
    with pytest.raises(ValueError, match="1 ids have no label"):
        pilot.join_labels(["a", "b"], ["a", "b"], labels_frame(["a"]))


def test_s8_10_extra_verdict_raises():
    with pytest.raises(ValueError, match=r"4 extra \(e.g. b, c, d\)$"):
        pilot.check_ids(["a", "b", "c", "d", "e"], ["a"])


def test_s8_10_duplicate_verdict_raises():
    with pytest.raises(ValueError, match=r"1 duplicated \(e.g. a\)"):
        pilot.check_ids(["a", "a", "b"], ["a", "b"])
    with pytest.raises(ValueError, match="more than one label"):
        pilot.join_labels(["a"], ["a"], labels_frame(["a", "a"]))


def test_s8_10_labels_not_read_when_ids_mismatch(setup, tmp_path, monkeypatch):
    run, verify = setup
    build(tmp_path)
    path = verify / "verdicts.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-1]), encoding="utf-8")
    real_read, reads = pd.read_parquet, []

    def spy(source, *args, **kwargs):
        reads.append(str(source))
        return real_read(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    with pytest.raises(ValueError, match="1 missing"):
        run(prepare=False)
    assert len(reads) == 1 and reads[0].endswith("predictions.parquet")

    path.write_text("".join(lines), encoding="utf-8")
    run(prepare=False)
    assert reads[-1].endswith("val.parquet")


def test_s8_10_uncertain_and_format_error_are_flagged():
    assert pilot.flagged({"verdict": "normal", "format_error": False}) == 0
    assert pilot.flagged({"verdict": "normal", "format_error": True}) == 1
    assert pilot.flagged({"verdict": "anomalous", "format_error": False}) == 1
    assert pilot.flagged({"verdict": "uncertain", "format_error": False}) == 1
    assert pilot.flagged({"verdict": None, "format_error": True}) == 1


def test_s8_10_k3_rule():
    assert pilot.k3_outcome(0.2, 1e-9) == "go"
    assert pilot.k3_outcome(0.2, 0.0) == "unclear"
    assert pilot.k3_outcome(0.2, -0.1) == "unclear"
    assert pilot.k3_outcome(0.0, -0.1) == "no-go"
    assert pilot.k3_outcome(-0.1, -0.2) == "no-go"
    for j, low in ((math.nan, 0.1), (0.1, math.nan)):
        with pytest.raises(ValueError, match="defined J"):
            pilot.k3_outcome(j, low)


@pytest.mark.parametrize("verdict", ["normal", "anomalous"])
def test_s8_10_always_normal_and_always_anomalous_give_j_zero(setup, verdict):
    run, _ = setup
    metrics = run(verdicts=[verdict] * 10)
    assert metrics["llm"]["j"] == pytest.approx(0.0)
    assert metrics["k3"]["j"] == pytest.approx(0.0)
    assert metrics["k3"]["rule_outcome"] == "no-go"


def test_s8_10_leave_one_group_out_hand_value(setup, tmp_path):
    run, _ = setup
    metrics = run()
    assert (metrics["n_windows"], metrics["n_days"]) == (10, 3)
    assert (metrics["n_anomalous"], metrics["n_normal"]) == (5, 5)
    llm = metrics["llm"]
    assert llm["counts"] == {"tp": 4, "fp": 3, "fn": 1, "tn": 2}
    assert (llm["fp_cleared"], llm["tp_lost"]) == (2, 1)
    assert llm["fp_cleared_share"] == pytest.approx(0.4)
    assert llm["tp_lost_share"] == pytest.approx(0.2)
    assert llm["j"] == pytest.approx(0.2)

    rows = metrics["leave_one_group_out"]
    assert [r["n_removed"] for r in rows] == [4, 3, 2, 1]
    assert [r["n_anomalous_removed"] for r in rows] == [1, 3, 0, 1]
    assert [r["n_normal_removed"] for r in rows] == [3, 0, 2, 0]
    assert [r["j"] for r in rows] == pytest.approx([-0.25, 0.4, 7 / 15, 0.15])
    assert [r["f1"] for r in rows] == pytest.approx([2 / 3, 4 / 7, 0.8, 0.6])
    assert rows[2]["new_templates"] == [[3, "a <*>"], [4, None]]

    assert metrics["verdicts"]["anomalous"] == {"count": 5, "share": 0.5, "anomaly_rate": 0.6}
    assert metrics["verdicts"]["none"] == {"count": 1, "share": 0.1, "anomaly_rate": 1.0}
    assert metrics["format_errors"] == 1
    assert metrics["usage"]["cost"] == "<cost>"
    assert metrics["inputs"] == {"verify_run": "verify", "baseline_run": "baseline"}
    log = (tmp_path / "out" / "run.log").read_text(encoding="utf-8").rstrip().splitlines()
    assert "K3 rule outcome: " in log[-1] and log[-1].endswith("the user records the decision")

    # every anomaly in group A: without it there is no anomalous window, so J is null
    only_a = run(labels=[1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    first = only_a["leave_one_group_out"][0]
    assert first["j"] is None and first["j_ci_low"] is None and first["j_ci_high"] is None
    assert first["f1"] == 0.0


def test_s8_10_groups_chosen_without_labels():
    assert list(inspect.signature(pilot.largest_groups).parameters) == ["new_templates", "k"]
    a, b, c, d = (frozenset({(i, None)}) for i in range(4))
    groups = pilot.largest_groups([a, b, c, c, b, d], 3)
    assert [key for key, _ in groups] == [b, c, a]  # b and c tie: b starts earlier
    assert [positions.tolist() for _, positions in groups] == [[1, 4], [2, 3], [0]]


def test_s8_10_paired_against_routing_and_keyword(setup):
    run, _ = setup
    metrics = run()
    assert metrics["routing_only"]["counts"] == {"tp": 5, "fp": 5, "fn": 0, "tn": 0}
    assert metrics["routing_only"]["j"] == pytest.approx(0.0)
    assert metrics["keyword"]["counts"] == {"tp": 5, "fp": 1, "fn": 0, "tn": 4}

    days = np.array([f"2005-06-0{d}" for d in DAYS], dtype="datetime64[D]")
    llm = [0, 0, 1, 1, 1, 0, 1, 1, 1, 1]
    boot = compose_cfg("evaluate_bgl_pilot")["evaluation"]["bootstrap"]
    for name, other, diff in (
        ("vs_routing_only", [1] * 10, 2 / 3 - 2 / 3),
        ("vs_keyword", KEYWORD, 2 / 3 - 10 / 11),
    ):
        expected = paired_bootstrap_diff(
            LABELS, llm, other, "f1",
            boot["n_resamples"], boot["seed"], boot["ci_level"], None, days,
        )  # fmt: skip
        got = metrics["paired_f1"][name]
        assert got["diff"] == pytest.approx(diff)
        assert (got["diff"], got["ci_low"], got["ci_high"]) == pytest.approx(expected)


@pytest.mark.parametrize(("key", "value"), [("split", "test"), ("drop_val_anomalies", True)])
def test_s8_10_only_validation_labels_allowed(setup, tmp_path, monkeypatch, key, value):
    run, _ = setup
    build(tmp_path)
    section = "pilot_eval" if key == "split" else "split"
    run.cfg[section][key] = value
    reads = []
    monkeypatch.setattr(pd, "read_parquet", lambda source, *a, **k: reads.append(source))
    with pytest.raises(ValueError, match=r"invariant 5\(c\), D-dd63"):
        run(prepare=False)
    assert reads == []


def test_s8_10_labels_come_from_the_pilot_split(tmp_path):
    (tmp_path / "BGL.log").write_text("- 1 2005.06.03 n t n RAS KERNEL INFO x\n", encoding="utf-8")

    def key(experiment):
        cfg = compose_cfg(experiment)
        cfg["dataset"]["raw_dir"] = str(tmp_path)
        return processed_key(cfg)

    pilot_key = key("evaluate_bgl_pilot")
    assert pilot_key == key("prepare_bgl_pilot") == key("verify_bgl_pilot")
    assert pilot_key != key("prepare_bgl")
