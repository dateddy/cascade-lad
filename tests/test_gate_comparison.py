"""Table G on 12 hand-made windows over 3 days: rows, pairs, and every check before the labels."""

import json
import logging

import numpy as np
import pandas as pd
import pytest
from test_llm_pilot import compose_cfg

from cascadelad.data.grouping import WINDOW_ID_FORMAT
from cascadelad.evaluation import gate_comparison
from cascadelad.evaluation.metrics import paired_bootstrap_diff

FIRST = 100
IDS = [WINDOW_ID_FORMAT.format(FIRST + i) for i in range(12)]
TIMES = pd.to_datetime([f"2005-12-0{1 + i // 4}" for i in range(12)])
Y = np.array([1, 0, 1, 0] * 3)
ROUTING = np.array([1, 1, 1, 0] * 3)
KEYWORD = np.array([1, 1, 0, 0] * 3)
CASCADE = {0: np.array([1, 0, 0, 0] * 3), 1: np.array([1, 1, 0, 0] * 3), 2: ROUTING}
# window 3 has no new template, but gate 1 flags it
GATE1 = np.maximum(ROUTING, [0, 0, 0, 1] + [0] * 8)
RULES = ("severity", "none", "own_confidence", "same_model", "two_models", "two_models_severity")
LOG = logging.getLogger("cascadelad.test")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Stored runs and labels; `run()` scores them, `reads` counts how often labels are opened."""
    cfg = compose_cfg("compare_gates_bgl_test")
    runs, gate, processed = tmp_path / "runs", tmp_path / "gate", tmp_path / "processed" / "key"
    for d in (gate, processed, runs / "base", tmp_path / "out"):
        d.mkdir(parents=True)
    pd.DataFrame(
        {"window": range(FIRST, FIRST + 12), "fold": 0, "routing": ROUTING, "keyword": KEYWORD,
         "llm_severity": Y, **dict.fromkeys(RULES, KEYWORD)}
    ).to_parquet(gate / "predictions.parquet", index=False)  # fmt: skip
    (gate / "metrics.json").write_text(json.dumps({"templates": 5}))
    base = {"group_id": IDS}
    for seed in (0, 1, 2):
        path, source = runs / f"r{seed}", runs / f"s{seed}"
        path.mkdir()
        source.mkdir()
        pd.DataFrame(
            {"group_id": IDS, "timestamp": TIMES, "keyword": KEYWORD,
             "n_new": ROUTING, "widened_only": False, f"routing_only_seed{seed}": GATE1}
        ).to_parquet(path / "windows.parquet", index=False)  # fmt: skip
        parts = {"k3_a3": CASCADE[seed], "other": 1 - Y, "llm_only": KEYWORD}
        pd.concat(
            pd.DataFrame({"policy": n, "seed": seed, "group_id": IDS, "pred": p}).iloc[::-1]
            for n, p in parts.items()
        ).to_parquet(path / "decisions.parquet", index=False)
        cost = {"registry_cache": {f"seed{seed}": {"calls": 7 + seed}}}
        (path / "metrics.json").write_text(
            json.dumps({"period": "test", "seeds": [seed], "main": "k3_a3", "cost": cost})
        )
        pd.DataFrame(
            {"split": "test", "group_id": IDS, "pred_unseen_sequence": ROUTING}
        ).to_parquet(source / "scores.parquet", index=False)
        base[f"detector_only_seed{seed}"] = np.zeros(12, dtype=int)
    pd.DataFrame(base).to_parquet(runs / "base" / "predictions.parquet", index=False)
    pd.DataFrame(
        {"group_id": IDS[::-1], "label": Y[::-1], "line_labels": [[v] for v in Y[::-1]]}
    ).to_parquet(processed / "test.parquet", index=False)

    cfg["paths"].update(runs_dir=str(runs), processed_dir=str(processed.parent))
    cfg["gate_comparison"].update(
        gate_dir=str(gate), replay_runs=["r0", "r1", "r2"], baseline_run="base",
        source_run=str(runs / "s{seed}"),
    )  # fmt: skip
    cfg["evaluation"]["bootstrap"]["n_resamples"] = 50
    monkeypatch.setattr(gate_comparison, "processed_key", lambda cfg: "key")
    reads, read = [], gate_comparison._read_labels
    monkeypatch.setattr(gate_comparison, "_read_labels", lambda *a: (reads.append(a), read(*a))[1])

    class World:
        def run(self):
            return gate_comparison.run(cfg, tmp_path / "out", LOG)

    w = World()
    w.cfg, w.runs, w.gate, w.reads = cfg, runs, gate, reads
    return w


def counts(row):
    return row["tp"], row["fp"], row["fn"]


def test_rows_hand_values_and_one_label_read(world):
    out = world.run()
    assert len(world.reads) == 1
    assert (out["n_windows"], out["n_anomalous"], out["n_days"]) == (12, 6, 3)
    assert [counts(r) for r in out["rows"]["llm_severity"]] == [(6, 0, 0)]
    assert [counts(r) for r in out["rows"]["routing"]] == [(6, 3, 0)]
    assert [counts(r) for r in out["rows"]["routing_gate1"]] == [(6, 4, 0)]
    assert [counts(r) for r in out["rows"]["cascade_v03"]] == [(3, 0, 3), (3, 3, 3), (6, 3, 0)]
    assert [counts(r) for r in out["rows"]["always_anomaly"]] == [(6, 6, 0)]
    assert out["llm_calls"] == {
        "v0.4": 5, "cascade_v03_seed0": 7, "cascade_v03_seed1": 8, "cascade_v03_seed2": 9,
    }  # fmt: skip


def test_pairs_use_the_shared_metric_and_every_seed(world):
    got = world.run()["paired_f1"]["llm_severity - cascade_v03"]
    days = np.repeat([0, 1, 2], 4)
    for seed, pred in CASCADE.items():
        want = paired_bootstrap_diff(Y, Y, pred, "f1", 50, 0, 0.95, None, days)
        assert tuple(got[f"seed{seed}"].values()) == pytest.approx(want)
    assert got["higher"] is True
    assert world.run()["paired_f1"]["two_models - same_model"]["higher"] is False


def edit(path, change):
    frame = pd.read_parquet(path)
    change(frame)
    frame.to_parquet(path, index=False)


def set_json(path, **values):
    path.write_text(json.dumps({**json.loads(path.read_text()), **values}))


@pytest.mark.parametrize(
    ("breaks", "message"),
    [
        (lambda w: edit(w.runs / "r1" / "windows.parquet",
                        lambda f: f.__setitem__("n_new", 1)), "routing differs from the v0.4 run in 3"),
        (lambda w: edit(w.runs / "r1" / "windows.parquet",
                        lambda f: f.__setitem__("group_id", IDS[::-1])), "window ids differ"),
        (lambda w: edit(w.runs / "r2" / "decisions.parquet",
                        lambda f: f.loc.__setitem__((0, "policy"), "gone")), "every window once"),
        (lambda w: set_json(w.runs / "r1" / "metrics.json", llm_run_index=2), "LLM run 1 only"),
        (lambda w: set_json(w.runs / "r1" / "metrics.json", seeds=[0]), "seed 1"),
        (lambda w: set_json(w.gate / "metrics.json", rows={}), "scored with labels"),
        (lambda w: w.cfg["gate_comparison"].update(replay_runs=["r0"]), "one run per seed"),
        (lambda w: w.cfg["gate_comparison"].update(main="typo"), "no stored predictions"),
        (lambda w: w.cfg["gate_baselines"].update(period="validation"), "test period"),
    ],
)  # fmt: skip
def test_bad_input_stops_before_the_labels(world, breaks, message):
    breaks(world)
    with pytest.raises(ValueError, match=message):
        world.run()
    assert world.reads == []
