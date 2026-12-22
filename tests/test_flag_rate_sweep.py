import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.analysis.flag_rate_sweep import (
    evaluate_decision,
    format_sweep,
    run_sweep,
    sweep_run,
    val_decisions,
)
from cascadelad.evaluation.thresholds import choose_inclusive, flag_rate

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
LABEL_NAMES = {"label", "labels", "y", "y_true", "y_label"}
TARGETS = [0.01, 0.02, 0.03, 0.05, 0.10]


def make_frame(seed: int = 0, saturated: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_val, n_test = 400, 200
    val = rng.uniform(size=n_val)
    if saturated:
        val[: int(0.9 * n_val)] = 1.0
    test = rng.uniform(size=n_test)
    return pd.DataFrame(
        {
            "split": ["val"] * n_val + ["test"] * n_test,
            "group_id": np.arange(n_val + n_test),
            "label": np.r_[np.zeros(n_val, int), rng.integers(0, 2, n_test)],
            "score_deeplog": np.r_[val, test],
        }
    )


def test_d7_2_threshold_step_takes_no_labels():
    """D7-2: the threshold step has no label-like parameter."""
    assert not set(inspect.signature(val_decisions).parameters) & LABEL_NAMES


def test_d7_2_val_labels_do_not_change_thresholds():
    """D7-2: flipping val labels leaves tau, val flag rate and the tie pick unchanged."""
    frame = make_frame()
    flipped = frame.copy()
    flipped.loc[flipped["split"] == "val", "label"] = 1
    a = sweep_run(frame, "score_deeplog", TARGETS)
    b = sweep_run(flipped, "score_deeplog", TARGETS)
    for x, y in zip(a, b, strict=True):
        assert (x["tau"], x["val_flag_rate"], x["picked"]) == (
            y["tau"],
            y["val_flag_rate"],
            y["picked"],
        )


def test_d7_2_tie_rules_on_saturated_scores():
    """D7-2: with most val scores at 1.0, '>' flags nothing, '>=' flags the saturated share."""
    val = make_frame(saturated=True).query("split == 'val'")["score_deeplog"].to_numpy()
    by_rule = {d["rule"]: d for d in val_decisions(val, [0.05])}
    assert by_rule[">"]["val_flag_rate"] == 0.0
    assert by_rule[">="]["val_flag_rate"] == pytest.approx(float(np.mean(val >= 1.0)))
    tau = flag_rate(val, rate=0.05)
    assert by_rule[">="]["picked"] == choose_inclusive(val, tau, 0.05)
    assert by_rule[">"]["picked"] != by_rule[">="]["picked"]


def test_d7_2_metrics_by_hand():
    """D7-2: P, R, F1, TP/FP/FN and test flag rate on a 6-window test set."""
    y = np.array([1, 1, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1])
    m = evaluate_decision(y, s, tau=0.5, inclusive=False)  # flags 0.9, 0.8, 0.7
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["test_flag_rate"] == pytest.approx(0.5)
    m = evaluate_decision(y, s, tau=0.1, inclusive=True)  # flags all 6
    assert (m["tp"], m["fp"], m["fn"]) == (3, 3, 0)
    assert m["test_flag_rate"] == 1.0


def test_d7_2_config_targets():
    """D7-2: the config lists the five targets and writes outside results/tables."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(config_name="flag_rate_sweep")
    plain = OmegaConf.to_container(cfg, resolve=True)
    assert plain["targets"] == [0.01, 0.02, 0.03, 0.05, 0.1]
    assert not plain["output"].startswith("results/tables")
    assert plain["decimals"] == 4
    assert plain["tau_gap_decimals"] == 1


def _fake_run(root: Path, name: str, seed: int, dataset: str = "bgl") -> None:
    run = root / name
    run.mkdir(parents=True)
    make_frame(seed).to_parquet(run / "scores.parquet", index=False)
    OmegaConf.save(OmegaConf.create({"dataset": {"name": dataset}}), run / "config.yaml")


def _cfg(tmp_path: Path, runs: list[str]) -> dict:
    return {
        "runs_dir": str(tmp_path / "runs"),
        "runs": runs,
        "score_column": "score_deeplog",
        "targets": TARGETS,
        "output": str(tmp_path / "out" / "sweep.md"),
        "decimals": 4,
        "std_ddof": 1,
        "tau_gap_decimals": 1,
    }


def test_d7_2_run_sweep_writes_diagnostic_table(tmp_path):
    """D7-2: two runs give a marked diagnostic file with 5 targets x 2 rules in the summary."""
    for seed in (0, 1):
        _fake_run(tmp_path / "runs", f"bgl_seed{seed}", seed)
    out = run_sweep(_cfg(tmp_path, ["bgl_seed*"]))
    lines = out.read_text(encoding="utf-8").splitlines()
    assert "DIAGNOSTIC" in lines[0]
    summary = lines[lines.index("## Summary over runs") + 2 : lines.index("## Per run") - 1]
    rows = [ln for ln in summary if ln.startswith("|") and not ln.startswith("|---")][1:]
    assert len(rows) == len(TARGETS) * 2
    assert {r.split("|")[2].strip() for r in rows} == {">", ">="}


def test_d7_2_one_minus_tau_scientific():
    """D7-2: a tau that rounds to 1.0000 stays readable as 1 - tau, per run and as mean ± std."""

    def row(tau):
        y, s = np.array([1, 0]), np.array([1.0, 0.0])
        d = {"target": 0.01, "rule": ">", "inclusive": False, "picked": True}
        return {**d, "tau": tau, "val_flag_rate": 0.0, **evaluate_decision(y, s, tau, False)}

    per_run = {"a": [row(1 - 2e-5)], "b": [row(1 - 4e-5)], "c": [row(1.0)]}
    text = format_sweep(
        per_run, dataset="bgl", score_column="s", decimals=4, ddof=1, tau_gap_decimals=1
    )
    tables = [[c.strip() for c in ln.split("|")] for ln in text.splitlines() if ln[:2] == "| "]
    head, summary, run_head, *runs = tables
    assert head[head.index("tau") + 1] == run_head[run_head.index("tau") + 1] == "1 - tau"
    assert len(head) == len(summary) and all(len(r) == len(run_head) for r in runs)
    i = run_head.index("1 - tau")
    assert [r[i - 1] for r in runs] == ["1.0000"] * 3
    assert [r[i] for r in runs] == ["2.0e-05", "4.0e-05", "0.0e+00"]
    assert summary[head.index("1 - tau")] == "2.0e-05 ± 2.0e-05"


def test_d7_2_no_matching_runs_raises(tmp_path):
    """D7-2: a pattern that matches no run is an error, not an empty table."""
    (tmp_path / "runs").mkdir()
    with pytest.raises(ValueError, match="no run"):
        run_sweep(_cfg(tmp_path, ["nothing*"]))
