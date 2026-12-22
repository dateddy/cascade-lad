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
    group_counts,
    known_sweep_run,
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


def make_unk_frame(seed: int = 0) -> pd.DataFrame:
    """make_frame plus n_unk: a quarter of the windows hold <UNK> and score 1.0."""
    frame = make_frame(seed)
    frame["n_unk"] = np.where(np.arange(len(frame)) % 4 == 0, 3, 0)
    frame.loc[frame["n_unk"] > 0, "score_deeplog"] = 1.0
    return frame


def _decisions(result: dict) -> list[tuple]:
    return [(r["target"], r["rule"], r["tau"], r["val_flag_rate"]) for r in result["rows"]]


def test_known_only_thresholds_ignore_labels():
    """Gate-1 table: flipping every label, val and test, leaves tau, rule and val flag unchanged."""
    frame = make_unk_frame()
    flipped = frame.assign(label=1 - frame["label"])
    a = known_sweep_run(frame, "score_deeplog", TARGETS)
    b = known_sweep_run(flipped, "score_deeplog", TARGETS)
    assert _decisions(a) == _decisions(b)
    assert [r["target"] for r in a["rows"]] == TARGETS  # one row per target


def test_known_only_unk_windows_do_not_move_threshold():
    """Gate-1 table: changing or dropping <UNK> windows moves no threshold; unfiltered it does."""
    frame = make_unk_frame()
    unk = frame["n_unk"] > 0
    changed = frame.copy()
    changed.loc[unk, "score_deeplog"] = 0.0
    a = known_sweep_run(frame, "score_deeplog", TARGETS)
    for other in (changed, frame.loc[~unk]):
        assert _decisions(known_sweep_run(other, "score_deeplog", TARGETS)) == _decisions(a)
    taus = [[r["tau"] for r in sweep_run(f, "score_deeplog", TARGETS)] for f in (frame, changed)]
    assert taus[0] != taus[1]


def test_known_only_metrics_by_hand():
    """Gate-1 table: group P/R/FN, recall over all test anomalies, AU-PR on 4 known windows."""
    frame = pd.DataFrame(
        {
            "split": ["val"] * 5 + ["test"] * 6,
            "label": [0] * 5 + [1, 0, 1, 0, 1, 1],
            "score_deeplog": [0.1, 0.2, 0.3, 0.4, 1.0, 0.9, 0.8, 0.2, 0.1, 1.0, 1.0],
            "n_unk": [0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 1],
        }
    )
    out = known_sweep_run(frame, "score_deeplog", [0.25])
    assert out["counts"] == {
        "val_windows": 4,
        "test_windows": 4,
        "test_anomalies": 2,
        "test_anomalies_all": 4,
    }
    (row,) = out["rows"]  # flags known test scores 0.9 and 0.8
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 1)
    assert row["val_flag_rate"] == pytest.approx(0.25)
    assert row["test_flag_rate"] == pytest.approx(0.5)
    assert (row["precision"], row["recall"]) == (pytest.approx(0.5), pytest.approx(0.5))
    assert row["recall_all"] == pytest.approx(0.25)
    assert out["au_pr"] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_known_only_missing_n_unk_raises():
    """Gate-1 table: scores without n_unk cannot be filtered, so the sweep refuses them."""
    with pytest.raises(ValueError, match="n_unk"):
        known_sweep_run(make_frame(), "score_deeplog", TARGETS)


def test_known_only_off_output_identical(tmp_path):
    """Filter off or absent: same bytes, equal to format_sweep over all windows, <UNK> included."""
    _known_run(tmp_path / "runs", "bgl_seed0", 0, "min_prob")
    cfg = _cfg(tmp_path, ["bgl_seed*"])
    absent = run_sweep(cfg).read_bytes()
    off = run_sweep({**cfg, "known_only": False}).read_bytes()
    direct = format_sweep(
        {"bgl_seed0": sweep_run(make_unk_frame(0), "score_deeplog", TARGETS)},
        dataset="bgl",
        score_column="score_deeplog",
        decimals=4,
        ddof=1,
        tau_gap_decimals=1,
    )
    assert absent == off
    assert off.decode("utf-8").splitlines() == direct.splitlines()


def _known_run(root: Path, name: str, seed: int, window_score: str) -> None:
    run = root / name
    run.mkdir(parents=True)
    make_unk_frame(seed).to_parquet(run / "scores.parquet", index=False)
    config = {"dataset": {"name": "bgl"}, "model": {"window_score": window_score}}
    OmegaConf.save(OmegaConf.create(config), run / "config.yaml")


def _known_cfg(tmp_path: Path) -> dict:
    """One run per score type over the same scores, with the true group counts as expected."""
    _known_run(tmp_path / "runs", "a_seed0", 0, "min_prob")
    _known_run(tmp_path / "runs", "b_seed0", 0, "count_outside_topg")
    return {
        **_cfg(tmp_path, []),
        "known_only": True,
        "score_groups": {"min_prob": ["a_seed*"], "count_outside_topg": ["b_seed*"]},
        "expected": group_counts(make_unk_frame(0)),
    }


def test_known_only_writes_marked_table_with_group_size(tmp_path):
    """Gate-1 table: banner, group size, and one row per target and score in the summaries."""
    cfg = _known_cfg(tmp_path)
    text = run_sweep(cfg).read_text(encoding="utf-8")
    want = cfg["expected"]
    assert "DIAGNOSTIC" in text.splitlines()[0]
    assert f"val {want['val_windows']} windows" in text
    assert f"test {want['test_windows']} windows with {want['test_anomalies']} anomalies" in text
    summaries = text[text.index("## Summary over runs") : text.index("## Per run")]
    assert sum(ln.startswith("| 0.") for ln in summaries.splitlines()) == 2 * len(TARGETS)


@pytest.mark.parametrize("key", ["val_windows", "test_windows", "test_anomalies"])
def test_known_only_count_mismatch_raises_and_writes_nothing(tmp_path, key):
    """Gate-1 table: a group that differs from the expected counts stops the run, no file."""
    cfg = _known_cfg(tmp_path)
    cfg["expected"][key] += 1
    with pytest.raises(ValueError, match="expected"):
        run_sweep(cfg)
    assert not Path(cfg["output"]).exists()


def test_known_only_wrong_window_score_raises(tmp_path):
    """Gate-1 table: a run listed under the wrong score type is refused."""
    cfg = _known_cfg(tmp_path)
    cfg["score_groups"] = {"min_prob": ["b_seed*"]}
    with pytest.raises(ValueError, match="window_score"):
        run_sweep(cfg)


def test_known_only_config():
    """Gate-1 table: rho grid of spec 4.4, expected counts, own output; the D7-2 config is off."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        base = OmegaConf.to_container(compose(config_name="flag_rate_sweep"), resolve=True)
        known = OmegaConf.to_container(compose(config_name="flag_rate_sweep_known"), resolve=True)
    assert base["known_only"] is False and known["known_only"] is True
    assert known["targets"] == [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
    assert list(known["score_groups"]) == ["min_prob", "count_outside_topg"]
    assert known["expected"] == {
        "val_windows": 3902,
        "test_windows": 4600,
        "test_anomalies": 9,
        "test_anomalies_all": 805,
    }
    assert known["output"].startswith("results/diagnostics/")
    assert known["output"] != base["output"]
