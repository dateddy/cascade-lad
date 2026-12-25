"""S8-9 (and S8-7): the baselines without an LLM, on a small BGL log built by the real `prepare`."""

import inspect
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.data.prepare import SPLITS, load_split, prepare, processed_key
from cascadelad.data.vocab import Vocab
from cascadelad.evaluation.thresholds import compute_decision
from cascadelad.methods import gate_baselines as gb
from cascadelad.methods.pipeline import check_score_from, run_pipeline
from cascadelad.utils.run import setup_logging
from cascadelad.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 4
N_WINDOWS = 100  # chronological 70/10/20: windows 0-69 train, 70-79 val, 80-99 test
SEEDS = [0, 1]
KNOWN = "link card status check passed"
KNOWN_ERROR = "instruction cache parity error corrected"  # a keyword on a known template
SESSION = "session opened for user alpha"  # in train; one other user later widens its template
NEW_A = "fan failure"  # holds a keyword
NEW_B = "power rail voltage is now out of range"  # holds none
VAL_COUNTS = {"n_windows": 3, "new_id": 2, "widened_only": 1}
TEST_COUNTS = {"n_windows": 3, "new_id": 2, "widened_only": 1}
ANOMALOUS = {74, 78, 82, 88}  # val: 74, 78 (only in D_val+); test: 82, 88
METHODS = ("detector_only", "detector_filter", "routing_only")


def compose_cfg(experiment: str, seed: int = 0) -> dict:
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(
            "config", overrides=[f"experiment={experiment}", "run_name=t", f"seed={seed}"]
        )
    return OmegaConf.to_container(cfg, resolve=True)


def point_at(cfg: dict, root: Path) -> dict:
    """The composed experiment on the synthetic log and the directories under `root`."""
    cfg["dataset"].update(
        raw_dir=str(root / "raw"), grouping={"mode": "fixed", "size": WINDOW, "step": WINDOW}
    )
    cfg["parser"]["parsed_dir"] = str(root / "parsed")
    cfg["paths"]["processed_dir"] = str(root / "processed")
    cfg["model"]["history"] = 3
    cfg["model"]["training"]["max_epochs"] = 2
    return cfg


def write_log(raw: Path) -> None:
    """One line per hour, so the windows span several calendar days."""
    contents = [[KNOWN, KNOWN, KNOWN, KNOWN] for _ in range(N_WINDOWS)]
    for w in range(0, 70, 7):
        contents[w][2] = KNOWN_ERROR
    for w in (0, 10, 73, 86):  # 73 and 86: windows equal to train windows 0 and 10
        contents[w][1] = SESSION
    contents[72][1] = NEW_A
    contents[74][2], contents[74][3] = NEW_B, NEW_A
    contents[76][0] = "session opened for user beta"  # widens SESSION from here on, so 86 is new
    contents[78][0] = KNOWN_ERROR
    contents[82][1] = NEW_A
    contents[85][1], contents[85][2] = NEW_B, KNOWN_ERROR
    contents[88][0], contents[88][3] = KNOWN_ERROR, KNOWN_ERROR
    node = "R02-M1-N0-C:J12-U11"
    rows = []
    for i, content in enumerate(c for window in contents for c in window):
        label = "KERNDTLB" if i // WINDOW in ANOMALOUS else "-"
        time = f"2005-06-{1 + i // 24:02d}-{i % 24:02d}.00.00.000000"
        rows.append(
            f"{label} {1117838570 + i} 2005.06.03 {node} {time} {node} RAS KERNEL INFO {content}\n"
        )
    raw.mkdir(parents=True)
    (raw / "BGL.log").write_text("".join(rows), encoding="utf-8")


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    logger.propagate = True


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    """Main and pilot splits of one synthetic log, and a trained source run per seed."""
    root = tmp_path_factory.mktemp("gate_baselines")
    write_log(root / "raw")
    main = prepare(point_at(compose_cfg("deeplog_bgl"), root), logging.getLogger("t_gate"))
    pilot_cfg = point_at(compose_cfg("deeplog_bgl"), root)
    pilot_cfg["split"]["drop_val_anomalies"] = False
    pilot = prepare(pilot_cfg, logging.getLogger("t_gate"))
    splits = {name: load_split(main, name) for name in SPLITS}
    vocab_path = main / "vocab.json"
    for seed in SEEDS:
        cfg = point_at(compose_cfg("deeplog_bgl", seed), root)
        src = root / "runs" / f"src_seed{seed}"
        src.mkdir(parents=True)
        logger = setup_logging(src)
        set_seed(seed)
        run_pipeline(cfg, splits, Vocab.from_json(vocab_path).size, logger, src, vocab_path)
        close_logger(logger)
        OmegaConf.save(OmegaConf.create(cfg), src / "config.yaml")
    (parsed,) = (root / "parsed").iterdir()
    return {"root": root, "main": main, "pilot": pilot, "parsed_key": parsed.name}


def gate_cfg(world: dict, period: str, **keys) -> dict:
    experiment = "gate_baselines_bgl_val" if period == "validation" else "gate_baselines_bgl_test"
    cfg = point_at(compose_cfg(experiment), world["root"])
    cfg["gate_baselines"].update(
        seeds=list(SEEDS),
        source_run=str(world["root"] / "runs" / "src_seed{seed}"),
        parsed_key=world["parsed_key"],
        expected=dict(VAL_COUNTS if period == "validation" else TEST_COUNTS),
    )
    cfg["gate_baselines"].update(keys)
    return cfg


def run_in(run_dir: Path, cfg: dict) -> dict:
    run_dir.mkdir()
    logger = setup_logging(run_dir)
    try:
        gb.run(cfg, run_dir, logger)
    finally:
        close_logger(logger)
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def validation_run(world, tmp_path_factory) -> tuple[Path, dict]:
    run_dir = tmp_path_factory.mktemp("val") / "run"
    return run_dir, run_in(run_dir, gate_cfg(world, "validation"))


# ---- the rules -------------------------------------------------------------------------------


def test_s8_9_keyword_only_on_new_template_lines():
    """S8-9: a keyword on a known line does not count; on a line of a new template it does."""
    new_id, widened = ("E9", None), ("E1", "user <*>")
    keys = [[None, new_id], [None, new_id], [widened, None], [None, None]]
    line_pos = [[0, 1], [2, 3], [4, 5], [6, 7]]
    has_keyword = np.array([True, False, False, True, True, False, True, True])
    flags = gb.keyword_flags(keys, line_pos, has_keyword)
    assert flags.tolist() == [0, 1, 1, 0]
    assert flags.dtype == np.int8


def test_s8_9_keyword_case_insensitive_on_content():
    """S8-9: any case, as a substring of the raw content."""
    words = compose_cfg("gate_baselines_bgl_test")["gate_baselines"]["keywords"]
    content = pd.Series(
        ["FATAL: x", "kernel Panic", "jobs TerminatedX", "Errors 3", "all fine", ""]
    )
    digests, has_keyword = gb.scan_content(content, words)
    assert has_keyword.tolist() == [True, True, True, True, False, False]
    assert digests.shape == (len(content),) and digests.dtype == np.uint64


def test_s8_9_filter_clears_exact_train_match_only():
    """S8-9: only a window whose n(S) is a train window's is cleared."""
    content = pd.Series(["read 1", "done", "read 2", "done", "done", "read 3"])
    digests, _ = gb.scan_content(content, ["error"])
    train = frozenset([gb.window_digest(digests, [0, 1])])
    windows = [[2, 3], [4, 5], [2, 3, 3]]  # same shapes; other order; one line repeated
    in_train = gb.filter_mask(train, [gb.window_digest(digests, p) for p in windows])
    assert in_train.tolist() == [True, False, False]
    flags = gb.detector_filter_flags(np.array([1, 1, 0], dtype=np.int8), in_train)
    assert flags.tolist() == [0, 1, 0]


def test_s8_9_filter_never_clears_new_template_window():
    """S8-9: routing-only flags a new-template window even when the filter finds it in train."""
    has_new = np.array([True, True, False, False, False])
    gate1 = np.array([0, 1, 1, 1, 0], dtype=np.int8)
    in_train = np.array([True, True, True, False, True])
    assert gb.routing_only_flags(has_new, gate1, in_train).tolist() == [1, 1, 0, 1, 0]


def test_s8_9_routing_threshold_ignores_new_and_widened_val_windows():
    """S8-9 (D-700e): tau comes from the val windows with an empty N(S); widened ones are new."""
    policy = {"method": "val_percentile", "percentile": 99}
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95])
    has_new = np.array([False, False, False, True, True])  # one new id, one widened
    got = gb.gate1_decision(scores, has_new, policy)
    assert got == compute_decision(scores[:3], policy)
    assert got.tau < 0.31 < compute_decision(scores, policy).tau


def test_s8_7_threshold_takes_no_label_argument():
    """S8-7: the gate-1 threshold cannot be given a label."""
    names = list(inspect.signature(gb.gate1_decision).parameters)
    assert names == ["val_scores", "val_has_new", "threshold_cfg"]


def test_s8_9_no_flag_gives_zero_f1():
    """S8-9: a system that flags nothing has F1 0; with nothing routed, J is undefined."""
    cfg = compose_cfg("gate_baselines_bgl_test")
    y = np.array([0, 1, 0, 1])
    pred = np.zeros(4, dtype=np.int8)
    stamps = pd.date_range("2005-06-01", periods=4, freq="D").to_numpy()
    row = gb.score_row(cfg, y, pred, None, stamps)
    assert row["f1"] == 0.0 and row["ci_unit"] == "day"
    view = gb.flagged_view(cfg, y, pred, pred, stamps)
    assert view["n_anomalous"] == view["n_normal"] == view["tp_lost"] == 0
    assert np.isnan(view["j"])
    routed = np.ones(4, dtype=np.int8)
    view = gb.flagged_view(cfg, y, pred, routed, stamps)
    assert (view["fp_cleared"], view["tp_lost"], view["j"]) == (2, 2, 0.0)


def test_s8_9_experiments_compose():
    """S8-9: the three experiments; what check_score_from reads equals the source experiments."""
    cases = {
        "gate_baselines_bgl_val": ("deeplog_bgl", "validation", "day", "32c95664ecf2a847"),
        "gate_baselines_bgl_test": ("deeplog_bgl", "test", "day", "32c95664ecf2a847"),
        "gate_baselines_hdfs_test": ("deeplog_hdfs", "test", "block", "ee3611706cb41188"),
    }
    for experiment, (source, period, unit, parsed_key) in cases.items():
        for seed in (0, 1, 2):
            cfg, src = compose_cfg(experiment, seed), compose_cfg(source, seed)
            check_score_from(cfg, src)
            assert cfg["model"] == src["model"]
            assert cfg["threshold"] == src["threshold"]
        values = cfg["gate_baselines"]
        assert (values["period"], values["ci_unit"], values["parsed_key"]) == (
            period,
            unit,
            parsed_key,
        )
        assert values["seeds"] == [0, 1, 2] and values["ci_metrics"] == ["f1", "recall"]
        assert values["source_run"].format(seed=1).endswith("_seed1")
        assert values["count_only"] is False
    expected = {e: compose_cfg(e)["gate_baselines"]["expected"] for e in cases}
    assert expected == {
        "gate_baselines_bgl_val": {"n_windows": 902, "new_id": 842, "widened_only": 60},
        "gate_baselines_bgl_test": {"n_windows": 4941, "new_id": 4897, "widened_only": 44},
        "gate_baselines_hdfs_test": None,
    }


# ---- end to end ------------------------------------------------------------------------------


def test_s8_9_end_to_end_validation_and_test(world, validation_run, tmp_path):
    """S8-9: both periods run; one row per window, every method and seed."""
    test_dir = tmp_path / "test"
    runs = {
        "validation": validation_run,
        "test": (test_dir, run_in(test_dir, gate_cfg(world, "test"))),
    }
    # window id -> keyword flag; the other windows of the period hold no keyword on a new line
    keyword_ids = {"validation": {72, 74}, "test": {82}}
    new_ids = {"validation": {72, 74, 76}, "test": {82, 85, 86}}
    for period, (run_dir, metrics) in runs.items():
        preds = pd.read_parquet(run_dir / "predictions.parquet")
        windows = {int(g[1:]) for g in preds["group_id"]}
        assert len(preds) == (10 if period == "validation" else 20) == len(windows)
        assert preds["timestamp"].is_monotonic_increasing
        by_window = preds.set_index(preds["group_id"].str[1:].astype(int))
        assert set(by_window.index[by_window["keyword"] == 1]) == keyword_ids[period]
        assert set(by_window.index[by_window["n_new"] > 0]) == new_ids[period]
        for seed in SEEDS:
            assert (by_window.loc[sorted(new_ids[period]), f"routing_only_seed{seed}"] == 1).all()
        assert metrics["selection"] == (VAL_COUNTS if period == "validation" else TEST_COUNTS)
        assert set(metrics["gate1"]) == {"seed0", "seed1"}
        assert set(metrics["rows"]) == {"keyword", *METHODS} == set(metrics["mean"])
        assert set(metrics["rows"]["keyword"]) == {"all"}
        assert set(metrics["rows"]["keyword"]["all"]["flagged"]) == {"seed0", "seed1"}
        for method in METHODS:
            assert set(metrics["rows"][method]) == {"seed0", "seed1"}
            row = metrics["rows"][method]["seed0"]
            assert {"f1_ci_low", "recall_ci_high", "flagged", "ci_n_clusters"} <= set(row)
        assert metrics["rows"]["routing_only"]["seed0"]["flagged"]["fp_cleared"] == 0
        log = (run_dir / "run.log").read_text(encoding="utf-8")
        for text in ("[data]", "[gate1]", "[eval]", "[outputs]", "TP lost", "F1 CI"):
            assert text in log
    val = pd.read_parquet(validation_run[0] / "predictions.parquet")
    assert val.loc[val["widened_only"], "group_id"].tolist() == ["w000000076"]


def test_s8_9_predictions_hold_no_label(validation_run):
    """S8-9: the predictions file has exactly these columns."""
    columns = list(pd.read_parquet(validation_run[0] / "predictions.parquet").columns)
    expected = ["group_id", "timestamp", "n_new", "widened_only", "keyword"]
    for seed in SEEDS:
        expected += [f"{m}_seed{seed}" for m in METHODS] + [f"score_seed{seed}"]
    assert columns == expected


def test_s8_7_threshold_ignores_pilot_only_windows(world, validation_run, tmp_path):
    """S8-7: changing and adding windows that only D_val+ holds moves no threshold."""
    cfg = gate_cfg(world, "validation", expected=None)
    processed = tmp_path / "processed"
    shutil.copytree(world["root"] / "processed", processed)
    cfg["paths"]["processed_dir"] = str(processed)
    path = processed / world["pilot"].name / "val.parquet"
    pilot = pd.read_parquet(path)
    main_ids = set(load_split(world["main"], "val")["group_id"])
    extra = pilot.index[~pilot["group_id"].isin(main_ids)]
    assert len(extra) == 2
    donor = pilot[pilot["group_id"] == "w000000072"].iloc[0]  # a main val window
    for column in ("event_ids", "line_pos"):
        pilot.at[extra[0], column] = donor[column]
    added = pilot.loc[[extra[1]]].assign(group_id="w999999999")
    pd.concat([pilot, added], ignore_index=True).to_parquet(path, index=False)

    metrics = run_in(tmp_path / "run", cfg)
    assert len(pd.read_parquet(tmp_path / "run" / "predictions.parquet")) == 11
    before = validation_run[1]["gate1"]
    for seed, entry in metrics["gate1"].items():
        for key in ("threshold", "inclusive", "val_flag_rate"):
            assert entry[key] == before[seed][key]


def test_s8_9_score_mismatch_with_source_run_raises(world, tmp_path):
    """S8-9: a score that differs in the last digits from the source run stops the run."""
    for seed in SEEDS:
        shutil.copytree(world["root"] / "runs" / f"src_seed{seed}", tmp_path / f"src_seed{seed}")
    path = tmp_path / "src_seed0" / "scores.parquet"
    scores = pd.read_parquet(path)
    row = scores.index[scores["split"] == "test"][0]
    scores.loc[row, "score_deeplog"] += 1e-9
    scores.to_parquet(path, index=False)
    cfg = gate_cfg(world, "test", source_run=str(tmp_path / "src_seed{seed}"))
    with pytest.raises(ValueError, match=r"test: 1 of 20 scores differ.*largest difference"):
        run_in(tmp_path / "run", cfg)
    assert not (tmp_path / "run" / "predictions.parquet").exists()


def test_s8_9_count_only_reads_no_label(world, tmp_path, monkeypatch):
    """S8-9: count_only reads ids and positions only; no content and no detector either."""
    real_read, reads = pd.read_parquet, []

    def spy(path, *args, **kwargs):
        reads.append(kwargs.get("columns"))
        return real_read(path, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("count_only loaded content or a detector")

    monkeypatch.setattr(pd, "read_parquet", spy)
    monkeypatch.setattr(gb, "load_content", forbidden)
    monkeypatch.setattr(gb, "get_detector", forbidden)
    cfg = gate_cfg(world, "validation", count_only=True)
    assert cfg["split"]["drop_val_anomalies"] is True
    assert processed_key(cfg) == world["main"].name
    metrics = run_in(tmp_path / "run", cfg)
    assert metrics == {
        "period": "validation",
        "count_only": True,
        "selection": VAL_COUNTS,
        "n_period_windows": 10,
        "share_gate2": 0.3,
    }
    assert reads and all(columns and "label" not in columns for columns in reads)
    assert all("line_labels" not in columns for columns in reads)
    assert not (tmp_path / "run" / "predictions.parquet").exists()
