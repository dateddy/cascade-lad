"""S8-7: the pilot dataset D_val+ and the guard that keeps it away from detectors."""

import logging
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.data.prepare import load_split, prepare, processed_key
from cascadelad.methods import pipeline
from cascadelad.utils.run import setup_logging

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NODE = "R02-M1-N0-C:J12-U11"
N_FEATURES = 8
# 3,000 lines = 30 windows of 100: train w0..w20, val w21..w23, test w24..w29.
N_LINES = 3000
ANOMALOUS_LINES = {205, 2207, 2560}  # w2 (train), w22 (val), w25 (test)


def compose_cfg(experiment: str, run_name: str) -> dict:
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(
            config_name="config",
            overrides=[f"experiment={experiment}", f"run_name={run_name}"],
        )
    return OmegaConf.to_container(cfg, resolve=True)


def write_bgl(raw: Path) -> None:
    """One line per second; the lines in ANOMALOUS_LINES are alerts."""
    rows = []
    for i in range(N_LINES):
        time = f"2005-06-03-{i // 3600:02d}.{(i // 60) % 60:02d}.{i % 60:02d}.000000"
        label = "KERNDTLB" if i in ANOMALOUS_LINES else "-"
        content = f"instruction cache parity error corrected {i % 3} at 0x{i:04x}"
        rows.append(
            f"{label} {1117838570 + i} 2005.06.03 {NODE} {time} {NODE} RAS KERNEL INFO {content}"
        )
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "BGL.log").write_text("\n".join(rows) + "\n", encoding="utf-8")


def fixture_cfg(tmp_path: Path, experiment: str) -> dict:
    """The composed experiment, pointed at the synthetic log and at directories in tmp_path."""
    cfg = compose_cfg(experiment, "t")
    cfg["dataset"]["raw_dir"] = str(tmp_path / "raw")
    cfg["parser"]["parsed_dir"] = str(tmp_path / "parsed")
    cfg["paths"]["processed_dir"] = str(tmp_path / "processed")
    return cfg


def differing_keys(a: dict, b: dict, prefix: str = "") -> set[str]:
    out: set[str] = set()
    for key in set(a) | set(b):
        va, vb = a.get(key), b.get(key)
        if isinstance(va, dict) and isinstance(vb, dict):
            out |= differing_keys(va, vb, f"{prefix}{key}.")
        elif key not in a or key not in b or va != vb:
            out.add(f"{prefix}{key}")
    return out


@pytest.fixture(scope="module")
def prepared(tmp_path_factory) -> tuple[Path, Path]:
    """(main, pilot) processed dirs built from one synthetic BGL log."""
    tmp_path = tmp_path_factory.mktemp("pilot_split")
    write_bgl(tmp_path / "raw")
    logger = logging.getLogger("t_pilot_split")
    main, pilot = (
        prepare(fixture_cfg(tmp_path, exp), logger) for exp in ("prepare_bgl", "prepare_bgl_pilot")
    )
    return main, pilot


def test_s8_7_pilot_split_has_own_key(tmp_path):
    """S8-7: the pilot config changes one split flag, and that alone gives it its own key."""
    main = compose_cfg("prepare_bgl", "main")
    pilot = compose_cfg("prepare_bgl_pilot", "pilot")
    assert differing_keys(main, pilot) == {"note", "run_name", "split.drop_val_anomalies"}
    assert main["split"]["drop_val_anomalies"] is True
    assert pilot["split"]["drop_val_anomalies"] is False

    write_bgl(tmp_path / "raw")
    keys = [
        processed_key(fixture_cfg(tmp_path, exp)) for exp in ("prepare_bgl", "prepare_bgl_pilot")
    ]
    assert keys[0] != keys[1]


def test_s8_7_vocab_and_train_identical_to_main(prepared):
    """S8-7: D_val+ changes val only; vocab, train and test are those of the main dataset."""
    main, pilot = prepared
    assert main != pilot
    assert (main / "vocab.json").read_bytes() == (pilot / "vocab.json").read_bytes()
    for name in ("train", "test"):
        pd.testing.assert_frame_equal(load_split(main, name), load_split(pilot, name))


def test_s8_7_main_val_is_subset_of_pilot_val(prepared):
    """S8-7: pilot val is the main val plus the anomalous windows of the same period."""
    main_val, pilot_val = (load_split(d, "val") for d in prepared)
    anomalous = pilot_val["label"] != 0
    assert anomalous.sum() == 1
    assert (main_val["label"] == 0).all()
    pd.testing.assert_frame_equal(pilot_val[~anomalous].reset_index(drop=True), main_val)


def split_frame(sequences, labels, start) -> pd.DataFrame:
    n = len(sequences)
    return pd.DataFrame(
        {
            "group_id": [f"g{start + i}" for i in range(n)],
            "event_ids": sequences,
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
            "label": labels,
            "line_labels": [[0] * len(s) for s in sequences],
            "line_pos": [list(range(len(s))) for s in sequences],
        }
    )


def make_splits() -> dict:
    """Train and val each hold one anomalous window, as under the dirty-train ablation."""
    normal, odd = [2, 3, 4, 5] * 3, [2, 3, 1, 5]
    return {
        "train": split_frame([normal] * 30 + [odd], [0] * 30 + [1], 0),
        "val": split_frame([normal] * 10 + [odd], [0] * 10 + [1], 1000),
        "test": split_frame([normal] * 20 + [odd, [1, 1]], [0] * 20 + [1, 1], 2000),
    }


def pipeline_cfg(drop_train: bool, drop_val: bool) -> dict:
    cfg = compose_cfg("deeplog_hdfs_dev", "t")
    cfg["model"]["training"]["max_epochs"] = 2
    cfg["model"]["history"] = 3
    cfg["split"]["drop_train_anomalies"] = drop_train
    cfg["split"]["drop_val_anomalies"] = drop_val
    return cfg


def test_s8_7_pipeline_refuses_pilot_split(tmp_path, monkeypatch):
    """S8-7 (D-dd63): refused before any detector is built or fitted and before any file."""

    def no_detector(*args, **kwargs):
        raise AssertionError("a detector was built for the pilot split")

    monkeypatch.setattr(pipeline, "get_detector", no_detector)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    vocab = tmp_path / "vocab.json"
    vocab.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="D-dd63") as err:
        pipeline.run_pipeline(
            pipeline_cfg(True, False),
            make_splits(),
            N_FEATURES,
            logging.getLogger("t_pilot_refused"),
            run_dir,
            vocab_path=vocab,
        )
    assert "D_val+" in str(err.value)
    assert list(run_dir.iterdir()) == []


def test_s8_7_dirty_train_ablation_still_runs(tmp_path):
    """S8-7 / S9-10: A2' keeps anomalies in train and val and must still run end to end."""
    logger = setup_logging(tmp_path)
    try:
        pipeline.run_pipeline(
            pipeline_cfg(False, False), make_splits(), N_FEATURES, logger, tmp_path
        )
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "scores.parquet").is_file()
