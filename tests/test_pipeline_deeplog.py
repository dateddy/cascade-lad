import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.methods.pipeline import run_pipeline
from cascadelad.utils.run import setup_logging

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
N_FEATURES = 8


def load_cfg() -> dict:
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(config_name="config", overrides=["experiment=deeplog_hdfs_dev", "run_name=t"])
    plain = OmegaConf.to_container(cfg, resolve=True)
    plain["model"]["training"]["max_epochs"] = 2
    plain["model"]["history"] = 3
    return plain


def split(sequences, labels, start) -> pd.DataFrame:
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


def make_splits():
    def normal(n, start):
        return split([[2, 3, 4, 5] * 3] * n, [0] * n, start)

    test_seqs = [[2, 3, 4, 5] * 3] * 20 + [[2, 3, 1, 5], [1, 1], [2, 3, 4, 1]]
    return {
        "train": normal(30, 0),
        "val": normal(10, 1000),
        "test": split(test_seqs, [0] * 20 + [1] * 3, 2000),
    }


@pytest.fixture
def run(tmp_path):
    logger = setup_logging(tmp_path)  # the detector logs epochs to the "cascadelad" logger
    out = run_pipeline(load_cfg(), make_splits(), N_FEATURES, logger, tmp_path)
    yield tmp_path, out
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def test_pipeline_deeplog_writes_parquet_with_diagnostics(run):
    """S6-5 part 2: scores.parquet has n_outside_topg and n_unk, with n_unk <= n_outside_topg."""
    run_dir, _ = run
    scores = pd.read_parquet(run_dir / "scores.parquet")
    assert {"score_deeplog", "pred_deeplog", "n_outside_topg", "n_unk"} <= set(scores.columns)
    assert len(scores) == 10 + 23
    assert (scores["n_unk"] <= scores["n_outside_topg"]).all()
    test = scores[scores["split"] == "test"].reset_index(drop=True)
    assert test["n_unk"].tolist()[20:] == [1, 2, 1]
    assert np.isfinite(scores["score_deeplog"]).all()


def test_pipeline_deeplog_writes_checkpoints_and_history(run):
    run_dir, _ = run
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert (run_dir / "checkpoints" / "last.pt").is_file()
    assert len(pd.read_csv(run_dir / "history.csv")) == 2


def test_pipeline_deeplog_metrics_and_log(run):
    run_dir, out = run
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["threshold_method"] == "val_percentile"
    assert metrics["threshold_split"] == "val"
    assert set(metrics["baselines"]) == {"always_anomaly", "unseen_sequence"}
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert "deeplog" in log and "parameters" in log
    assert "epoch 1 " in log and "epoch 2 " in log  # one line per epoch
    assert log.index("[model]") < log.index("epoch 1 ") < log.index("[eval]")
