from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WINDOW_SCORES = ("min_prob", "count_outside_topg")


@pytest.mark.parametrize("experiment", ["deeplog_hdfs", "deeplog_hdfs_dev", "deeplog_hdfs_random"])
def test_deeplog_config_composes(experiment):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"experiment={experiment}", "run_name=t"])
    assert cfg.model.name == "deeplog"
    assert cfg.model.window_score in WINDOW_SCORES
    assert cfg.model.end_token is True  # HDFS sessions (D-a402)
    assert (cfg.model.history, cfg.model.top_g) == (10, 9)
    assert (cfg.model.num_layers, cfg.model.hidden_size) == (2, 64)
    assert cfg.model.device == cfg.device
    assert cfg.model.training.patience >= 1


def test_deeplog_experiments_differ_as_intended():
    def load(experiment):
        with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
            return compose(
                config_name="config", overrides=[f"experiment={experiment}", "run_name=t"]
            )

    assert load("deeplog_hdfs_random").split.mode == "random"
    assert load("deeplog_hdfs").split.mode == "chronological"
    assert load("deeplog_hdfs_dev").dataset.max_lines == 100000
    assert load("deeplog_hdfs").dataset.max_lines is None


@pytest.mark.parametrize("experiment", ["deeplog_bgl", "deeplog_bgl_outside_topg"])
def test_bgl_deeplog_has_no_end_token(experiment):
    """D-a402: BGL uses fixed windows, whose end is artificial."""
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"experiment={experiment}", "run_name=t"])
    assert cfg.dataset.grouping.mode == "fixed"
    assert cfg.model.end_token is False
