from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_aggregate_config_composes():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(config_name="aggregate")
    plain = OmegaConf.to_container(cfg, resolve=True)
    assert plain["runs_dir"] == "runs"
    assert plain["output_dir"] == "results/tables"
    assert plain["min_seeds"] == 3
    assert plain["decimals"] == plain["evaluation"]["decimals"] == 4
    assert plain["std_ddof"] == plain["evaluation"]["std_ddof"] == 1
    assert {"seed", "run_name", "split.seed"} <= set(plain["ignore_config_keys"])
    assert "score_from" in plain["ignore_config_keys"]  # D7-1: source run differs per seed
    assert [m["label"] for m in plain["methods"]] == [
        "pca",
        "deeplog",
        "deeplog_noend",
        "deeplog_noend_outside_topg (diagnostic)",
    ]
    runs = {m["label"]: m["runs"] for m in plain["methods"]}
    assert "2026-12-10_bgl_deeplog_chrono_seed*" in runs["deeplog"]  # D-3500: old row stays
    for method in plain["methods"]:
        assert method["runs"] and all("random" not in pattern for pattern in method["runs"])
    for path in plain["reported_files"]:
        assert (ROOT / path).is_file()


def test_reported_files_have_source_and_metrics():
    for name in ("hdfs", "bgl"):
        cfg = OmegaConf.load(CONFIGS / "reported" / f"{name}.yaml")
        assert cfg.dataset == name
        assert cfg.reported, "S7-4: reported rows are filled (D-41ad)"
        for entry in cfg.reported:
            assert entry.source and entry.split and entry.method
            assert {"precision", "recall", "f1"} <= set(entry.metrics)


def test_aggregate_config_lists_gate_runs():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(config_name="aggregate")
    assert list(cfg.gate_runs) == [  # exact names, no glob (D-133c)
        "2026-12-25_bgl_gate_baselines_test_seed012",
        "2026-12-25_bgl_gate_baselines_val_seed012",
        "2026-12-25_hdfs_gate_baselines_test_seed012",
    ]
