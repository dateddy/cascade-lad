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
    assert plain["methods"] == []
    for path in plain["reported_files"]:
        assert (ROOT / path).is_file()


def test_reported_files_parse_empty():
    for name in ("hdfs", "bgl"):
        cfg = OmegaConf.load(CONFIGS / "reported" / f"{name}.yaml")
        assert cfg.dataset == name
        assert list(cfg.reported) == []
