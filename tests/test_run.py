import logging
import re
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from cascadelad.utils.run import (
    create_run_dir,
    experiment_config_path,
    hydra_overrides,
    start_run,
)
from cascadelad.utils.seed import set_seed


@pytest.fixture
def cfg(tmp_path):
    return OmegaConf.create(
        {
            "run_name": "t",
            "seed": 0,
            "device": "cpu",
            "overwrite": False,
            "paths": {"runs_dir": str(tmp_path)},
        }
    )


@pytest.fixture(autouse=True)
def close_log_handlers():
    yield
    logger = logging.getLogger("cascadelad")
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def test_start_run_writes_files(cfg, tmp_path):
    run_dir, _ = start_run(cfg, "configs/config.yaml")
    assert run_dir == tmp_path / "t"
    for name in ("config.yaml", "git_commit.txt", "run.log"):
        assert (run_dir / name).is_file()
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert "[setup]" in log
    assert "seed: 0" in log
    assert re.match(
        r"^(\w+|unknown) (clean|dirty)$", (run_dir / "git_commit.txt").read_text().strip()
    )


def test_create_run_dir_refuses_non_empty(tmp_path):
    run_dir = create_run_dir(tmp_path, "r")
    (run_dir / "x.txt").write_text("x")
    with pytest.raises(FileExistsError):
        create_run_dir(tmp_path, "r")
    assert create_run_dir(tmp_path, "r", overwrite=True) == run_dir


def test_set_seed_reproducible():
    set_seed(1)
    a = np.random.rand()
    set_seed(1)
    assert np.random.rand() == a


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def hydra_env():
    """Compose with the Hydra runtime config and register it as the active HydraConfig."""

    def _compose(overrides):
        with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
            composed = compose(config_name="config", overrides=overrides, return_hydra_config=True)
        HydraConfig.instance().set_config(composed)
        return composed

    yield _compose
    HydraConfig.instance().cfg = None
    GlobalHydra.instance().clear()


@pytest.fixture
def no_hydra():
    saved = HydraConfig.instance().cfg
    HydraConfig.instance().cfg = None
    yield
    HydraConfig.instance().cfg = saved


def test_experiment_config_path_with_experiment(hydra_env):
    hydra_env(["experiment=prepare_bgl_dev", "run_name=t"])
    assert experiment_config_path() == "configs/experiment/prepare_bgl_dev.yaml"


def test_experiment_config_path_without_experiment(hydra_env):
    hydra_env(["run_name=t"])
    assert experiment_config_path() == "configs/config.yaml"


def test_experiment_config_path_outside_hydra_raises(no_hydra):
    with pytest.raises(ValueError):
        experiment_config_path()


def test_hydra_overrides_lists_task_overrides(hydra_env):
    hydra_env(["experiment=prepare_bgl_dev", "run_name=t"])
    assert hydra_overrides() == ["experiment=prepare_bgl_dev", "run_name=t"]


def test_hydra_overrides_empty_outside_hydra(no_hydra):
    assert hydra_overrides() == []


def test_start_run_logs_overrides(hydra_env, tmp_path):
    composed = hydra_env(["experiment=prepare_bgl_dev", f"paths.runs_dir={tmp_path}", "run_name=t"])
    task_cfg = OmegaConf.masked_copy(composed, [k for k in composed if k != "hydra"])
    run_dir, _ = start_run(task_cfg, experiment_config_path())
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert "config: configs/experiment/prepare_bgl_dev.yaml" in log
    assert "overrides: ['experiment=prepare_bgl_dev'" in log


@pytest.fixture
def source_run(tmp_path):
    """A finished run dir named "src", with a nested file, and its content by relative path."""
    src = tmp_path / "src"
    (src / "checkpoints").mkdir(parents=True)
    for name in ("config.yaml", "git_commit.txt", "run.log", "metrics.json", "checkpoints/best.pt"):
        (src / name).write_text(f"original {name}", encoding="utf-8")
    return src


def dir_content(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("spelling", ["src", "other/../src"])
def test_start_run_refuses_score_from_dir(cfg, tmp_path, source_run, spelling):
    """run_name = the score_from run: refused before any write, even with overwrite=true."""
    before = dir_content(source_run)
    cfg.run_name = "src"
    cfg.overwrite = True
    cfg.score_from = f"{tmp_path.as_posix()}/{spelling}"
    with pytest.raises(ValueError, match=r"run_name.*score_from"):
        start_run(cfg, "configs/config.yaml")
    assert dir_content(source_run) == before


def test_start_run_allows_other_dir_with_score_from(cfg, tmp_path, source_run):
    before = dir_content(source_run)
    cfg.score_from = str(source_run)
    run_dir, _ = start_run(cfg, "configs/config.yaml")
    assert run_dir == tmp_path / "t"
    assert (run_dir / "config.yaml").is_file()
    assert dir_content(source_run) == before
