"""Table G: v0.4 and v0.3 on one period; see configs/experiment/compare_gates_bgl_test.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.gate_comparison import run
from cascadelad.utils.run import experiment_config_path, start_run


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_dir, logger = start_run(cfg, experiment_config_path())
    run(OmegaConf.to_container(cfg, resolve=True), run_dir, logger)


if __name__ == "__main__":
    main()
