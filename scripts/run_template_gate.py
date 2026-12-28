"""Run gate 2 of spec v0.4; see configs/experiment/template_gate_bgl_folds.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.methods.template_gate_run import run
from cascadelad.utils.run import experiment_config_path, start_run


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_dir, logger = start_run(cfg, experiment_config_path())
    run(OmegaConf.to_container(cfg, resolve=True), run_dir, logger)


if __name__ == "__main__":
    main()
