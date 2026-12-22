"""Run the LLM verifier on a chosen set of windows; see configs/experiment/verify_bgl_smoke.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.utils.run import experiment_config_path, start_run
from cascadelad.verifiers.runner import run


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_dir, logger = start_run(cfg, experiment_config_path())
    run(OmegaConf.to_container(cfg, resolve=True), run_dir, logger)


if __name__ == "__main__":
    main()
