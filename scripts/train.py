import hydra
from omegaconf import DictConfig

from cascadelad.utils.run import experiment_config_path, start_run


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_dir, logger = start_run(cfg, experiment_config_path())
    logger.info("[outputs]")
    logger.info("  run_dir: %s", run_dir)


if __name__ == "__main__":
    main()
