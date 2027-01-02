"""Table of the LLM's wrong decisions by cause; see configs/error_causes.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.error_causes import build


@hydra.main(version_base="1.3", config_path="../configs", config_name="error_causes")
def main(cfg: DictConfig) -> None:
    print(build(OmegaConf.to_container(cfg, resolve=True)))


if __name__ == "__main__":
    main()
