"""One offline HTML page that replays the BGL test results of v0.4; see configs/demo.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.demo import build


@hydra.main(version_base="1.3", config_path="../configs", config_name="demo")
def main(cfg: DictConfig) -> None:
    print(build(OmegaConf.to_container(cfg, resolve=True)))


if __name__ == "__main__":
    main()
