"""Figures of gate 2 from stored runs; see configs/gate_figures.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.gate_figures import build


@hydra.main(version_base="1.3", config_path="../configs", config_name="gate_figures")
def main(cfg: DictConfig) -> None:
    for path in build(OmegaConf.to_container(cfg, resolve=True)):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
