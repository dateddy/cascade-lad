"""Ablation tables of gate 2 from stored runs; see configs/gate_tables.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.gate_tables import build


@hydra.main(version_base="1.3", config_path="../configs", config_name="gate_tables")
def main(cfg: DictConfig) -> None:
    print(f"wrote {build(OmegaConf.to_container(cfg, resolve=True))}")


if __name__ == "__main__":
    main()
