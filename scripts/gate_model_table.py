"""Ablation table of the model that gate 2 asks; see configs/gate_model_table.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.gate_tables import build_models


@hydra.main(version_base="1.3", config_path="../configs", config_name="gate_model_table")
def main(cfg: DictConfig) -> None:
    print(f"wrote {build_models(OmegaConf.to_container(cfg, resolve=True))}")


if __name__ == "__main__":
    main()
