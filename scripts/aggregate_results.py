"""Write multi-seed result tables to results/tables/ (S7-3, S7-4); see configs/aggregate.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.aggregate import aggregate


@hydra.main(version_base="1.3", config_path="../configs", config_name="aggregate")
def main(cfg: DictConfig) -> None:
    for path in aggregate(OmegaConf.to_container(cfg, resolve=True)):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
