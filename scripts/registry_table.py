"""Appendix table of RQ4 for the v0.3 cascade; see configs/registry_table.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.registry_table import build


@hydra.main(version_base="1.3", config_path="../configs", config_name="registry_table")
def main(cfg: DictConfig) -> None:
    print(f"wrote {build(OmegaConf.to_container(cfg, resolve=True))}")


if __name__ == "__main__":
    main()
