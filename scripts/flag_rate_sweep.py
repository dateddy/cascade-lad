"""Write the D7-2 val flag-rate diagnostic table; see configs/flag_rate_sweep.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.analysis.flag_rate_sweep import run_sweep


@hydra.main(version_base="1.3", config_path="../configs", config_name="flag_rate_sweep")
def main(cfg: DictConfig) -> None:
    print(f"wrote {run_sweep(OmegaConf.to_container(cfg, resolve=True))}")


if __name__ == "__main__":
    main()
