"""F1 and J of the v0.3 cascade against its LLM cost; see configs/cost_figure.yaml."""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.cost_figure import build


@hydra.main(version_base="1.3", config_path="../configs", config_name="cost_figure")
def main(cfg: DictConfig) -> None:
    print(f"wrote {build(OmegaConf.to_container(cfg, resolve=True))}")


if __name__ == "__main__":
    main()
