import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.utils.fetch_slice import fetch_slice


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    fetch_slice(OmegaConf.to_container(cfg.dataset, resolve=True))


if __name__ == "__main__":
    main()
