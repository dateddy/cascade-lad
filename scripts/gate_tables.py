"""Tables of gate 2 from stored runs; see configs/gate_tables.yaml.

Another table: python scripts/gate_tables.py --config-name <config>.
"""

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.evaluation.gate_tables import build, build_damage


@hydra.main(version_base="1.3", config_path="../configs", config_name="gate_tables")
def main(cfg: DictConfig) -> None:
    cfg = OmegaConf.to_container(cfg, resolve=True)
    print(f"wrote {build(cfg)}")
    if "damage" in cfg:
        print(f"wrote {build_damage(cfg)}")


if __name__ == "__main__":
    main()
