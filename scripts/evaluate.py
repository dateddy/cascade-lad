from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.data.prepare import SPLITS, load_split, prepare
from cascadelad.data.vocab import Vocab
from cascadelad.methods.pipeline import run_pipeline
from cascadelad.utils.run import experiment_config_path, start_run


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_dir, logger = start_run(cfg, experiment_config_path())
    plain = OmegaConf.to_container(cfg, resolve=True)
    out_dir = prepare(plain, logger)
    splits = {name: load_split(out_dir, name) for name in SPLITS}
    vocab_path = Path(out_dir) / "vocab.json"
    vocab = Vocab.from_json(vocab_path)
    run_pipeline(plain, splits, vocab.size, logger, run_dir, vocab_path=vocab_path)


if __name__ == "__main__":
    main()
