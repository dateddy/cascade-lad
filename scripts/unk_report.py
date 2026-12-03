import json
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from cascadelad.analysis.unk_report import build_report
from cascadelad.data.prepare import processed_key
from cascadelad.utils.run import experiment_config_path, start_run


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_dir, logger = start_run(cfg, experiment_config_path())
    plain = OmegaConf.to_container(cfg, resolve=True)
    processed_dir = Path(cfg.paths.processed_dir) / processed_key(plain)
    parsed_dir = Path(cfg.parser.parsed_dir) / cfg.unk_report.parsed_key
    logger.info("[data]")
    logger.info("  processed_dir: %s", processed_dir)
    logger.info("  parsed_dir: %s", parsed_dir)
    report = build_report(processed_dir, parsed_dir, plain["unk_report"])
    (run_dir / "unk_report.json").write_text(
        json.dumps(report, indent=1, default=str), encoding="utf-8"
    )
    logger.info("[outputs]")
    logger.info("  unk_report: %s", run_dir / "unk_report.json")


if __name__ == "__main__":
    main()
