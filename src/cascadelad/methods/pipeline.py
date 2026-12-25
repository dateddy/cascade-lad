"""Run the Stage 5 pipeline on prepared splits: baselines + primary detector, one table.

`scripts/evaluate.py` composes the config and loads the splits; everything after that lives
here so it can be tested without Hydra or a data download.
"""

import hashlib
import json
import logging
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from cascadelad.detectors import get_detector
from cascadelad.detectors.base import Detector
from cascadelad.evaluation.dedup import unseen_count_vector_mask
from cascadelad.evaluation.report import format_ci_table, format_table
from cascadelad.methods.detector_only import RULE, MethodResult, run_detector_only
from cascadelad.methods.outputs import metrics_json, scores_frame
from cascadelad.training.trainer import BEST_FILE, CHECKPOINT_DIR
from cascadelad.utils.run import log_section

METRICS_FILE = "metrics.json"
SCORES_FILE = "scores.parquet"
CONFIG_FILE = "config.yaml"
VOCAB_HASH_FILE = "vocab_sha256.txt"
# Score-only (D7-0): these top-level keys must equal the source run's, so the loaded weights see
# the same data, vocab and seed they were trained with.
SCORE_FROM_KEYS = ("seed", "dataset", "parser", "split", "vocab")
# Model keys that may differ without changing the weights' meaning.
SCORE_FROM_FREE_MODEL_KEYS = ("window_score", "device", "training")


def check_end_token(cfg: Mapping) -> None:
    """Refuse an end-of-session target on fixed windows, whose end is artificial (D-a402)."""
    if cfg["dataset"]["grouping"]["mode"] == "fixed" and cfg["model"].get("end_token"):
        raise ValueError(
            "dataset.grouping.mode=fixed needs model.end_token=false, got true: "
            "the end of a fixed window is artificial (D-a402)"
        )


def check_val_is_clean(cfg: Mapping) -> None:
    """Refuse the pilot dataset D_val+ (validation period with its anomalous windows) here.

    D_val+ is read by the pilot's go/no-go and the hypothesis thresholds only (D-dd63): no
    detector fit, early stopping or threshold may see it. It is the split with clean train and
    anomalous val; the dirty-train ablation, with both flags false, is allowed (S9-10).
    """
    split = cfg["split"]
    if split["drop_train_anomalies"] and not split["drop_val_anomalies"]:
        raise ValueError(
            "split.drop_train_anomalies=true with split.drop_val_anomalies=false is the pilot "
            "dataset D_val+: detectors and thresholds must not read it (D-dd63)"
        )


def check_score_from(cfg: Mapping, source: Mapping) -> None:
    """Raise ValueError listing every config key that differs from the source run (D7-0)."""
    problems = [
        f"{key}: {cfg.get(key)!r} != {source.get(key)!r}"
        for key in SCORE_FROM_KEYS
        if cfg.get(key) != source.get(key)
    ]
    ours, theirs = cfg["model"], source.get("model", {})
    for key in sorted((set(ours) | set(theirs)) - set(SCORE_FROM_FREE_MODEL_KEYS)):
        if ours.get(key) != theirs.get(key):
            problems.append(f"model.{key}: {ours.get(key)!r} != {theirs.get(key)!r}")
    if problems:
        raise ValueError("score_from config mismatch:\n  " + "\n  ".join(problems))


def score_from_checkpoint(cfg: Mapping) -> Path | None:
    """best.pt of the run named by cfg["score_from"], or None when it is not set (D7-0)."""
    if cfg.get("score_from") is None:
        return None
    src = Path(cfg["score_from"])
    config_path = src / CONFIG_FILE
    best = src / CHECKPOINT_DIR / BEST_FILE
    for path in (config_path, best):
        if not path.is_file():
            raise FileNotFoundError(f"score_from: {path} not found")
    source_cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    check_score_from(cfg, source_cfg)
    return best


def record_vocab_hash(
    vocab_path: Path, run_dir: Path, score_from: str | None, logger: logging.Logger
) -> None:
    """Store the sha256 of vocab.json in `run_dir`, after comparing it with the source run's.

    The config check cannot see a vocab rebuilt by other data code or from other raw files; the
    loaded weights would then read the wrong template ids. Runs older than this file have no
    stored hash, so for them a warning is all that is possible.
    """
    digest = hashlib.sha256(Path(vocab_path).read_bytes()).hexdigest()
    if score_from is not None:
        source_file = Path(score_from) / VOCAB_HASH_FILE
        if source_file.is_file():
            source_digest = source_file.read_text(encoding="utf-8").strip()
            if digest != source_digest:
                raise ValueError(
                    f"score_from vocab mismatch: {vocab_path} has sha256 {digest}, "
                    f"{source_file} has {source_digest}"
                )
        else:
            logger.warning("score_from: %s not found, vocab not compared", source_file)
    (Path(run_dir) / VOCAB_HASH_FILE).write_text(f"{digest}\n", encoding="utf-8")


def describe_policy(threshold_cfg: Mapping) -> str:
    """e.g. "val_percentile(percentile=99)"."""
    args = ", ".join(f"{k}={v}" for k, v in threshold_cfg.items() if k != "method")
    return f"{threshold_cfg['method']}({args})"


def describe_detector(detector: Detector) -> str:
    """What the detector learned, for the [model] log section."""
    if hasattr(detector, "n_params"):
        return f"{detector.n_params} parameters"
    if hasattr(detector, "n_components_"):
        return f"{detector.n_components_} components"
    if hasattr(detector, "seen"):
        return f"{len(detector.seen)} train sequences"
    return "no parameters"


def run_pipeline(
    cfg: Mapping,
    splits: Mapping[str, pd.DataFrame],
    n_features: int,
    logger: logging.Logger,
    run_dir: Path,
    vocab_path: Path | None = None,
) -> dict:
    """Evaluate the trivial baselines and the primary detector on the test split.

    Baselines come first in the table (they are decided by a fixed rule, D-47fc); the primary
    detector (cfg["model"]) goes through the threshold policy cfg["threshold"]. Writes
    metrics.json and scores.parquet to `run_dir`. `vocab_path` is the vocab.json the splits were
    encoded with; its hash is stored in `run_dir` and, with score_from, checked first.
    """
    check_end_token(cfg)
    check_val_is_clean(cfg)
    policy = cfg["threshold"]
    checkpoint = score_from_checkpoint(cfg)
    if vocab_path is None:
        logger.warning("no vocab_path given: vocab hash neither stored nor compared")
    else:
        record_vocab_hash(vocab_path, run_dir, cfg.get("score_from"), logger)
    detectors: dict[str, Detector] = {}
    rules: dict[str, float | None] = {}
    for name, bcfg in cfg["baselines"].items():
        detectors[name] = get_detector(bcfg, n_features)
        rules[name] = bcfg["rule_threshold"]
    primary = cfg["model"]["name"]
    detectors[primary] = get_detector(cfg["model"], n_features)
    rules[primary] = None

    for det in detectors.values():
        det.attach_run_dir(run_dir)
    info = detectors[primary].load_checkpoint(checkpoint) if checkpoint else None

    # [model] comes before training so the per-epoch lines that follow match the log order.
    log_section(
        logger,
        "model",
        {
            "n_features": n_features,
            **{
                name: f"{det.n_params} parameters"
                for name, det in detectors.items()
                if hasattr(det, "n_params")
            },
            **(
                {"score_from": f"{checkpoint} (best epoch {info['best_epoch']}, no training)"}
                if info
                else {}
            ),
        },
    )

    # Dedup view (D-8293): built once from event ids only, shared by every method.
    dedup_mask = None
    if cfg["evaluation"].get("dedup", False):
        dedup_mask = unseen_count_vector_mask(
            splits["train"]["event_ids"], splits["test"]["event_ids"]
        )

    results: dict[str, MethodResult] = {
        name: run_detector_only(
            name,
            det,
            splits,
            policy,
            rules[name],
            cfg["evaluation"],
            eval_mask=dedup_mask,
            fit=not (checkpoint and name == primary),
        )
        for name, det in detectors.items()
    }

    log_section(
        logger,
        "fit",
        {
            **{f"{name}": describe_detector(det) for name, det in detectors.items()},
            **{
                f"{name} threshold": f"{res.threshold:.6g} ({res.threshold_method}, "
                f"val flag rate {res.val_flag_rate:.4f})"
                for name, res in results.items()
            },
        },
    )

    rows = {name: [res.metrics] for name, res in results.items()}
    ev = cfg["evaluation"]
    common = {
        "dataset": cfg["dataset"]["name"],
        "split": cfg["split"]["mode"],
        "seeds": [cfg["seed"]],
        "decimals": ev["decimals"],
    }
    threshold_label = f"{describe_policy(policy)}; trivial baselines: {RULE}"
    logger.info("[eval]")
    logger.info(
        "\n%s", format_table(rows, threshold=threshold_label, ddof=ev["std_ddof"], **common)
    )
    logger.info(
        "\n%s",
        format_ci_table(rows, ci_level=ev["bootstrap"]["ci_level"], **common),
    )
    if dedup_mask is not None:
        primary_dedup = results[primary].dedup_metrics
        logger.info(
            "dedup: kept %d of %d test sessions (%d anomalous)",
            primary_dedup["n_sessions"],
            len(dedup_mask),
            primary_dedup["n_anomalies"],
        )
        dedup_rows = {name: [res.dedup_metrics] for name, res in results.items()}
        dedup_common = {
            **common,
            "split": f"{common['split']} (dedup: count vector unseen in train)",
        }
        logger.info(
            "\n%s",
            format_table(
                dedup_rows, threshold=threshold_label, ddof=ev["std_ddof"], **dedup_common
            ),
        )
        logger.info(
            "\n%s",
            format_ci_table(dedup_rows, ci_level=ev["bootstrap"]["ci_level"], **dedup_common),
        )

    run_dir = Path(run_dir)
    metrics = metrics_json(
        results[primary],
        {name: res for name, res in results.items() if name != primary},
        max_lines=cfg["dataset"].get("max_lines"),
    )
    (run_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    scores_frame(list(results.values()), splits).to_parquet(run_dir / SCORES_FILE, index=False)
    log_section(
        logger,
        "outputs",
        {"run_dir": run_dir, "metrics": run_dir / METRICS_FILE, "scores": run_dir / SCORES_FILE},
    )
    return {"metrics": metrics, "results": results}
