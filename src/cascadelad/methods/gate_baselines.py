"""Baselines without an LLM (S8-9, spec 3.5 and 4.3): keyword, detector + filter, routing-only.

The detector is not trained: each seed loads the weights of its source run, and its scores must
equal that run's bit for bit. Order of a run: predictions first (nothing above `read_labels`
reads a label column, except the loader inside `load_content`, which returns content alone),
then labels once, then the metrics.
"""

import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from cascadelad.data.prepare import processed_key, unk_rate_label
from cascadelad.data.vocab import Vocab
from cascadelad.detectors import get_detector
from cascadelad.detectors.base import WINDOW_COLUMNS
from cascadelad.evaluation.metrics import (
    bootstrap_ci,
    calendar_days,
    classification_metrics,
    undefined_j_resamples,
)
from cascadelad.evaluation.report import evaluate, format_ci_table, format_table
from cascadelad.evaluation.thresholds import Decision, apply_threshold, compute_decision
from cascadelad.methods.pipeline import (
    check_end_token,
    check_val_is_clean,
    describe_policy,
    record_vocab_hash,
    score_from_checkpoint,
)
from cascadelad.utils.run import log_section
from cascadelad.verifiers.new_templates import (
    TemplateKey,
    check_join,
    count_keys,
    read_parsed,
    train_templates,
    window_keys,
)
from cascadelad.verifiers.normalize import line_digests, window_digest
from cascadelad.verifiers.windows import load_content

PERIODS = ("validation", "test")
CI_UNITS = ("day", "block")
# The only columns read from a processed split before predictions exist: no label among them.
WINDOW_READ_COLUMNS = ["group_id", "event_ids", "timestamp", "line_pos"]
LABEL_READ_COLUMNS = ["group_id", "label"]
SOURCE_SCORE_COLUMN = "score_deeplog"
MEAN_KEYS = ("precision", "recall", "f1", "specificity", "mcc")
ALL_SEEDS = "all"  # key of the keyword row, which has no seed
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.parquet"


# ---- the rules: pure functions -------------------------------------------------------------


def keyword_flags(
    period_keys: Sequence[Sequence[TemplateKey | None]],
    line_pos: Sequence[Sequence[int]],
    line_has_keyword: np.ndarray,
) -> np.ndarray:
    """1 iff some line of the window that belongs to a new template holds a keyword (spec 4.3)."""
    flags = [
        any(
            key is not None and line_has_keyword[pos]
            for key, pos in zip(keys, positions, strict=True)
        )
        for keys, positions in zip(period_keys, line_pos, strict=True)
    ]
    return np.asarray(flags, dtype=np.int8)


def gate1_decision(
    val_scores: np.ndarray, val_has_new: np.ndarray, threshold_cfg: Mapping
) -> Decision:
    """Gate-1 threshold from the D_val windows with an empty N(S) only (D-700e)."""
    known = ~np.asarray(val_has_new, dtype=bool)
    return compute_decision(np.asarray(val_scores, dtype=float)[known], threshold_cfg)


def filter_mask(train_digests: frozenset[bytes], window_digests: Sequence[bytes]) -> np.ndarray:
    """True where the window's n(S) equals the n(S) of a train window."""
    return np.asarray([d in train_digests for d in window_digests], dtype=bool)


def detector_filter_flags(detector_flags: np.ndarray, in_train: np.ndarray) -> np.ndarray:
    """Detector-only flags with every window found in train cleared."""
    keep = (np.asarray(detector_flags) == 1) & ~np.asarray(in_train, dtype=bool)
    return keep.astype(np.int8)


def routing_only_flags(
    has_new: np.ndarray, gate1_flags: np.ndarray, in_train: np.ndarray
) -> np.ndarray:
    """1 with a new template; else the gate-1 flag, unless the filter finds the window in train.

    The filter never clears a window with a new template.
    """
    gate1 = (np.asarray(gate1_flags) == 1) & ~np.asarray(in_train, dtype=bool)
    return (np.asarray(has_new, dtype=bool) | gate1).astype(np.int8)


# ---- inputs --------------------------------------------------------------------------------


def scan_content(content: pd.Series, keywords: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """One pass over the lines: (digest of n(line), "holds a keyword, in any case") per line."""
    pattern = re.compile("|".join(re.escape(word) for word in keywords), re.IGNORECASE)
    has_keyword = np.zeros(len(content), dtype=bool)

    def lines():
        for i, text in enumerate(content):
            has_keyword[i] = pattern.search(text) is not None
            yield text

    return line_digests(lines()), has_keyword


def read_windows(processed_dir: Path, split: str) -> pd.DataFrame:
    """One processed split without its label columns."""
    return pd.read_parquet(Path(processed_dir) / f"{split}.parquet", columns=WINDOW_READ_COLUMNS)


def read_labels(processed_dir: Path, split: str, group_ids: Sequence[str]) -> np.ndarray:
    """Window labels in the order of `group_ids`. The only place a label column is read."""
    frame = pd.read_parquet(Path(processed_dir) / f"{split}.parquet", columns=LABEL_READ_COLUMNS)
    return frame.set_index("group_id").loc[list(group_ids), "label"].to_numpy()


def _require_processed(processed_dir: Path, experiment: str) -> None:
    names = ("vocab.json", "train.parquet", "val.parquet", "test.parquet")
    if not all((processed_dir / name).is_file() for name in names):
        raise FileNotFoundError(
            f"processed dataset not found: {processed_dir}. Run experiment={experiment} first."
        )


def check_pilot_val(main_val: pd.DataFrame, pilot_val: pd.DataFrame) -> None:
    """Every main val window is in D_val+, with the same events and in the same order."""
    shared = pilot_val[pilot_val["group_id"].isin(set(main_val["group_id"]))]
    if shared["group_id"].tolist() != main_val["group_id"].tolist():
        raise ValueError("D_val+ does not hold every main val window in the same order")
    for group_id, ours, theirs in zip(
        main_val["group_id"], main_val["event_ids"], shared["event_ids"], strict=True
    ):
        if not np.array_equal(ours, theirs):
            raise ValueError(f"window {group_id}: event_ids differ between D_val and D_val+")


# ---- detector ------------------------------------------------------------------------------


def check_same_scores(
    split: str, group_ids: Sequence[str], scores: np.ndarray, source: pd.DataFrame
) -> None:
    """ValueError unless `scores` are exactly the source run's on the same windows."""
    rows = source[source["split"] == split]
    if rows["group_id"].tolist() != list(group_ids):
        raise ValueError(f"{split}: windows differ from the source run's scores.parquet")
    saved = rows[SOURCE_SCORE_COLUMN].to_numpy()
    if not np.array_equal(scores, saved):
        differ = scores != saved
        raise ValueError(
            f"{split}: {int(differ.sum())} of {len(saved)} scores differ from the source run, "
            f"largest difference {np.abs(scores - saved).max():.3g}"
        )


def seed_scores(
    cfg: Mapping,
    seed: int,
    n_features: int,
    splits: Mapping[str, pd.DataFrame],
    vocab_path: Path,
    run_dir: Path,
    logger: logging.Logger,
) -> tuple[dict[str, np.ndarray], Decision, object, str]:
    """Scores of main val, main test and the period windows for one seed, after all checks.

    Returns (scores, detector-only decision, detector, source run dir).
    """
    source_run = cfg["gate_baselines"]["source_run"].format(seed=seed)
    cfg_k = {**cfg, "seed": seed, "score_from": source_run}
    checkpoint = score_from_checkpoint(cfg_k)
    detector = get_detector(cfg_k["model"], n_features)
    detector.load_checkpoint(checkpoint)
    record_vocab_hash(vocab_path, run_dir, source_run, logger)

    columns = list(WINDOW_COLUMNS)
    source = pd.read_parquet(
        Path(source_run) / "scores.parquet", columns=["split", "group_id", SOURCE_SCORE_COLUMN]
    )
    scores = {}
    for split in ("val", "test"):
        scores[split] = detector.score(splits[split][columns])
        check_same_scores(split, splits[split]["group_id"], scores[split], source)

    decision = compute_decision(scores["val"], cfg["threshold"])
    saved = json.loads((Path(source_run) / METRICS_FILE).read_text(encoding="utf-8"))
    if (decision.tau, decision.inclusive) != (saved["threshold"], saved["threshold_inclusive"]):
        raise ValueError(
            f"detector-only threshold ({decision.tau!r}, inclusive={decision.inclusive}) differs "
            f"from {source_run} ({saved['threshold']!r}, {saved['threshold_inclusive']})"
        )
    return scores, decision, detector, source_run


def pilot_scores(
    detector, main_val: pd.DataFrame, val_scores: np.ndarray, pilot_val: pd.DataFrame
) -> np.ndarray:
    """D_val+ scores: the main val ones are reused, only the extra windows are scored.

    A separate call keeps the batches of the main val windows unchanged.
    """
    by_id = dict(zip(main_val["group_id"], val_scores, strict=True))
    extra = pilot_val[~pilot_val["group_id"].isin(by_id)]
    if len(extra):
        extra_scores = detector.score(extra[list(WINDOW_COLUMNS)])
        by_id.update(zip(extra["group_id"], extra_scores, strict=True))
    return np.asarray([by_id[g] for g in pilot_val["group_id"]], dtype=float)


# ---- evaluation ----------------------------------------------------------------------------


def _ci_args(cfg: Mapping, timestamps: np.ndarray) -> dict:
    """Resampling unit of the intervals: calendar days (BGL) or blocks of rows (HDFS)."""
    unit = cfg["gate_baselines"]["ci_unit"]
    if unit == "day":
        return {"block_length": None, "clusters": calendar_days(timestamps)}
    return {"block_length": cfg["evaluation"]["bootstrap"]["block_length"], "clusters": None}


def score_row(
    cfg: Mapping,
    y_true: np.ndarray,
    pred: np.ndarray,
    scores: np.ndarray | None,
    timestamps: np.ndarray,
) -> dict:
    """One table row over the whole period, through `evaluate` (invariant 7)."""
    boot = cfg["evaluation"]["bootstrap"]
    return evaluate(
        y_true,
        pred,
        scores,
        cfg["evaluation"]["flag_rates"],
        ci_metrics=cfg["gate_baselines"]["ci_metrics"],
        n_resamples=boot["n_resamples"],
        seed=boot["seed"],
        ci_level=boot["ci_level"],
        **_ci_args(cfg, timestamps),
    )


def flagged_view(
    cfg: Mapping,
    y_true: np.ndarray,
    pred: np.ndarray,
    routed: np.ndarray,
    timestamps: np.ndarray,
) -> dict:
    """The system on the windows routing-only flags (spec H1): what it clears and what it loses."""
    boot = cfg["evaluation"]["bootstrap"]
    mask = np.asarray(routed) == 1
    y, p = np.asarray(y_true)[mask], np.asarray(pred)[mask]
    anomalous, cleared = y == 1, p == 0
    out = {
        "n_anomalous": int(anomalous.sum()),
        "n_normal": int((~anomalous).sum()),
        "fp_cleared": int((~anomalous & cleared).sum()),
        "tp_lost": int((anomalous & cleared).sum()),
    }
    if not mask.any():  # routing-only flags nothing: no J, on the data or on any resample
        nan = float("nan")
        return {
            **out,
            "spec_flag": 0.0,
            "rec_flag": 0.0,
            "j": nan,
            "j_ci_low": nan,
            "j_ci_high": nan,
            "j_undefined_resamples": boot["n_resamples"],
        }
    unit = _ci_args(cfg, np.asarray(timestamps)[mask])
    metrics = classification_metrics(y, p)
    j, low, high = bootstrap_ci(
        y, p, ("j",), boot["n_resamples"], boot["seed"], boot["ci_level"], **unit
    )["j"]
    return {
        **out,
        "spec_flag": metrics["specificity"],
        "rec_flag": metrics["recall"],
        "j": j,
        "j_ci_low": low,
        "j_ci_high": high,
        "j_undefined_resamples": undefined_j_resamples(
            y, boot["n_resamples"], boot["seed"], **unit
        ),
    }


def evaluate_rows(
    cfg: Mapping,
    y_true: np.ndarray,
    keyword: np.ndarray,
    preds: Mapping[int, Mapping[str, np.ndarray]],
    scores: Mapping[int, np.ndarray],
    timestamps: np.ndarray,
) -> dict:
    """{method: {"seed<k>" or "all": row}}; each row has a "flagged" view.

    The keyword rule has no seed, but its flagged view depends on the seed's routing-only
    windows, so its "flagged" holds one view per seed.
    """
    keyword_row = score_row(cfg, y_true, keyword, None, timestamps)
    keyword_row["flagged"] = {
        f"seed{k}": flagged_view(cfg, y_true, keyword, p["routing_only"], timestamps)
        for k, p in preds.items()
    }
    rows = {"keyword": {ALL_SEEDS: keyword_row}}
    for method in ("detector_only", "detector_filter", "routing_only"):
        rows[method] = {}
        for k, p in preds.items():
            score = scores[k] if method == "detector_only" else None
            row = score_row(cfg, y_true, p[method], score, timestamps)
            row["flagged"] = flagged_view(cfg, y_true, p[method], p["routing_only"], timestamps)
            rows[method][f"seed{k}"] = row
    return rows


def format_flagged_table(rows: Mapping, seeds: Sequence[int], decimals: int) -> str:
    """Markdown table of the flagged views, one line per method and seed."""
    header = ["method", "seed", "anomalous", "normal", "FP cleared", "TP lost",
              "Spec_flag", "Rec_flag", "J", "J CI", "no-J resamples"]  # fmt: skip
    lines = [
        "windows flagged by routing_only of the same seed",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---", *["---:"] * (len(header) - 1)]) + "|",
    ]
    for method, runs in rows.items():
        for seed in seeds:
            key = f"seed{seed}"
            view = runs[ALL_SEEDS]["flagged"][key] if ALL_SEEDS in runs else runs[key]["flagged"]
            num = {
                name: "n/a" if np.isnan(view[name]) else f"{view[name]:.{decimals}f}"
                for name in ("spec_flag", "rec_flag", "j", "j_ci_low", "j_ci_high")
            }
            cells = [
                method,
                seed,
                view["n_anomalous"],
                view["n_normal"],
                view["fp_cleared"],
                view["tp_lost"],
                num["spec_flag"],
                num["rec_flag"],
                num["j"],
                f"[{num['j_ci_low']}, {num['j_ci_high']}]",
                view["j_undefined_resamples"],
            ]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines) + "\n"


def _write_metrics(metrics: dict, run_dir: Path) -> Path:
    path = Path(run_dir) / METRICS_FILE
    path.write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    return path


# ---- the run -------------------------------------------------------------------------------


def run(cfg: Mapping, run_dir: Path, logger: logging.Logger) -> None:
    """One S8-9 run: every baseline without an LLM, on one period, for all detector seeds."""
    gb = cfg["gate_baselines"]
    period, seeds = gb["period"], list(gb["seeds"])
    if period not in PERIODS:
        raise ValueError(f"unknown gate_baselines.period {period!r}, expected one of {PERIODS}")
    if gb["ci_unit"] not in CI_UNITS:
        raise ValueError(f"unknown gate_baselines.ci_unit {gb['ci_unit']!r}, expected {CI_UNITS}")
    check_val_is_clean(cfg)
    check_end_token(cfg)
    dataset = cfg["dataset"]["name"]
    if period == "validation" and cfg["dataset"]["grouping"]["mode"] != "fixed":
        raise ValueError("gate_baselines.period=validation needs dataset.grouping.mode=fixed")

    processed_root = Path(cfg["paths"]["processed_dir"])
    main_dir = processed_root / processed_key(cfg)
    _require_processed(main_dir, f"prepare_{dataset}")
    period_dir, period_split = main_dir, "test"
    if period == "validation":
        pilot_cfg = {**cfg, "split": {**cfg["split"], "drop_val_anomalies": False}}
        period_dir, period_split = processed_root / processed_key(pilot_cfg), "val"
        _require_processed(period_dir, f"prepare_{dataset}_pilot")
        if (period_dir / "vocab.json").read_bytes() != (main_dir / "vocab.json").read_bytes():
            raise ValueError(f"vocab.json differs between {main_dir} and {period_dir}")
    parsed_dir = Path(cfg["parser"]["parsed_dir"]) / gb["parsed_key"]

    # Content first, and released before any window is loaded (HDFS has 11.2M lines).
    digests = has_keyword = None
    if not gb["count_only"]:
        content = load_content(cfg["dataset"])
        digests, has_keyword = scan_content(content, gb["keywords"])
        del content

    splits = {name: read_windows(main_dir, name) for name in ("train", "val", "test")}
    period_windows = splits["test"]
    if period == "validation":
        period_windows = read_windows(period_dir, "val")
        check_pilot_val(splits["val"], period_windows)

    vocab = Vocab.from_json(main_dir / "vocab.json")
    parsed = read_parsed(parsed_dir)
    if digests is not None and len(digests) != len(parsed):
        raise ValueError(f"{len(digests)} log lines, but {len(parsed)} parsed lines")
    for windows in (splits["train"], splits["val"], period_windows):
        check_join(windows, parsed, vocab)
    templates = train_templates(vocab, splits["train"]["line_pos"], parsed)
    val_keys = window_keys(splits["val"], parsed, templates)
    period_keys = window_keys(period_windows, parsed, templates)
    del parsed

    counts = count_keys(period_keys)
    n_period = len(period_windows)
    share_gate2 = counts["n_windows"] / n_period
    log_section(
        logger,
        "data",
        {
            "raw_dir": cfg["dataset"]["raw_dir"],
            "processed dir": main_dir,
            "period": period,
            "period dir": period_dir,
            "parsed dir": parsed_dir,
            **{f"windows {name}": len(frame) for name, frame in splits.items()},
            "windows period": n_period,
            "vocab size": vocab.size,
            "period unk rate": unk_rate_label(period_windows["event_ids"], vocab.unk_id),
            **counts,
            "share_gate2": f"{share_gate2:.4f}",
        },
    )
    expected = gb["expected"]
    if expected is not None and counts != dict(expected):
        raise ValueError(f"new-template window counts differ: got {counts}, expected {expected}")
    if gb["count_only"]:
        metrics = {
            "period": period,
            "count_only": True,
            "selection": counts,
            "n_period_windows": n_period,
            "share_gate2": share_gate2,
        }
        log_section(logger, "outputs", {"metrics": _write_metrics(metrics, run_dir)})
        return

    # Every prediction that needs no detector.
    train_digests = frozenset(window_digest(digests, p) for p in splits["train"]["line_pos"])
    in_train = filter_mask(
        train_digests, [window_digest(digests, p) for p in period_windows["line_pos"]]
    )
    keyword = keyword_flags(period_keys, period_windows["line_pos"], has_keyword)
    new = [{k for k in window if k is not None} for window in period_keys]
    n_new = np.asarray([len(keys) for keys in new], dtype=np.int64)
    has_new = n_new > 0
    widened_only = np.asarray(
        [bool(keys) and all(text is not None for _, text in keys) for keys in new], dtype=bool
    )
    val_has_new = np.asarray([any(k is not None for k in w) for w in val_keys], dtype=bool)
    del digests, has_keyword, train_digests, val_keys, period_keys, new, splits["train"]

    preds: dict[int, dict[str, np.ndarray]] = {}
    period_scores: dict[int, np.ndarray] = {}
    gate1: dict[str, dict] = {}
    gate1_log: dict[str, str] = {}
    for seed in seeds:
        scores, only, detector, source_run = seed_scores(
            cfg, seed, vocab.size, splits, main_dir / "vocab.json", run_dir, logger
        )
        if period == "validation":
            s = pilot_scores(detector, splits["val"], scores["val"], period_windows)
        else:
            s = scores["test"]
        routing = gate1_decision(scores["val"], val_has_new, cfg["threshold"])
        only_flags = apply_threshold(s, only.tau, inclusive=only.inclusive)
        gate1_flags = apply_threshold(s, routing.tau, inclusive=routing.inclusive)
        passed = (gate1_flags == 1) & ~has_new  # gate-1 flags on windows that go to gate 1
        preds[seed] = {
            "detector_only": only_flags,
            "detector_filter": detector_filter_flags(only_flags, in_train),
            "routing_only": routing_only_flags(has_new, gate1_flags, in_train),
        }
        period_scores[seed] = s
        gate1[f"seed{seed}"] = {
            "threshold": routing.tau,
            "inclusive": routing.inclusive,
            "val_flag_rate": routing.val_flag_rate,
            "n_flagged": int(passed.sum()),
            "n_filtered": int((passed & in_train).sum()),
        }
        gate1_log[f"seed{seed}"] = (
            f"score_from {source_run}; detector-only tau {only.tau:.6g} "
            f"(inclusive={only.inclusive}); gate 1 {gate1[f'seed{seed}']}"
        )
    log_section(logger, "gate1", gate1_log)

    columns = {
        "group_id": period_windows["group_id"].to_numpy(),
        "timestamp": period_windows["timestamp"].to_numpy(),
        "n_new": n_new,
        "widened_only": widened_only,
        "keyword": keyword,
    }
    for seed in seeds:
        columns.update({f"{name}_seed{seed}": flags for name, flags in preds[seed].items()})
        columns[f"score_seed{seed}"] = period_scores[seed]
    predictions_path = Path(run_dir) / PREDICTIONS_FILE
    pd.DataFrame(columns).to_parquet(predictions_path, index=False)

    # Labels: read once, after every prediction exists.
    y_true = read_labels(period_dir, period_split, period_windows["group_id"])
    rows = evaluate_rows(cfg, y_true, keyword, preds, period_scores, columns["timestamp"])
    mean = {
        method: {key: float(np.mean([r[key] for r in runs.values()])) for key in MEAN_KEYS}
        for method, runs in rows.items()
    }

    table_rows = {method: list(runs.values()) for method, runs in rows.items()}
    ev = cfg["evaluation"]
    common = {
        "dataset": dataset,
        "split": f"{cfg['split']['mode']} ({period})",
        "seeds": seeds,
        "decimals": ev["decimals"],
    }
    threshold_label = (
        f"{describe_policy(cfg['threshold'])} on D_val (routing_only: D_val with empty N(S)); "
        "keyword: rule"
    )
    log_section(logger, "eval", {"anomalous windows": f"{int(y_true.sum())} of {n_period}"})
    logger.info(
        "\n%s",
        format_table(table_rows, threshold=threshold_label, ddof=ev["std_ddof"], **common),
    )
    logger.info("\n%s", format_ci_table(table_rows, ci_level=ev["bootstrap"]["ci_level"], **common))
    logger.info("\n%s", format_flagged_table(rows, seeds, ev["decimals"]))

    metrics = {
        "period": period,
        "dataset": dataset,
        "seeds": seeds,
        "data": {"max_lines": cfg["dataset"].get("max_lines")},
        "selection": counts,
        "share_gate2": share_gate2,
        "gate1": gate1,
        "rows": rows,
        "mean": mean,
    }
    log_section(
        logger,
        "outputs",
        {
            "run_dir": run_dir,
            "metrics": _write_metrics(metrics, run_dir),
            "predictions": predictions_path,
        },
    )
