"""Val flag-rate sweep of a detector's saved scores (D7-2). DIAGNOSTIC only, never a main row.

For each val flag-rate target, tau comes from the normal-only val scores alone (no labels), once
per tie rule (`>` and `>=`); labels are read only afterwards, on test rows, to score each decision.
Thresholds, the tie rule and the metrics are the ones in `cascadelad.evaluation`.
"""

import glob
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from cascadelad.evaluation.metrics import classification_metrics
from cascadelad.evaluation.report import STD_SIGN, _cell
from cascadelad.evaluation.thresholds import apply_threshold, choose_inclusive, flag_rate

RULES = ((">", False), (">=", True))
BANNER = "**DIAGNOSTIC (D7-2): not a main result; never copy into results/tables/.**"
SCORES_FILE = "scores.parquet"
CONFIG_FILE = "config.yaml"
COLUMNS = ["val target", "rule", "tie rule picks", "tau", "1 - tau", "val flag"]
COLUMNS += ["test flag", "P", "R", "F1", "TP", "FP", "FN"]


def val_decisions(val_scores: np.ndarray, targets: Sequence[float]) -> list[dict]:
    """Threshold step: val scores and targets only. One dict per (target, rule)."""
    out: list[dict] = []
    for target in targets:
        tau = flag_rate(val_scores, rate=target)
        picked_inclusive = choose_inclusive(val_scores, tau, target)
        for rule, inclusive in RULES:
            out.append(
                {
                    "target": float(target),
                    "rule": rule,
                    "inclusive": inclusive,
                    "picked": inclusive == picked_inclusive,
                    "tau": tau,
                    "val_flag_rate": float(apply_threshold(val_scores, tau, inclusive).mean()),
                }
            )
    return out


def evaluate_decision(
    y_true: np.ndarray, test_scores: np.ndarray, tau: float, inclusive: bool
) -> dict:
    """Evaluation step: the only place labels are used."""
    pred = apply_threshold(test_scores, tau, inclusive)
    m = classification_metrics(y_true, pred)
    return {
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
        "test_flag_rate": float(pred.mean()),
    }


def sweep_run(frame: pd.DataFrame, score_column: str, targets: Sequence[float]) -> list[dict]:
    """Decisions from val scores only, then each one evaluated on the test rows."""
    val_scores = frame.loc[frame["split"] == "val", score_column].to_numpy()
    decisions = val_decisions(val_scores, targets)
    test = frame.loc[frame["split"] == "test"]
    y_true = test["label"].to_numpy()
    test_scores = test[score_column].to_numpy()
    return [
        {**d, **evaluate_decision(y_true, test_scores, d["tau"], d["inclusive"])} for d in decisions
    ]


def _gap_cell(taus: Sequence[float], decimals: int, ddof: int) -> str:
    """1 - tau in scientific notation; mean ± std over runs, plain value for one run."""
    gaps = 1.0 - np.asarray(taus, dtype=float)
    if gaps.size == 1:
        return f"{gaps[0]:.{decimals}e}"
    return f"{gaps.mean():.{decimals}e} {STD_SIGN} {gaps.std(ddof=ddof):.{decimals}e}"


def _row_cells(rows: list[dict], decimals: int, ddof: int, tau_gap_decimals: int) -> list[str]:
    def col(key: str) -> list[float]:
        return [float(r[key]) for r in rows]

    picks = sum(bool(r["picked"]) for r in rows)
    cells = [f"{picks}/{len(rows)} runs"]
    cells.append(_cell(col("tau"), decimals, ddof, integer=False))
    cells.append(_gap_cell(col("tau"), tau_gap_decimals, ddof))
    for key in ("val_flag_rate", "test_flag_rate", "precision", "recall", "f1"):
        cells.append(_cell(col(key), decimals, ddof, integer=False))
    for key in ("tp", "fp", "fn"):
        cells.append(_cell(col(key), decimals, ddof, integer=True))
    return cells


def _md(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def format_sweep(
    per_run: Mapping[str, list[dict]],
    *,
    dataset: str,
    score_column: str,
    decimals: int,
    ddof: int,
    tau_gap_decimals: int,
) -> str:
    """Markdown: banner, header line, summary over runs, then one table per run."""
    names = list(per_run)
    first = per_run[names[0]]
    summary = []
    for i, d in enumerate(first):
        rows = [per_run[n][i] for n in names]
        summary.append(
            [f"{d['target']:g}", d["rule"], *_row_cells(rows, decimals, ddof, tau_gap_decimals)]
        )
    per_run_rows = []
    for n in names:
        for d in per_run[n]:
            cells = _row_cells([d], decimals, ddof, tau_gap_decimals)
            cells[0] = "yes" if d["picked"] else "no"
            per_run_rows.append([n, f"{d['target']:g}", d["rule"], *cells])
    header = (
        f"dataset: {dataset} | runs: {', '.join(names)} | score: {score_column} | "
        "threshold: flag_rate on normal-only val, no labels; both tie rules"
    )
    lines = [BANNER, "", header, "", "## Summary over runs", ""]
    lines += _md(COLUMNS, summary)
    lines += ["", "## Per run", ""]
    lines += _md(["run", *COLUMNS[:2], "picked by tie rule", *COLUMNS[3:]], per_run_rows)
    return "\n".join(lines) + "\n"


def _expand(runs_dir: Path, patterns: Sequence[str]) -> list[Path]:
    found: set[Path] = set()
    for pattern in patterns:
        found.update(Path(p) for p in glob.glob(str(runs_dir / pattern)) if Path(p).is_dir())
    return sorted(found)


def run_sweep(cfg: Mapping) -> Path:
    """Sweep every selected run and write the diagnostic table to cfg["output"]."""
    runs = _expand(Path(cfg["runs_dir"]), cfg["runs"])
    if not runs:
        raise ValueError(f"no run under {cfg['runs_dir']} matches {list(cfg['runs'])}")
    per_run: dict[str, list[dict]] = {}
    datasets: set[str] = set()
    for run in runs:
        scores_path = run / SCORES_FILE
        if not scores_path.is_file():
            raise ValueError(f"{run} has no {SCORES_FILE}")
        config = OmegaConf.to_container(OmegaConf.load(run / CONFIG_FILE))
        datasets.add(str(config["dataset"]["name"]))
        frame = pd.read_parquet(scores_path)
        per_run[run.name] = sweep_run(frame, cfg["score_column"], cfg["targets"])
    if len(datasets) != 1:
        raise ValueError(f"runs span several datasets: {sorted(datasets)}")
    text = format_sweep(
        per_run,
        dataset=datasets.pop(),
        score_column=cfg["score_column"],
        decimals=int(cfg["decimals"]),
        ddof=int(cfg["std_ddof"]),
        tau_gap_decimals=int(cfg["tau_gap_decimals"]),
    )
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
