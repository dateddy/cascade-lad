"""Val flag-rate sweep of a detector's saved scores (D7-2). DIAGNOSTIC only, never a main row.

For each val flag-rate target, tau comes from the normal-only val scores alone (no labels), once
per tie rule (`>` and `>=`); labels are read only afterwards, on test rows, to score each decision.
Thresholds, the tie rule and the metrics are the ones in `cascadelad.evaluation`.

With `known_only: true` the sweep keeps only windows without `<UNK>` in val and test (D-700e): the
windows gate 1 scores while the template registry is empty.
"""

import glob
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from cascadelad.evaluation.metrics import average_precision, classification_metrics
from cascadelad.evaluation.report import STD_SIGN, _cell
from cascadelad.evaluation.thresholds import apply_threshold, choose_inclusive, flag_rate

RULES = ((">", False), (">=", True))
BANNER = "**DIAGNOSTIC (D7-2): not a main result; never copy into results/tables/.**"
SCORES_FILE = "scores.parquet"
CONFIG_FILE = "config.yaml"
COLUMNS = ["val target", "rule", "tie rule picks", "tau", "1 - tau", "val flag"]
COLUMNS += ["test flag", "P", "R", "F1", "TP", "FP", "FN"]
KNOWN_BANNER = (
    "**DIAGNOSTIC (gate 1, windows without `<UNK>`): not a main result; "
    "never copy into results/tables/.**"
)
UNK_COLUMN = "n_unk"
KNOWN_COLUMNS = [
    "val flag",
    "test flag",
    "TP",
    "FP",
    "FN",
    "P (group)",
    "R (group)",
    "R (all test)",
]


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


def known_windows(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of windows without `<UNK>`, in every split."""
    if UNK_COLUMN not in frame.columns:
        raise ValueError(f"scores have no {UNK_COLUMN} column, cannot select known windows")
    return frame.loc[frame[UNK_COLUMN] == 0]


def group_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Size of the known-window group, and the anomalies of the whole test split."""
    known = known_windows(frame)
    test = known.loc[known["split"] == "test"]
    return {
        "val_windows": int((known["split"] == "val").sum()),
        "test_windows": len(test),
        "test_anomalies": int(test["label"].sum()),
        "test_anomalies_all": int(frame.loc[frame["split"] == "test", "label"].sum()),
    }


def known_sweep_run(frame: pd.DataFrame, score_column: str, targets: Sequence[float]) -> dict:
    """Sweep on known windows: AU-PR and, per target, the decision the tie rule picks (D-f7a6).

    The filter runs before the threshold step, so `<UNK>` windows cannot move tau. Precision,
    recall and FN are within the group; `recall_all` divides TP by every test anomaly.
    """
    known = known_windows(frame)
    counts = group_counts(frame)
    test = known.loc[known["split"] == "test"]
    rows = [r for r in sweep_run(known, score_column, targets) if r["picked"]]
    n_all = counts["test_anomalies_all"]
    return {
        "counts": counts,
        "au_pr": average_precision(test["label"].to_numpy(), test[score_column].to_numpy()),
        "rows": [{**r, "recall_all": r["tp"] / n_all if n_all else 0.0} for r in rows],
    }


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


def _known_cells(rows: list[dict], decimals: int, ddof: int) -> list[str]:
    keys = ("val_flag_rate", "test_flag_rate", "tp", "fp", "fn", "precision", "recall")
    return [
        _cell([float(r[key]) for r in rows], decimals, ddof, integer=key in ("tp", "fp", "fn"))
        for key in (*keys, "recall_all")
    ]


def _rules_cell(rows: list[dict]) -> str:
    """The picked rule, with a run count when the runs differ."""
    used = [r["rule"] for r in rows]
    if len(set(used)) == 1:
        return used[0]
    return ", ".join(f"{rule} ({used.count(rule)}/{len(used)})" for rule, _ in RULES)


def format_known(
    groups: Mapping[str, Mapping[str, dict]],
    *,
    dataset: str,
    counts: Mapping[str, int],
    decimals: int,
    ddof: int,
) -> str:
    """Markdown: banner, group size, AU-PR per score, one summary per score, then every run."""
    n_test, n_pos = counts["test_windows"], counts["test_anomalies"]
    lines = [KNOWN_BANNER, ""]
    lines += [
        f"dataset: {dataset} | windows: n_unk == 0 in val and test | threshold: flag_rate on "
        "normal-only val, no labels; comparison picked by the tie rule",
        "",
        f"group: val {counts['val_windows']} windows; test {n_test} windows with {n_pos} "
        f"anomalies (whole test split: {counts['test_anomalies_all']} anomalies)",
        "",
        "P, R (group) and FN count only the group; R (all test) = TP / "
        f"{counts['test_anomalies_all']}.",
        "",
        "## AU-PR within the group",
        "",
        f"Chance level (anomaly share of the group): {n_pos / n_test:.{decimals}f}",
        "",
    ]
    au_rows, run_rows = [], []
    for score, per_run in groups.items():
        values = [r["au_pr"] for r in per_run.values()]
        for name, run in per_run.items():
            au_rows.append([score, name, _cell([run["au_pr"]], decimals, ddof, integer=False)])
            for d in run["rows"]:
                cells = _known_cells([d], decimals, ddof)
                run_rows.append([score, name, f"{d['target']:g}", d["rule"], *cells])
        summary = _cell(values, decimals, ddof, integer=False)
        au_rows.append([score, f"all {len(values)} runs", summary])
    lines += _md(["score", "run", "AU-PR"], au_rows)
    for score, per_run in groups.items():
        by_target = zip(*(run["rows"] for run in per_run.values()), strict=True)
        table = [
            [f"{rows[0]['target']:g}", _rules_cell(rows), *_known_cells(rows, decimals, ddof)]
            for rows in map(list, by_target)
        ]
        lines += ["", f"## Summary over runs: {score}", ""]
        lines += _md(["val target", "rule", *KNOWN_COLUMNS], table)
    lines += ["", "## Per run", ""]
    lines += _md(["score", "run", "val target", "rule", *KNOWN_COLUMNS], run_rows)
    return "\n".join(lines) + "\n"


def _expand(runs_dir: Path, patterns: Sequence[str]) -> list[Path]:
    found: set[Path] = set()
    for pattern in patterns:
        found.update(Path(p) for p in glob.glob(str(runs_dir / pattern)) if Path(p).is_dir())
    return sorted(found)


def _load_runs(runs_dir: Path, patterns: Sequence[str]) -> dict[str, tuple[dict, pd.DataFrame]]:
    """Run name -> (config, scores) for every run that matches."""
    runs = _expand(runs_dir, patterns)
    if not runs:
        raise ValueError(f"no run under {runs_dir} matches {list(patterns)}")
    out: dict[str, tuple[dict, pd.DataFrame]] = {}
    for run in runs:
        scores_path = run / SCORES_FILE
        if not scores_path.is_file():
            raise ValueError(f"{run} has no {SCORES_FILE}")
        config = OmegaConf.to_container(OmegaConf.load(run / CONFIG_FILE))
        out[run.name] = (config, pd.read_parquet(scores_path))
    return out


def _one_dataset(configs: Iterable[Mapping]) -> str:
    datasets = {str(c["dataset"]["name"]) for c in configs}
    if len(datasets) != 1:
        raise ValueError(f"runs span several datasets: {sorted(datasets)}")
    return datasets.pop()


def _known_text(cfg: Mapping) -> str:
    """Known-window table; raises before any output when a run is not the expected group."""
    expected = {k: int(v) for k, v in cfg["expected"].items()}
    groups: dict[str, dict[str, dict]] = {}
    configs: list[dict] = []
    for score, patterns in cfg["score_groups"].items():
        groups[score] = {}
        for name, (config, frame) in _load_runs(Path(cfg["runs_dir"]), patterns).items():
            window_score = config["model"]["window_score"]
            if window_score != score:
                raise ValueError(f"{name} has window_score={window_score}, expected {score}")
            result = known_sweep_run(frame, cfg["score_column"], cfg["targets"])
            if result["counts"] != expected:
                raise ValueError(f"{name}: group is {result['counts']}, expected {expected}")
            groups[score][name] = result
            configs.append(config)
    return format_known(
        groups,
        dataset=_one_dataset(configs),
        counts=expected,
        decimals=int(cfg["decimals"]),
        ddof=int(cfg["std_ddof"]),
    )


def _all_windows_text(cfg: Mapping) -> str:
    """D7-2 table over every window."""
    runs = _load_runs(Path(cfg["runs_dir"]), cfg["runs"])
    return format_sweep(
        {n: sweep_run(f, cfg["score_column"], cfg["targets"]) for n, (_, f) in runs.items()},
        dataset=_one_dataset(config for config, _ in runs.values()),
        score_column=cfg["score_column"],
        decimals=int(cfg["decimals"]),
        ddof=int(cfg["std_ddof"]),
        tau_gap_decimals=int(cfg["tau_gap_decimals"]),
    )


def run_sweep(cfg: Mapping) -> Path:
    """Sweep every selected run and write the diagnostic table to cfg["output"]."""
    text = _known_text(cfg) if cfg.get("known_only", False) else _all_windows_text(cfg)
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
