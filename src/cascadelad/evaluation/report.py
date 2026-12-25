"""One metric dict per run and the shared Markdown metric table (D-c59c).

Every method goes through `evaluate` and `format_table`, so tables in run.log and results/
have the same columns and number format.
"""

from collections.abc import Sequence

import numpy as np

from cascadelad.evaluation.metrics import (
    average_precision,
    bootstrap_ci,
    classification_metrics,
    recall_at_flag_rate,
    resolve_block_length,
    youden_j,
)

NA = "n/a"
STD_SIGN = "±"
_COUNT_KEYS = ("tp", "fp", "fn", "tn")
_FIXED_COLUMNS = (
    ("P", "precision"),
    ("R", "recall"),
    ("F1", "f1"),
    ("Spec", "specificity"),
    ("MCC", "mcc"),
    ("AU-PR", "au_pr"),
    ("flag", "flag_rate"),
)
_SHORT = {**{key: name for name, key in _FIXED_COLUMNS}, "j": "J"}  # J: CI table only
NO_SEED = "-"
REPORTED_MISSING = "-"  # metric a paper does not report
COUNT_MEAN_DECIMALS = 1  # TP/FP/FN/TN over several seeds print as a mean, without std


def _rate_key(rate: float) -> str:
    return f"recall_at_{round(rate * 100)}"


def evaluate(
    y_true,
    y_pred,
    scores,
    flag_rates: Sequence[float],
    *,
    ci_metrics: Sequence[str],
    n_resamples: int,
    seed: int,
    ci_level: float,
    block_length: int | None,
    clusters=None,
) -> dict[str, float | int | str]:
    """Classification metrics, bootstrap CIs, AU-PR and recall at each flag rate.

    Each metric in `ci_metrics` gets `<m>_ci_low` / `<m>_ci_high` from the circular block
    bootstrap, and `ci_block_length` records the block length used (D-5a19). With `clusters`
    (calendar day per window, D-76fa) whole clusters are resampled and `ci_unit` = "day" and
    `ci_n_clusters` are written instead. With "j" in `ci_metrics`, `j` is added. `scores` may be
    None for methods without a continuous score; the score-based entries are then nan.
    This is the only function that turns labels into metrics for a run.
    """
    out: dict[str, float | int | str] = dict(classification_metrics(y_true, y_pred))
    ci = bootstrap_ci(
        y_true, y_pred, tuple(ci_metrics), n_resamples, seed, ci_level, block_length, clusters
    )
    for name, (_, lower, upper) in ci.items():
        out[f"{name}_ci_low"] = lower
        out[f"{name}_ci_high"] = upper
    if "j" in ci:
        out["j"] = youden_j(y_true, y_pred)
    if clusters is None:
        out["ci_block_length"] = resolve_block_length(int(out["n"]), block_length)
    else:
        out["ci_unit"] = "day"
        out["ci_n_clusters"] = int(np.unique(np.asarray(clusters)).size)
    if scores is None:
        out["au_pr"] = float("nan")
        out.update({_rate_key(r): float("nan") for r in flag_rates})
        return out
    out["au_pr"] = average_precision(y_true, scores)
    out.update({_rate_key(r): recall_at_flag_rate(y_true, scores, r) for r in flag_rates})
    return out


def _cell(values: list[float], decimals: int, ddof: int, integer: bool) -> str:
    arr = np.asarray(values, dtype=float)
    if np.isnan(arr).any():
        return NA
    if arr.size == 1:
        return str(int(arr[0])) if integer else f"{arr[0]:.{decimals}f}"
    if integer:  # counts over seeds: mean only, the std of a count adds noise, not information
        return f"{arr.mean():.{COUNT_MEAN_DECIMALS}f}"
    if arr.size <= ddof:
        raise ValueError(f"need more than ddof={ddof} seeds to compute a std, got {arr.size}")
    return f"{arr.mean():.{decimals}f} {STD_SIGN} {arr.std(ddof=ddof):.{decimals}f}"


def _recall_columns(rows: dict[str, list[dict]]) -> list[tuple[str, str]]:
    keys = {k for runs in rows.values() for run in runs for k in run if k.startswith("recall_at_")}
    ordered = sorted(keys, key=lambda k: int(k.removeprefix("recall_at_")))
    return [(f"R@{k.removeprefix('recall_at_')}%", k) for k in ordered]


def format_table(
    rows: dict[str, list[dict]],
    *,
    dataset: str,
    split: str,
    seeds: Sequence[int],
    threshold: str,
    decimals: int,
    ddof: int,
) -> str:
    """Markdown table, one row per method. A method maps to one metric dict per seed.

    One seed prints plain values; several seeds print mean ± std (std uses `ddof`), except
    the counts TP/FP/FN/TN, which print the mean only.
    """
    columns = [
        *_FIXED_COLUMNS,
        *_recall_columns(rows),
        *((k.upper(), k) for k in _COUNT_KEYS),
    ]
    header = [name for name, _ in columns]
    lines = [
        f"dataset: {dataset} | split: {split} | seeds: {','.join(map(str, seeds))}"
        f" | threshold: {threshold}",
        "",
        "| " + " | ".join(["method", *header]) + " |",
        "|" + "|".join(["---", *["---:"] * len(header)]) + "|",
    ]
    for method, runs in rows.items():
        cells = [
            _cell([run[key] for run in runs], decimals, ddof, integer=key in _COUNT_KEYS)
            for _, key in columns
        ]
        lines.append("| " + " | ".join([method, *cells]) + " |")
    return "\n".join(lines) + "\n"


def format_reported_table(entries: list[dict], *, dataset: str, decimals: int) -> str:
    """Markdown table of numbers reported in papers (S7-4), one row per entry.

    Each entry is {method, source, split, metrics}. These rows are printed as given, with their
    source, and are never mixed into `format_table` rows. Only metric columns that at least one
    entry reports are shown; a metric an entry does not report prints REPORTED_MISSING.
    """
    if not entries:
        return ""
    columns = [(name, key) for name, key in _FIXED_COLUMNS
               if any(key in entry["metrics"] for entry in entries)]  # fmt: skip
    header = ["method", "source", "split", *(name for name, _ in columns)]
    lines = [
        f"dataset: {dataset} | reported in papers, not reproduced, never averaged",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * 3 + ["---:"] * len(columns)) + "|",
    ]
    for entry in entries:
        metrics = entry["metrics"]
        cells = [entry["method"], entry["source"], entry["split"]]
        cells += [f"{metrics[key]:.{decimals}f}" if key in metrics else REPORTED_MISSING
                  for _, key in columns]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _ci_metric_keys(rows: dict[str, list[dict]]) -> list[str]:
    """Metrics with a CI, in the order evaluate() wrote them (= evaluation.bootstrap.metrics)."""
    keys = [k.removesuffix("_ci_low") for runs in rows.values() for run in runs for k in run
            if k.endswith("_ci_low")]  # fmt: skip
    return list(dict.fromkeys(keys))


def format_ci_table(
    rows: dict[str, list[dict]],
    *,
    dataset: str,
    split: str,
    seeds: Sequence[int],
    ci_level: float,
    decimals: int,
) -> str:
    """Markdown CI table (D-5a19): one row per method and seed, never aggregated over seeds.

    A method maps to one metric dict per seed (aligned with `seeds`), or to a single dict
    for a deterministic method, printed with seed "-". All rows must use the same resampling
    unit: blocks of rows (column L) or calendar days (column days).
    """
    names = _ci_metric_keys(rows)
    header = ["method", "seed"]
    for key in names:
        header += [_SHORT[key], f"{_SHORT[key]} CI"]
    units = {run.get("ci_unit") == "day" for runs in rows.values() for run in runs}
    if len(units) > 1:
        raise ValueError("CI table mixes day-cluster and block intervals")
    by_day = True in units
    header.append("days" if by_day else "L")
    method_name = "cluster bootstrap by calendar day" if by_day else "circular block bootstrap"
    lines = [
        f"dataset: {dataset} | split: {split} | seeds: {','.join(map(str, seeds))}"
        f" | ci: {ci_level:.0%} {method_name}",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---", "---:", *["---:"] * (len(header) - 2)]) + "|",
    ]
    for method, runs in rows.items():
        if len(runs) == 1:
            labels = [NO_SEED]
        elif len(runs) == len(seeds):
            labels = [str(seed) for seed in seeds]
        else:
            raise ValueError(f"{method}: {len(runs)} runs for {len(seeds)} seeds")
        for label, run in zip(labels, runs, strict=True):
            cells = [method, label]
            for key in names:
                lo, hi = run[f"{key}_ci_low"], run[f"{key}_ci_high"]
                point, low, high = (
                    NA if np.isnan(v) else f"{v:.{decimals}f}" for v in (run[key], lo, hi)
                )
                cells += [point, f"[{low}, {high}]"]
            cells.append(str(int(run["ci_n_clusters" if by_day else "ci_block_length"])))
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
