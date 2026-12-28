"""Table G (spec 4.5): v0.4 and v0.3 on the BGL test split, scored in one reading of the labels.

Every prediction was stored by an earlier run that saw no test label: gate 2 of v0.4 by
`template_gate_run` (answers_only), the v0.3 cascade by its replays, the trivial baselines and the
detector by their own runs. All files are read and checked against each other first; then the
label file is opened once (invariant 5(b), D-2dfb, D-ad4d). Metrics, intervals and paired
differences are those of every other table (invariant 7).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from cascadelad.data.grouping import WINDOW_ID_FORMAT
from cascadelad.data.prepare import processed_key
from cascadelad.evaluation.cascade_eval import (
    LLM_ONLY,
    MAIN_COST,
    TEST,
    _read_baselines,
    _read_labels,
)
from cascadelad.evaluation.metrics import calendar_days, paired_bootstrap_diff
from cascadelad.evaluation.report import format_ci_table, format_table
from cascadelad.methods.gate_baselines import score_row
from cascadelad.utils.run import log_section

CASCADE = "cascade_v03"
ROUTING_GATE1 = "routing_gate1"  # routing-only of v0.3: a new template, or flagged by gate 1
Predictions = dict[str, dict[int, np.ndarray]]  # system -> detector seed -> one label per window


def _read_gate(gate_dir: Path, seeds: Sequence[int]) -> tuple[list[str], Predictions, dict]:
    """Window ids, the rows of v0.4 (no detector, so equal for every seed) and its metrics file."""
    metrics = json.loads((gate_dir / "metrics.json").read_text(encoding="utf-8"))
    if "rows" in metrics:
        raise ValueError(f"{gate_dir} was scored with labels; expected an answers_only run")
    frame = pd.read_parquet(gate_dir / "predictions.parquet")
    ids = [WINDOW_ID_FORMAT.format(w) for w in frame.pop("window")]
    rows = {name: dict.fromkeys(seeds, frame[name].to_numpy()) for name in frame if name != "fold"}
    return ids, rows, metrics


def _read_replay(path: Path, seed: int, ids: list[str]) -> tuple[pd.DataFrame, dict, dict]:
    """windows.parquet, {system: predictions} and the metrics file of one replay."""
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    if metrics["period"] != TEST or list(metrics["seeds"]) != [seed]:
        raise ValueError(f"{path}: expected the test period and seed {seed}")
    if metrics.get("llm_run_index", 1) != 1:
        raise ValueError(f"{path}: the v0.3 row uses LLM run 1 only (D-2dfb)")
    windows = pd.read_parquet(path / "windows.parquet")
    if windows["group_id"].tolist() != ids:
        raise ValueError(f"{path}: window ids differ from the v0.4 run")
    decisions = pd.read_parquet(path / "decisions.parquet")
    preds = {}
    for system, policy in ((CASCADE, metrics["main"]), (LLM_ONLY, LLM_ONLY)):
        part = decisions[(decisions["policy"] == policy) & (decisions["seed"] == seed)]
        if sorted(part["group_id"]) != sorted(ids):
            raise ValueError(f"{path}: policy {policy} does not hold every window once")
        preds[system] = part.set_index("group_id")["pred"].loc[ids].to_numpy()
    preds[ROUTING_GATE1] = windows[f"routing_only_seed{seed}"].to_numpy()
    return windows, preds, metrics


def _check_shared(windows: pd.DataFrame, gate: Predictions, seed: int, path: Path) -> None:
    """Both pipelines know the windows with a new template and the keyword rule. Equal values show
    that the windows, the parse and the definition of a new template agree."""
    has_new = (windows["n_new"] > 0) | windows["widened_only"].astype(bool)
    for column, values in (("routing", has_new), ("keyword", windows["keyword"])):
        n = int((values.to_numpy().astype(int) != gate[column][seed]).sum())
        if n:
            raise ValueError(f"{path}: {column} differs from the v0.4 run in {n} windows")


def paired(cfg: Mapping, y, a: Mapping, b: Mapping, days: np.ndarray) -> dict:
    """F1(a) - F1(b) for each seed on the same resampled days, and whether every low is above 0."""
    boot = cfg["evaluation"]["bootstrap"]
    seeds = {}
    for seed in a:
        diff, low, high = paired_bootstrap_diff(
            y, a[seed], b[seed], "f1", boot["n_resamples"], boot["seed"], boot["ci_level"],
            None, days,
        )  # fmt: skip
        seeds[f"seed{seed}"] = {"diff": diff, "ci_low": low, "ci_high": high}
    mean = float(np.mean([v["diff"] for v in seeds.values()]))
    higher = mean > 0 and all(v["ci_low"] > 0 for v in seeds.values())
    return {"diff": mean, "higher": higher, **seeds}


def run(cfg: Mapping, run_dir: Path, logger: logging.Logger) -> dict:
    gc, seeds = cfg["gate_comparison"], list(cfg["gate_baselines"]["seeds"])
    if cfg["gate_baselines"]["period"] != TEST or cfg["gate_baselines"]["ci_unit"] != "day":
        raise ValueError("table G is the test period with intervals by day (D-76fa)")
    names = gc["replay_runs"]
    if not isinstance(names, list) or len(names) != len(seeds):
        raise ValueError(f"gate_comparison.replay_runs needs one run per seed of {seeds}")

    # Everything but the labels, checked first.
    ids, preds, gate_metrics = _read_gate(Path(gc["gate_dir"]), seeds)
    calls = {"v0.4": gate_metrics["templates"]}
    for seed, name in zip(seeds, names, strict=True):
        path = Path(cfg["paths"]["runs_dir"]) / name
        windows, own, metrics = _read_replay(path, seed, ids)
        _check_shared(windows, preds, seed, path)
        for system, pred in own.items():
            preds.setdefault(system, {})[seed] = pred
        calls[f"{CASCADE}_seed{seed}"] = metrics["cost"][MAIN_COST][f"seed{seed}"]["calls"]
    sources = {k: gc[k] for k in ("baseline_run", "source_run")}
    preds.update(_read_baselines({**cfg, "cascade_eval": sources}, ids, seeds))
    unknown = {gc["main"], *gc["paired_against"], *sum(gc["pairs"], [])} - preds.keys()
    if unknown:
        raise ValueError(f"no stored predictions for {sorted(unknown)}")
    timestamps = windows["timestamp"].to_numpy()
    days = calendar_days(timestamps)

    label_path = Path(cfg["paths"]["processed_dir"]) / processed_key(cfg) / "test.parquet"
    y = _read_labels(label_path, ids).window

    rows = {}
    for name, by_seed in preds.items():
        distinct = list({p.tobytes(): p for p in by_seed.values()}.values())
        rows[name] = [score_row(cfg, y, p, None, timestamps) for p in distinct]
    pairs = [[gc["main"], other] for other in gc["paired_against"]] + list(gc["pairs"])
    out = {
        "n_windows": len(ids),
        "n_anomalous": int(y.sum()),
        "n_days": int(np.unique(days).size),
        "rows": rows,
        "paired_f1": {f"{a} - {b}": paired(cfg, y, preds[a], preds[b], days) for a, b in pairs},
        "llm_calls": calls,
        "inputs": dict(gc),
    }
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    ev = cfg["evaluation"]
    common = {
        "dataset": cfg["dataset"]["name"], "split": TEST, "seeds": seeds,
        "decimals": ev["decimals"],
    }  # fmt: skip
    counts = {k: out[k] for k in ("n_windows", "n_anomalous", "n_days")}
    log_section(logger, "data", {"labels": label_path, **counts})
    table = format_table(rows, threshold="stored predictions", ddof=ev["std_ddof"], **common)
    logger.info("\n%s", table)
    logger.info("\n%s", format_ci_table(rows, ci_level=ev["bootstrap"]["ci_level"], **common))
    log_section(logger, "paired F1", out["paired_f1"])
    log_section(logger, "outputs", {"LLM calls": calls, "metrics": path})
    return out
