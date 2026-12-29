"""Figures of gate 2 (spec v0.4) from the metrics of stored runs; no label is opened."""

from __future__ import annotations

import json
from collections.abc import Mapping
from math import isclose
from pathlib import Path

from cascadelad.evaluation.figures import Mark, Panel, forest
from cascadelad.evaluation.gate_tables import GateRun, check_frozen, check_index, read_run

V03, V04 = "cascade_v03", "llm_severity"


def _f1(row: Mapping) -> Mark:
    return Mark(row["f1"], row["f1_ci_low"], row["f1_ci_high"])


def v03_mark(table_g: Mapping, run: GateRun, record: Mapping) -> Mark:
    """The v0.3 row: mean F1 of the seeds, lowest and highest bound of their intervals.

    Table G must have scored the same predictions as the run, and must equal its index entry.
    """
    rows = table_g["rows"]
    for name, row in run.metrics["rows"].items():
        if any(row[k] != rows[name][0][k] for k in ("tp", "fp", "fn")):
            raise ValueError(f"{name}: table G and {run.name} disagree")
    seeds = [_f1(s) for s in rows[V03]]
    for i, seed in enumerate(seeds):
        logged = record["metrics"][f"paired_f1.{V04} - {V03}.seed{i}.diff"]
        if not isclose(rows[V04][0]["f1"] - seed.point, logged, abs_tol=1e-9):
            raise ValueError(f"{V03}, seed {i}: table G and {record['id']} disagree")
    mean = sum(s.point for s in seeds) / len(seeds)
    return Mark(mean, min(s.low for s in seeds), max(s.high for s in seeds))


def _panel(period: Mapping, run: GateRun, fig: Mapping, extra: Mapping[str, Mark]) -> Panel:
    versus = fig.get("minus_row")  # set: the difference between this rule and each row
    if versus:
        pairs = run.metrics["paired_f1"]
        found = {
            k: Mark(d["diff"], d["low"], d["high"])
            for k in fig["rows"]
            if (d := pairs.get(f"{versus} - {k}"))
        }
    else:
        found = {k: _f1(r) for k, r in run.metrics["rows"].items() if k in fig["rows"]} | extra
    absent = {k: period["absent"][k] for k in fig["rows"] if k not in found}  # else KeyError
    return Panel(period["title"], {**found, **absent}, None if versus else period["main"])


def build(cfg: Mapping) -> list[Path]:
    """Check the runs, then write the figures; every number is copied from a stored run."""
    lines = Path(cfg["index_file"]).read_text(encoding="utf-8").splitlines()
    index = {r["id"]: r for r in map(json.loads, filter(None, lines))}
    periods, table = cfg["periods"], cfg["table_g"]
    runs = {k: read_run(Path(cfg["runs_dir"]) / p["run"]) for k, p in periods.items()}
    for k, p in periods.items():
        check_index(runs[k], index[p["id"]])
    check_frozen(list(runs.values()))
    table_g = json.loads(Path(table["file"]).read_text(encoding="utf-8"))
    v03 = {table["period"]: {V03: v03_mark(table_g, runs[table["period"]], index[table["id"]])}}
    texts = {
        name: forest(
            [_panel(periods[k], runs[k], fig, v03.get(k, {})) for k in fig["periods"]],
            {k: cfg["labels"][k] for k in fig["rows"]},
            xlabel=fig["xlabel"],
            ticks=fig["ticks"],
            zero="minus_row" in fig,
        )
        for name, fig in cfg["figures"].items()
    }
    folder = Path(cfg["figures_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (folder / f"{name}.svg").write_text(text, encoding="utf-8", newline="\n")
    return [folder / f"{name}.svg" for name in texts]
