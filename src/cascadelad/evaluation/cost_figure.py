"""Figure A-fig of the v0.3 cascade (spec 4.7): F1 and J against LLM calls and input tokens.

Every number is copied from one stored evaluation. No label or prediction is opened.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

from cascadelad.evaluation.figures import CostPoint, Mark, cost_grid
from cascadelad.evaluation.registry_table import Evaluation, read_evaluation

VIEWS = {"f1": "detection", "j": "new_template"}  # value -> the block that stores it


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _mark(ev: Evaluation, name: str, value: str) -> Mark:
    """Mean of the detector seeds with the lowest and the highest bound of their intervals."""
    view = VIEWS[value]
    seeds = [s[view] for s in ev.details["systems"][name].values()]
    mean, kept = _mean([s[value] for s in seeds]), ev.block["systems"][name][view][value]
    if not math.isclose(mean, kept, abs_tol=1e-12):
        raise ValueError(f"{name}: {value} is {mean} in details.json, {kept} in metrics.json")
    bounds = [s[f"{value}_ci_{end}"] for s in seeds for end in ("low", "high")]
    return Mark(mean, min(bounds), max(bounds))


def _costs(ev: Evaluation, name: str, keys: list[str]) -> dict[str, float]:
    """Mean cost of the seeds; 0 for a system that stored no call because it asks no LLM."""
    seeds = ev.details["systems"][name]
    stored = ev.metrics["cost"]["policies"].get(name, {})
    for k, seed in seeds.items():
        calls = seed.get("n_calls_answered", 0) + seed.get("n_calls_unanswered", 0)
        if (kept := stored.get(k, {"calls": 0})["calls"]) != calls:
            raise ValueError(f"{name}, {k}: {calls} calls in details.json, {kept} in metrics.json")
    return {key: _mean([stored[k][key] for k in seeds]) if stored else 0 for key in keys}


def build(cfg: Mapping) -> Path:
    """Check the evaluation, then write the figure."""
    lines = Path(cfg["index_file"]).read_text(encoding="utf-8").splitlines()
    index = {r["id"]: r for r in map(json.loads, filter(None, lines))}
    ev = read_evaluation(Path(cfg["runs_dir"]) / cfg["run"], index[cfg["id"]])
    points = [
        CostPoint(
            group["label"],
            group["shape"],
            _costs(ev, name, list(cfg["costs"])),
            {value: _mark(ev, name, value) for value in cfg["values"]},
        )
        for group in cfg["points"]
        for name in group["systems"]
    ]
    text = cost_grid(points, cfg["values"], cfg["costs"], ticks=cfg["ticks"])
    path = Path(cfg["figure_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
