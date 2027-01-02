"""Appendix table of RQ4 for the v0.3 cascade (spec 4.7, item F), from stored evaluations.

Reads what `cascade_eval` wrote and the run index. No label or prediction is opened.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cascadelad.evaluation.gate_tables import NA, _interval, _table, _write

FILES = ("metrics.json", "details.json", "git_commit.txt")
OPEN_STATES = ("NEW", "PENDING")


@dataclass(frozen=True)
class Evaluation:
    record: dict  # its line of the run index
    metrics: dict
    details: dict

    @property
    def block(self) -> dict:
        return self.metrics[self.metrics["period"]]


def _numbers(value, path: str = "") -> dict[str, float]:
    """Every number of a nested mapping by its dotted path, as the run index stores it."""
    if isinstance(value, Mapping):
        items = [_numbers(v, f"{path}.{k}" if path else str(k)) for k, v in value.items()]
        return {k: v for found in items for k, v in found.items()}
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return {path: value} if number else {}


def read_evaluation(run_dir: Path, record: Mapping) -> Evaluation:
    """One stored evaluation; anything that differs from the index raises.

    The index decides whether the tree was clean: `git_commit.txt` also says dirty for a new line
    in the index itself and for untracked files.
    """
    metrics, details = (json.loads((run_dir / f).read_text(encoding="utf-8")) for f in FILES[:2])
    sha = (run_dir / FILES[2]).read_text(encoding="utf-8").split()[0]
    problems = []
    if record["status"] != "ok" or record["dirty"]:
        problems.append("not a clean, finished run in the index")
    if Path(record["params"]["run_dir"]).name != run_dir.name or not sha.startswith(record["sha"]):
        problems.append(f"the index names {record['params']['run_dir']} at {record['sha']}")
    stored, logged = _numbers(metrics), _numbers(record["metrics"])
    different = [k for k in {**stored, **logged} if stored.get(k) != logged.get(k)]
    problems += [f"{k} is {stored.get(k)}, index {logged.get(k)}" for k in different]
    # details.json is not in the index: its J per seed must give the means that are
    for name, seeds in details["systems"].items():
        mean = float(np.mean([s["new_template"]["j"] for s in seeds.values()]))
        kept = metrics[metrics["period"]]["systems"][name]["new_template"]["j"]
        if not math.isclose(mean, kept, abs_tol=1e-12):
            problems.append(f"details.json: J of {name} is {mean}, metrics.json {kept}")
    if problems:
        raise ValueError(f"{run_dir.name}, {record['id']}: {'; '.join(problems[:3])}")
    return Evaluation(dict(record), metrics, details)


def _span(values: Sequence[int]) -> str:
    """One count per seed: the count, or its range when the seeds differ."""
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low} to {high}"


def _stage2_row(seeds: Sequence[Mapping]) -> list[str]:
    views = [s["new_template"] for s in seeds]
    j = _interval(
        float(np.mean([v["j"] for v in views])),
        min(v["j_ci_low"] for v in views),
        max(v["j_ci_high"] for v in views),
        "+",
    )
    return [_span([v["fp_cleared"] for v in views]), _span([v["tp_lost"] for v in views]), j]


def _registry_row(ev: Evaluation, name: str) -> list[str]:
    seeds = list(ev.details["systems"][name].values())
    calls = _span([s["n_calls_answered"] + s["n_calls_unanswered"] for s in seeds])
    damage = [_span([s["damage"][k] for s in seeds]) for k in ("false_alarms", "missed")]
    found = ev.details["registry"][name]
    found = [found] if "states" in found else list(found.values())  # validation: one registry
    if not sum(found[0]["states"].values()):
        return [*[NA] * 4, *damage, calls]
    states = [r["states"] for r in found]
    wrong = [
        f"{_span([r[key]['count'] for r in found])} of {_span([r[key][total] for r in found])}"
        for key, total in (("wrong_allowed", "n_allowed"), ("wrong_flagged", "n_flagged"))
    ]
    undecided = _span([sum(s[k] for k in OPEN_STATES) for s in states])
    return [undecided, _span([s["ESCALATED"] for s in states]), *wrong, *damage, calls]


def _h4_row(title: str, ev: Evaluation) -> list[str]:
    """The stored judgement; a period without one served to choose the threshold."""
    ((pair, gain),) = ev.block["paired_j"].items()
    lows = [d["ci_low"] for k, d in gain.items() if k != "diff"]
    row = [title, pair.replace("_vs_", " − "), f"{gain['diff']:+.4f}"]
    row.append(", ".join(f"{low:+.4f}" for low in lows))
    judged = ev.block.get("hypotheses", {}).get("H4")
    if judged is None:
        return [*row, NA, "Not judged: the threshold was fixed on this period"]
    part = judged["parts"]["j_gain"]
    return [*row, f"{part['threshold']:.2f}", "Holds" if judged["passed"] else "Fails"]


def build(cfg: Mapping) -> Path:
    """Check the evaluations, then write the table; every number is copied from a stored run."""
    lines = Path(cfg["index_file"]).read_text(encoding="utf-8").splitlines()
    index = {r["id"]: r for r in map(json.loads, filter(None, lines))}
    labels, controls = cfg["policies"], cfg["controls"]
    sources, h4, parts = [], [], []
    for p in cfg["periods"]:
        ev = read_evaluation(Path(cfg["runs_dir"]) / p["run"], index[p["id"]])
        systems, block = ev.details["systems"], ev.block
        unknown = {*labels, *controls} - set(systems)
        if unknown:
            raise ValueError(f"{p['run']} did not store {sorted(unknown)}")
        view = next(iter(systems[ev.metrics["main"]].values()))["new_template"]
        size = f"{view['n_anomalous']} of {block['n_new_template']}"
        sources.append([p["title"], p["evidence"], p["id"], p["run"], ev.record["sha"], size,
                        str(block["n_days"])])  # fmt: skip
        h4.append(_h4_row(p["title"], ev))
        stage2 = [[t, *_stage2_row(list(systems[n].values()))]
                  for n, t in {**controls, **labels}.items()]  # fmt: skip
        header = ["Policy", f"False alarms cleared (of {view['n_normal']})",
                  f"Anomalies lost (of {view['n_anomalous']})",
                  "J [95% interval by day]"]  # fmt: skip
        parts += [f"## {p['title']}: windows with a new template", _table(header, stage2)]
        header = ["Policy", "Open", "Escalated", "Wrongly allowed", "Wrongly flagged",
                  "False alarms by a stored state", "Misses by a stored state",
                  "LLM calls"]  # fmt: skip
        registry = [[t, *_registry_row(ev, n)] for n, t in labels.items()]
        parts += [f"## {p['title']}: templates and stored states", _table(header, registry)]
    return _write(Path(cfg["table_file"]), [
        f"# {cfg['title']}",
        "Generated by scripts/registry_table.py from stored runs; do not edit by hand.",
        *cfg["notes"],
        _table(["Period", "Evidence", "Index", "Run", "Commit", "Anomalous windows", "Days"],
               sources, 5),
        "## H4: three anomalous verdicts against one",
        _table(["Period", "Difference in J", "Mean", "Lower bound, each seed", "Threshold",
                "Outcome"], h4, 2),
        *parts,
    ])  # fmt: skip
