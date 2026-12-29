"""Ablation tables of gate 2 (spec v0.4, 4.5) from the metrics of stored runs.

Reads only what the named runs wrote and the run index. No log, label or prediction is opened.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

NA = "–"
CLEAN = "clean"
RUN_FILES = ("config.yaml", "metrics.json", "git_commit.txt")
SOURCE_HEADER = ("Period", "Evidence", "Index", "Run", "Commit", "Anomalous windows", "Days")
BLOCKS = ("rows", "templates", "paired_f1")  # the parts of metrics.json that the tables print


@dataclass(frozen=True)
class GateRun:
    name: str
    sha: str
    metrics: dict
    models: dict[str, tuple[str, str]]  # role -> (model, provider)


def read_run(run_dir: Path) -> GateRun:
    """A complete run of the template gate from a clean tree; anything else raises."""
    missing = [f for f in RUN_FILES if not (run_dir / f).is_file()]
    if missing:
        raise ValueError(f"{run_dir.name}: missing {', '.join(missing)}")
    sha, _, state = (run_dir / "git_commit.txt").read_text(encoding="utf-8").strip().partition(" ")
    if state != CLEAN:
        raise ValueError(f"{run_dir.name}: git tree not clean ({state or 'unknown'})")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    absent = [k for k in (*BLOCKS, "prompt") if k not in metrics]
    if absent:
        raise ValueError(f"{run_dir.name}: metrics.json has no {', '.join(absent)}")
    config = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml"), resolve=True)
    models = {
        role: (m["model"], m["provider"])
        for role, m in config["template_gate"]["models"].items()
        if m is not None
    }
    return GateRun(run_dir.name, sha, metrics, models)


def check_index(run: GateRun, record: Mapping) -> None:
    """The run directory is not in git: every number a table can print must equal the index."""
    problems = []
    if record["status"] != "ok" or record["dirty"]:
        problems.append("not a clean, finished run in the index")
    if Path(record["params"]["run_dir"]).name != run.name:
        problems.append(f"the index names {record['params']['run_dir']}")
    if not run.sha.startswith(record["sha"]):
        problems.append(f"commit {run.sha[:7]}, index {record['sha']}")
    stored = {
        f"{block}.{name}.{key}": value
        for block in BLOCKS
        for name, values in run.metrics[block].items()
        for key, value in values.items()
    }
    logged = {k: v for k, v in record["metrics"].items() if k.split(".")[0] in BLOCKS}
    for path in {**stored, **logged}:  # both ways: a rule cut from the copy would print a dash
        value, other = stored.get(path), logged.get(path)
        if value == value and value != other:  # a score that a rule lacks is NaN in the run
            problems.append(f"{path} is {value}, index {other}")
    if problems:
        raise ValueError(f"{run.name}, {record['id']}: {'; '.join(problems[:3])}")


def check_frozen(runs: Sequence[GateRun]) -> None:
    """One prompt and one pair of models in every run (freeze of D-222a)."""
    prompts = {r.metrics["prompt"] for r in runs}
    models = {tuple(sorted(r.models.items())) for r in runs}
    if len(prompts) != 1 or len(models) != 1:
        raise ValueError(f"runs differ in the frozen parts: {prompts}, {models}")


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], n_text: int = 1) -> str:
    align = ["---"] * n_text + ["---:"] * (len(header) - n_text)
    return "\n".join("| " + " | ".join(line) + " |" for line in (header, align, *rows))


def _interval(point: float, low: float, high: float, sign: str = "") -> str:
    return f"{point:{sign}.3f} [{low:{sign}.3f}, {high:{sign}.3f}]"


def _f1(row: Mapping) -> str:
    return _interval(row["f1"], row["f1_ci_low"], row["f1_ci_high"])


def _wrong_windows(row: Mapping) -> str:
    return f"{row['fp']} / {row['fn']}"


def _templates(row: Mapping) -> str:
    faulty, harmless = row["tp"] + row["fn"], row["fp"] + row["tn"]
    return f"{row['tp']} of {faulty} / {row['fp']} of {harmless}"


def _difference(row: Mapping) -> str:
    return _interval(row["diff"], row["low"], row["high"], "+")


def period_table(
    runs: Mapping[str, GateRun], block: str, labels: Mapping[str, str], cell: Callable
) -> str:
    """One row per label, one column per period; what a run did not store is a dash."""
    rows = []
    for name, label in labels.items():
        found = [r.metrics[block].get(name) for r in runs.values()]
        rows.append([label, *(NA if row is None else cell(row) for row in found)])
    return _table(["Rule", *runs], rows)


def load_runs(cfg: Mapping, entries: Sequence[Mapping]) -> list[GateRun]:
    """The run of every entry (`run`, `id`), checked against its line of the index."""
    lines = Path(cfg["index_file"]).read_text(encoding="utf-8").splitlines()
    index = {r["id"]: r for r in map(json.loads, filter(None, lines))}
    runs = [read_run(Path(cfg["runs_dir"]) / e["run"]) for e in entries]
    for entry, run in zip(entries, runs, strict=True):
        check_index(run, index[entry["id"]])
    return runs


def _source(period: Mapping, entry: Mapping, run: GateRun) -> list[str]:
    n = run.metrics["rows"]["none"]
    size, days = f"{n['tp'] + n['fn']} of {n['n']}", str(int(n["ci_n_clusters"]))
    return [period["title"], period["evidence"], entry["id"], run.name, run.sha[:7], size, days]


def _write(cfg: Mapping, parts: Sequence[str]) -> Path:
    path = Path(cfg["table_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    return path


def build(cfg: Mapping) -> Path:
    """Check the runs, then write the table file; every number is copied from a stored run."""
    periods, labels = cfg["periods"], cfg["confirmation"]
    runs = {p["title"]: r for p, r in zip(periods, load_runs(cfg, periods), strict=True)}
    check_frozen(list(runs.values()))
    pairs = {f"{a} - {b}": f"{labels[a]} − {labels[b]}" for a, b in cfg["pairs"]}
    stored = {k for r in runs.values() for block in ("rows", "paired_f1") for k in r.metrics[block]}
    unknown = {*labels, *pairs} - stored
    if unknown:  # a misspelt name would print a row of dashes
        raise ValueError(f"no run stored {sorted(unknown)}")
    first = next(iter(runs.values()))
    models = ", ".join(f"{role}: {m} ({p})" for role, (m, p) in first.models.items())
    sources = [_source(p, p, runs[p["title"]]) for p in periods]
    parts = [
        f"# {cfg['title']}",
        "Generated by scripts/gate_tables.py from stored runs; do not edit by hand.",
        f"Prompt {first.metrics['prompt']}; models {models}.",
        *cfg["notes"],
        _table(SOURCE_HEADER, sources, 5),
        "## F1 [95% interval by day]",
        period_table(runs, "rows", labels, _f1),
        "## Windows: false alarms / misses",
        period_table(runs, "rows", labels, _wrong_windows),
        "## New templates: faulty ones caught / harmless ones flagged",
        period_table(runs, "templates", labels, _templates),
        "## Paired differences in F1 [95% interval by day]",
        period_table(runs, "paired_f1", pairs, _difference),
    ]
    return _write(cfg, parts)


def _scored(run: GateRun) -> dict:
    """What a run was scored on: its windows, their labels, the days and the new templates."""
    n, t = run.metrics["rows"]["none"], run.metrics["templates"]["none"]
    return {
        "spans": run.metrics["spans"],
        "windows": n["n"],
        "anomalous": n["tp"] + n["fn"],
        "days": n["ci_n_clusters"],
        "templates": sum(t[k] for k in ("tp", "fp", "fn", "tn")),
        "faulty": t["tp"] + t["fn"],
    }


def check_pair(first: GateRun, second: GateRun) -> None:
    """`second` asks the second model of `first` the same question about the same windows."""
    problems = []
    if first.metrics["prompt"] != second.metrics["prompt"]:
        problems.append("another prompt")
    asked = second.models["main"]
    if asked != first.models["second"] or asked == first.models["main"]:
        problems.append(f"asks {asked}, not the second model")
    a, b = _scored(first), _scored(second)
    problems += [f"{k} {a[k]} and {b[k]}" for k in a if a[k] != b[k]]
    if problems:
        raise ValueError(f"{first.name} and {second.name}: {'; '.join(problems)}")


def build_models(cfg: Mapping) -> Path:
    """The same rules with either model as the one that is asked; numbers are copied."""
    periods, rules = cfg["periods"], cfg["rules"]
    entries = [(p, p[role]) for p in periods for role in ("main", "second")]
    runs = load_runs(cfg, [entry for _, entry in entries])
    pairs = list(zip(runs[::2], runs[1::2], strict=True))
    check_frozen([first for first, _ in pairs])
    for first, second in pairs:
        check_pair(first, second)
    rows = []
    for period, pair in zip(periods, pairs, strict=True):
        for rule, label in rules.items():
            for run in pair:
                if not (rule in run.metrics["rows"] and rule in run.metrics["templates"]):
                    raise ValueError(f"{run.name} did not store the rule {rule}")
                row, templates = (run.metrics[block][rule] for block in ("rows", "templates"))
                numbers = [_f1(row), _wrong_windows(row), _templates(templates)]
                rows.append([period["title"], label, run.models["main"][0], *numbers])
    sources = [_source(p, entry, run) for (p, entry), run in zip(entries, runs, strict=True)]
    providers = ", ".join(f"{m} ({p})" for m, p in pairs[0][0].models.values())
    header = ["Period", "Rule", "Model asked", "F1 [95% interval by day]"]
    header += ["Windows: false alarms / misses", "Faulty templates caught / harmless ones flagged"]
    parts = [
        f"# {cfg['title']}",
        "Generated by scripts/gate_model_table.py from stored runs; do not edit by hand.",
        f"Prompt {runs[0].metrics['prompt']}; models {providers}.",
        *cfg["notes"],
        _table(header, rows, 3),
        "## Runs",
        _table(SOURCE_HEADER, sources, 5),
    ]
    return _write(cfg, parts)
