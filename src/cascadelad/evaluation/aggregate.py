"""Multi-seed result tables for results/ (S7-3, S7-4, S8-9).

Runs are chosen explicitly in configs/aggregate.yaml, one label per method variant (D-133c).
Every selected run must come from a clean git tree and the full dataset (data.max_lines null,
D-7e94); runs of one label may differ only in the ignored config keys (seed, run_name, ...).
Problems are collected and raised together as one AggregationError.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf

from cascadelad.evaluation.report import (
    format_ci_table,
    format_reported_table,
    format_table,
)

RUN_FILES = ("config.yaml", "metrics.json", "git_commit.txt")
CLEAN_STATE = "clean"
BASELINE_THRESHOLD = "rule"  # trivial baselines use a fixed rule, not a fitted threshold
GATE_NO_SEED = "all"  # key of an S8-9 row that does not depend on the detector seed (keyword)
PILOT_PERIOD = "validation"  # D_val+, read by the pilot only (D-dd63)


class AggregationError(Exception):
    """One or more selected runs cannot go into results/; `errors` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("\n".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class RunRecord:
    label: str
    run_name: str
    dataset: str
    split: str
    seed: int
    threshold_method: str
    test: dict
    baselines: dict[str, dict]
    ci_level: float
    test_dedup: dict | None = None  # D-8293 view, present only when the run wrote it
    baselines_dedup: dict[str, dict] = field(default_factory=dict)


@dataclass(frozen=True)
class GateRecord:
    """One S8-9 run: every baseline without an LLM on one period, all detector seeds (D-8981)."""

    run_name: str
    dataset: str
    split: str
    period: str
    seeds: list[int]
    threshold_method: str
    ci_level: float
    rows: dict[str, list[dict]]  # one metric dict per seed; a single one without a seed


def _flatten(tree: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{path}."))
        else:
            out[path] = value
    return out


def _comparable(config: dict, ignore_keys: list[str]) -> dict[str, object]:
    """Flattened config without the ignored keys and anything below them."""
    return {key: value for key, value in _flatten(config).items()
            if not any(key == k or key.startswith(f"{k}.") for k in ignore_keys)}  # fmt: skip


def _select(runs_dir: Path, methods: list[dict], errors: list[str]) -> list[tuple[str, Path]]:
    """(label, run dir) pairs in config order; a run selected by two labels is an error."""
    owner: dict[str, str] = {}
    selected: list[tuple[str, Path]] = []
    for method in methods:
        label = method["label"]
        for pattern in method["runs"]:
            matches = sorted(p for p in runs_dir.glob(pattern) if p.is_dir())
            if not matches:
                errors.append(f"{label}: no run in {runs_dir} matches {pattern!r}")
            for run in matches:
                if run.name in owner:
                    if owner[run.name] != label:
                        errors.append(f"{run.name}: selected by labels {owner[run.name]!r} "
                                      f"and {label!r}")  # fmt: skip
                    continue
                owner[run.name] = label
                selected.append((label, run))
    return selected


def _read_run(run: Path, errors: list[str]) -> tuple[dict, dict] | None:
    """(config, metrics) of a run that may go into results/: complete, clean tree, all lines."""
    missing = [name for name in RUN_FILES if not (run / name).is_file()]
    if missing:
        errors.append(f"{run.name}: missing {', '.join(missing)}")
        return None
    config = OmegaConf.to_container(OmegaConf.load(run / "config.yaml"), resolve=True)
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    state = (run / "git_commit.txt").read_text(encoding="utf-8").split()
    ok = True
    if not state or state[-1] != CLEAN_STATE:
        errors.append(f"{run.name}: git tree not {CLEAN_STATE} ({' '.join(state)})")
        ok = False
    data = metrics.get("data")
    if not isinstance(data, dict) or "max_lines" not in data:
        errors.append(f"{run.name}: metrics.json has no data.max_lines")
        ok = False
    elif data["max_lines"] is not None:
        errors.append(f"{run.name}: data.max_lines = {data['max_lines']}, must be null")
        ok = False
    return (config, metrics) if ok else None


def _load_one(label: str, run: Path, errors: list[str]) -> tuple[RunRecord, dict] | None:
    loaded = _read_run(run, errors)
    if loaded is None:
        return None
    config, metrics = loaded
    record = RunRecord(
        label=label,
        run_name=run.name,
        dataset=config["dataset"]["name"],
        split=config["split"]["name"],
        seed=int(config["seed"]),
        threshold_method=metrics["threshold_method"],
        test=metrics["test"],
        baselines={name: entry["test"] for name, entry in metrics.get("baselines", {}).items()},
        ci_level=float(config["evaluation"]["bootstrap"]["ci_level"]),
        test_dedup=metrics.get("test_dedup"),
        baselines_dedup={
            name: entry["test_dedup"]
            for name, entry in metrics.get("baselines", {}).items()
            if "test_dedup" in entry
        },
    )
    return record, config


def load_runs(runs_dir: Path, methods: list[dict], ignore_keys: list[str]) -> list[RunRecord]:
    """Load and check every selected run; raise AggregationError listing all problems."""
    errors: list[str] = []
    records: list[RunRecord] = []
    # D-133c: runs of one label are compared per dataset (a label may span HDFS and BGL).
    reference: dict[tuple[str, str], tuple[str, dict[str, object]]] = {}
    for label, run in _select(Path(runs_dir), methods, errors):
        loaded = _load_one(label, run, errors)
        if loaded is None:
            continue
        record, config = loaded
        flat = _comparable(config, ignore_keys)
        ref_key = (label, record.dataset)
        if ref_key not in reference:
            reference[ref_key] = (run.name, flat)
        else:
            ref_name, ref_flat = reference[ref_key]
            diff = sorted(k for k in ref_flat.keys() | flat.keys()
                          if ref_flat.get(k) != flat.get(k))  # fmt: skip
            if diff:
                errors.append(f"{run.name}: config differs from {ref_name} (label {label!r}) "
                              f"in {', '.join(diff)}")  # fmt: skip
                continue
        records.append(record)
    if errors:
        raise AggregationError(errors)
    return records


def _gate_rows(run_name: str, metrics: dict, errors: list[str]) -> dict[str, list[dict]]:
    """Rows of an S8-9 metrics.json as `format_table` takes them, in seed order."""
    out: dict[str, list[dict]] = {}
    for method, runs in metrics["rows"].items():
        keys = [GATE_NO_SEED] if GATE_NO_SEED in runs else [f"seed{k}" for k in metrics["seeds"]]
        missing = [key for key in keys if key not in runs]
        if missing:
            errors.append(f"{run_name}: {method} has no row for {', '.join(missing)}")
            continue
        out[method] = [runs[key] for key in keys]
    return out


def load_gate_runs(runs_dir: Path, names: list[str], min_seeds: int) -> list[GateRecord]:
    """Load and check the S8-9 runs, in config order; AggregationError lists all problems."""
    errors: list[str] = []
    records: list[GateRecord] = []
    owner: dict[tuple[str, str, str], str] = {}
    for name in names:
        run = Path(runs_dir) / name
        if not run.is_dir():
            errors.append(f"gate_runs: no run {name!r} in {runs_dir}")
            continue
        loaded = _read_run(run, errors)
        if loaded is None:
            continue
        config, metrics = loaded
        seeds = sorted(set(metrics["seeds"]))
        if len(seeds) < min_seeds:
            errors.append(f"{name}: {len(seeds)} seed(s) {seeds}, need at least {min_seeds}")
        record = GateRecord(
            run_name=name,
            dataset=config["dataset"]["name"],
            split=config["split"]["name"],
            period=metrics["period"],
            seeds=metrics["seeds"],
            threshold_method=config["threshold"]["method"],
            ci_level=float(config["evaluation"]["bootstrap"]["ci_level"]),
            rows=_gate_rows(name, metrics, errors),
        )
        key = (record.dataset, record.split, record.period)
        if key in owner:
            errors.append(f"{' x '.join(key)}: selected twice ({owner[key]}, {name})")
            continue
        owner[key] = name
        records.append(record)
    if errors:
        raise AggregationError(errors)
    return records


DEDUP_VIEW = "dedup: count vector unseen in train"  # D-8293
TableKey = tuple[str, str, str]  # dataset, split, threshold_method


def _same(a: dict | None, b: dict | None) -> bool:
    """Equal metric dicts, NaN equal to NaN (evaluate() writes NaN score metrics without scores)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def group_runs(
    records: list[RunRecord], min_seeds: int
) -> dict[TableKey, dict[str, list[RunRecord]]]:
    """One table per dataset x split x threshold_method, one row (label) per method variant.

    Each row needs at least `min_seeds` distinct seeds (S7-3) and no seed twice; all rows of a
    table must share the same seeds, so methods are compared on the same splits.
    """
    errors: list[str] = []
    groups: dict[TableKey, dict[str, list[RunRecord]]] = {}
    for record in records:
        key = (record.dataset, record.split, record.threshold_method)
        groups.setdefault(key, {}).setdefault(record.label, []).append(record)
    for key, table in groups.items():
        where = " x ".join(key)
        without = [r.run_name for runs in table.values() for r in runs if r.test_dedup is None]
        if without and len(without) < sum(len(runs) for runs in table.values()):
            errors.append(f"{where}: test_dedup missing in {', '.join(sorted(without))} "
                          "but present in other runs of the table")  # fmt: skip
        for label, runs in table.items():
            runs.sort(key=lambda r: r.seed)
            seeds = [r.seed for r in runs]
            for seed in sorted({s for s in seeds if seeds.count(s) > 1}):
                names = ", ".join(r.run_name for r in runs if r.seed == seed)
                errors.append(f"{where} | {label}: seed {seed} appears more than once ({names})")
            if len(set(seeds)) < min_seeds:
                errors.append(f"{where} | {label}: {len(set(seeds))} seed(s) "
                              f"{sorted(set(seeds))}, need at least {min_seeds}")  # fmt: skip
        seed_sets = {label: sorted({r.seed for r in runs}) for label, runs in table.items()}
        if len({tuple(s) for s in seed_sets.values()}) > 1:
            listed = "; ".join(f"{label} {seeds}" for label, seeds in seed_sets.items())
            errors.append(f"{where}: seeds differ between methods ({listed})")
    if errors:
        raise AggregationError(errors)
    return groups


def collect_baselines(
    records: list[RunRecord], *, dedup: bool = False
) -> dict[tuple[str, str], dict[str, list[dict]]]:
    """Trivial baselines per dataset x split (D-a813), taken once instead of once per run.

    Every run with the same dataset, split and seed must carry the same baselines with
    identical numbers. A baseline identical over all seeds keeps one dict; otherwise one dict
    per seed, sorted by seed (a random split depends on the seed). With `dedup`, the same
    holds for the dedup view of the baselines (D-8293); runs without it contribute none.
    """
    errors: list[str] = []

    def baselines_of(record: RunRecord) -> dict[str, dict]:
        return record.baselines_dedup if dedup else record.baselines

    by_seed: dict[tuple[str, str], dict[int, RunRecord]] = {}
    for record in records:
        seeds = by_seed.setdefault((record.dataset, record.split), {})
        first = seeds.setdefault(record.seed, record)
        if first is record:
            continue
        for name in sorted(baselines_of(first).keys() | baselines_of(record).keys()):
            if not _same(baselines_of(first).get(name), baselines_of(record).get(name)):
                errors.append(f"{record.dataset} x {record.split} seed {record.seed}: baseline "
                              f"{name} differs between {first.run_name} and "
                              f"{record.run_name}")  # fmt: skip
    out: dict[tuple[str, str], dict[str, list[dict]]] = {}
    for key, seeds in by_seed.items():
        ordered = [seeds[seed] for seed in sorted(seeds)]
        names = list(dict.fromkeys(name for r in ordered for name in baselines_of(r)))
        table: dict[str, list[dict]] = {}
        for name in names:
            missing = [r.run_name for r in ordered if name not in baselines_of(r)]
            if missing:
                errors.append(f"{' x '.join(key)}: baseline {name} missing in "
                              f"{', '.join(missing)}")  # fmt: skip
                continue
            runs = [baselines_of(r)[name] for r in ordered]
            table[name] = runs[:1] if all(_same(run, runs[0]) for run in runs) else runs
        out[key] = table
    if errors:
        raise AggregationError(errors)
    return out


REPORTED_FIELDS = ("method", "source", "split", "metrics")


def load_reported(files: list[str]) -> dict[str, list[dict]]:
    """Paper numbers per dataset from configs/reported/*.yaml (S7-4, D-6a74)."""
    errors: list[str] = []
    out: dict[str, list[dict]] = {}
    for file in files:
        content = OmegaConf.to_container(OmegaConf.load(file), resolve=True)
        entries = out.setdefault(content["dataset"], [])
        for i, entry in enumerate(content.get("reported") or []):
            missing = [field for field in REPORTED_FIELDS if field not in entry]
            if missing:
                errors.append(f"{file}: reported[{i}] lacks {', '.join(missing)}")
                continue
            entries.append(entry)
    if errors:
        raise AggregationError(errors)
    return out


def _seeds(records: list[RunRecord]) -> list[int]:
    return sorted({r.seed for r in records})


def _ci_level(key: TableKey, table: dict[str, list[RunRecord]], errors: list[str]) -> float:
    levels = {r.ci_level for runs in table.values() for r in runs}
    if len(levels) > 1:
        errors.append(f"{' x '.join(key)}: runs use different ci_level {sorted(levels)}")
    return min(levels)


def _gate_text(record: GateRecord, cfg: dict) -> list[str]:
    """Section of one S8-9 run: the shared metric table, then its own CI table."""
    title = f"## baselines without an LLM (S8-9): {record.split}, {record.period}\n"
    note = ["Pilot period (D_val+), not a main result.\n"] if record.period == PILOT_PERIOD else []
    threshold = (f"{record.threshold_method} on D_val (routing_only: D_val with empty N(S)); "
                 "keyword: rule")  # fmt: skip
    common = {
        "dataset": record.dataset,
        "split": f"{record.split} ({record.period})",
        "seeds": record.seeds,
        "decimals": cfg["decimals"],
    }
    return [
        title,
        *note,
        format_table(record.rows, threshold=threshold, ddof=cfg["std_ddof"], **common),
        format_ci_table(record.rows, ci_level=record.ci_level, **common),
    ]


def _dataset_text(
    dataset: str,
    groups: dict[TableKey, dict[str, list[RunRecord]]],
    baselines: dict[tuple[str, str], dict[str, list[dict]]],
    baselines_dedup: dict[tuple[str, str], dict[str, list[dict]]],
    gate_records: list[GateRecord],
    reported: list[dict],
    cfg: dict,
    errors: list[str],
) -> str:
    decimals, ddof = cfg["decimals"], cfg["std_ddof"]
    parts = [f"# {dataset}\n\nGenerated by scripts/aggregate_results.py; do not edit by hand.\n"]
    splits = list(dict.fromkeys(split for ds, split, _ in groups if ds == dataset))
    for split in splits:
        parts.append(f"## split: {split}\n")
        split_records: list[RunRecord] = []
        for key, table in groups.items():
            if key[:2] != (dataset, split):
                continue
            runs = [r for rows in table.values() for r in rows]
            split_records += runs
            seeds = _seeds(runs)
            rows = {label: [r.test for r in rows] for label, rows in table.items()}
            parts.append(f"### threshold: {key[2]}\n")
            parts.append(format_table(rows, dataset=dataset, split=split, seeds=seeds,
                                      threshold=key[2], decimals=decimals, ddof=ddof))  # fmt: skip
            parts.append(format_ci_table(rows, dataset=dataset, split=split, seeds=seeds,
                                         ci_level=_ci_level(key, table, errors),
                                         decimals=decimals))  # fmt: skip
            if all(r.test_dedup is not None for r in runs):  # group_runs rejects a mix
                dedup_rows = {lab: [r.test_dedup for r in rs] for lab, rs in table.items()}
                dedup_split = f"{split} ({DEDUP_VIEW})"
                parts.append(f"### threshold: {key[2]}, {DEDUP_VIEW}\n")
                parts.append(format_table(dedup_rows, dataset=dataset, split=dedup_split,
                                          seeds=seeds, threshold=key[2], decimals=decimals,
                                          ddof=ddof))  # fmt: skip
                parts.append(format_ci_table(dedup_rows, dataset=dataset, split=dedup_split,
                                             seeds=seeds, ci_level=_ci_level(key, table, errors),
                                             decimals=decimals))  # fmt: skip
        base = baselines.get((dataset, split), {})
        if base:
            parts.append(f"### baselines (threshold: {BASELINE_THRESHOLD})\n")
            parts.append(format_table(base, dataset=dataset, split=split,
                                      seeds=_seeds(split_records), threshold=BASELINE_THRESHOLD,
                                      decimals=decimals, ddof=ddof))  # fmt: skip
        base_dedup = baselines_dedup.get((dataset, split), {})
        if base_dedup:
            parts.append(f"### baselines (threshold: {BASELINE_THRESHOLD}), {DEDUP_VIEW}\n")
            parts.append(format_table(base_dedup, dataset=dataset, split=f"{split} ({DEDUP_VIEW})",
                                      seeds=_seeds(split_records), threshold=BASELINE_THRESHOLD,
                                      decimals=decimals, ddof=ddof))  # fmt: skip
    for record in gate_records:
        if record.dataset == dataset:
            parts += _gate_text(record, cfg)
    table = format_reported_table(reported, dataset=dataset, decimals=decimals)
    if table:
        parts.append("## reported (not our runs)\n")
        parts.append(table)
    return "\n".join(parts)


def aggregate(cfg: dict) -> list[Path]:
    """Check the selected runs, then write <output_dir>/<dataset>.md for each dataset.

    Nothing is written unless every check passes. Per split: one mean ± std table and one CI
    table (D-5a19) per threshold_method, then the baseline table; then one section per S8-9 run
    (`gate_runs`, optional); reported paper numbers last.
    """
    if not cfg["methods"]:
        raise AggregationError(["no run selected: configs/aggregate.yaml methods is empty"])
    records = load_runs(Path(cfg["runs_dir"]), cfg["methods"], cfg["ignore_config_keys"])
    groups = group_runs(records, cfg["min_seeds"])
    baselines = collect_baselines(records)
    baselines_dedup = collect_baselines(records, dedup=True)
    gate_records = load_gate_runs(
        Path(cfg["runs_dir"]), cfg.get("gate_runs") or [], cfg["min_seeds"]
    )
    reported = load_reported(cfg["reported_files"])
    datasets = list(dict.fromkeys(r.dataset for r in records))
    errors = [f"{r.run_name}: dataset {r.dataset} has no run in methods"
              for r in gate_records if r.dataset not in datasets]  # fmt: skip
    texts = {
        dataset: _dataset_text(
            dataset,
            groups,
            baselines,
            baselines_dedup,
            gate_records,
            reported.get(dataset, []),
            cfg,
            errors,
        )
        for dataset in datasets
    }
    if errors:
        raise AggregationError(errors)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dataset, text in texts.items():
        path = out_dir / f"{dataset}.md"
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths
