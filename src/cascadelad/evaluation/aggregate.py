"""Multi-seed result tables for results/ (S7-3, S7-4).

Runs are chosen explicitly in configs/aggregate.yaml, one label per method variant (D-133c).
Every selected run must come from a clean git tree and the full dataset (data.max_lines null,
D-7e94); runs of one label may differ only in the ignored config keys (seed, run_name, ...).
Problems are collected and raised together as one AggregationError.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

RUN_FILES = ("config.yaml", "metrics.json", "git_commit.txt")
CLEAN_STATE = "clean"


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


def _load_one(label: str, run: Path, errors: list[str]) -> tuple[RunRecord, dict] | None:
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
    if not ok:
        return None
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
    )
    return record, config


def load_runs(runs_dir: Path, methods: list[dict], ignore_keys: list[str]) -> list[RunRecord]:
    """Load and check every selected run; raise AggregationError listing all problems."""
    errors: list[str] = []
    records: list[RunRecord] = []
    reference: dict[str, tuple[str, dict[str, object]]] = {}
    for label, run in _select(Path(runs_dir), methods, errors):
        loaded = _load_one(label, run, errors)
        if loaded is None:
            continue
        record, config = loaded
        flat = _comparable(config, ignore_keys)
        if label not in reference:
            reference[label] = (run.name, flat)
        else:
            ref_name, ref_flat = reference[label]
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


def collect_baselines(records: list[RunRecord]) -> dict[tuple[str, str], dict[str, list[dict]]]:
    """Trivial baselines per dataset x split (D-a813), taken once instead of once per run.

    Every run with the same dataset, split and seed must carry the same baselines with
    identical numbers. A baseline identical over all seeds keeps one dict; otherwise one dict
    per seed, sorted by seed (a random split depends on the seed).
    """
    errors: list[str] = []
    by_seed: dict[tuple[str, str], dict[int, RunRecord]] = {}
    for record in records:
        seeds = by_seed.setdefault((record.dataset, record.split), {})
        first = seeds.setdefault(record.seed, record)
        if first is record:
            continue
        for name in sorted(first.baselines.keys() | record.baselines.keys()):
            if not _same(first.baselines.get(name), record.baselines.get(name)):
                errors.append(f"{record.dataset} x {record.split} seed {record.seed}: baseline "
                              f"{name} differs between {first.run_name} and "
                              f"{record.run_name}")  # fmt: skip
    out: dict[tuple[str, str], dict[str, list[dict]]] = {}
    for key, seeds in by_seed.items():
        ordered = [seeds[seed] for seed in sorted(seeds)]
        names = list(dict.fromkeys(name for r in ordered for name in r.baselines))
        table: dict[str, list[dict]] = {}
        for name in names:
            missing = [r.run_name for r in ordered if name not in r.baselines]
            if missing:
                errors.append(f"{' x '.join(key)}: baseline {name} missing in "
                              f"{', '.join(missing)}")  # fmt: skip
                continue
            runs = [r.baselines[name] for r in ordered]
            table[name] = runs[:1] if all(_same(run, runs[0]) for run in runs) else runs
        out[key] = table
    if errors:
        raise AggregationError(errors)
    return out
