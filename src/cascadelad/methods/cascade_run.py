"""The replay run (S9-1 to S9-7): load one period, replay every policy, write the files.

Verdicts and gate-1 scores come from earlier runs; the detector only scores a window whose
ALLOWED events are deleted. No LLM call, and nothing here reads a label column (the loader
inside `load_content` returns content alone). Every check of the inputs runs before the first
score.

Replicates (D-205e): `cascade_run.repeat_run` names LLM run 2 or 3 over the new-template windows.
Its verdicts replace those of run 1 there; every other window keeps the verdict of run 1. One run
replays one replicate, detector seed s with LLM run s + 1.
"""

from __future__ import annotations

import gc
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from cascadelad.data.prepare import processed_key
from cascadelad.data.vocab import Vocab
from cascadelad.detectors import get_detector
from cascadelad.evaluation.cost import llm_cost
from cascadelad.evaluation.thresholds import Decision, apply_threshold, target_flag_rate
from cascadelad.methods.cascade import (
    CascadePolicy,
    Gate1,
    PeriodWindows,
    ReplayResult,
    replay,
)
from cascadelad.methods.gate_baselines import (
    METRICS_FILE,
    PERIODS,
    PREDICTIONS_FILE,
    SOURCE_SCORE_COLUMN,
    check_pilot_val,
    filter_mask,
    gate1_decision,
    read_windows,
    routing_only_flags,
)
from cascadelad.methods.llm_only import llm_only_flags
from cascadelad.methods.pipeline import (
    check_end_token,
    check_val_is_clean,
    record_vocab_hash,
    score_from_checkpoint,
)
from cascadelad.utils.run import log_section
from cascadelad.verifiers.judgements import Judgement, load_judgements, new_line_groups
from cascadelad.verifiers.new_templates import (
    TemplateKey,
    check_join,
    count_keys,
    read_parsed,
    train_templates,
    window_keys,
)
from cascadelad.verifiers.normalize import line_digests, window_digest
from cascadelad.verifiers.registry import RegistryPolicy, TemplateRegistry
from cascadelad.verifiers.runner import VERDICTS_FILE, WINDOWS_FILE
from cascadelad.verifiers.windows import load_content

LLM_ONLY = "llm_only"
RHO_TOLERANCE = 1e-12
SAME_VERIFIER = ("model", "provider", "prompt_version")  # equal in every LLM run of a cascade
DECISIONS_FILE = "decisions.parquet"
REGISTRY_FILE = "registry.parquet"
PERIOD_WINDOWS_FILE = "windows.parquet"  # not the verifier's windows.jsonl
TEMPLATE_LINES_FILE = "template_lines.parquet"
JUDGEMENTS_FILE = "judgements.jsonl"
CALLS_FILE = "calls.parquet"
REGISTRY_COLUMNS = [
    "drain_id",
    "text",
    "state",
    "normal",
    "anomalous",
    "uncertain",
    "first_seen",
    "last_seen",
    "settled_at",
    "n_verified",
]


@dataclass(frozen=True)
class _Data:
    """What the replay needs of one period, after the large inputs are released."""

    windows: PeriodWindows
    line_counts: dict[str, int]
    val: pd.DataFrame  # main val windows, the source of the gate-1 threshold
    val_has_new: np.ndarray
    judgements: dict[str, Judgement]
    repeat: dict[str, Judgement]  # LLM run 2 or 3 on the new-template windows; empty without one
    n_new: np.ndarray
    widened_only: np.ndarray
    counts: dict[str, int]
    vocab: Vocab
    main_dir: Path


# ---- inputs --------------------------------------------------------------------------------


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.split("\n") if line]


def _policies(cascade: Mapping) -> dict[str, CascadePolicy]:
    out = {}
    for name, p in cascade["policies"].items():
        registry = None
        if p["registry"]:
            registry = RegistryPolicy(k=p["k"], a=p["a"], u=p["u"], cited_only=p["cited_only"])
        out[name] = CascadePolicy(registry=registry, cache=p["cache"])
    return out


def _check_config(cfg: Mapping, baseline: Path, verify: Path) -> tuple[dict, dict]:
    """Everything that can be refused before data is read; returns the two runs' metrics."""
    cascade, period = cfg["cascade"], cfg["gate_baselines"]["period"]
    if period not in PERIODS:
        raise ValueError(f"unknown gate_baselines.period {period!r}, expected one of {PERIODS}")
    check_val_is_clean(cfg)
    check_end_token(cfg)
    if cfg["split"]["drop_train_anomalies"] is not True:
        raise ValueError("the replay needs split.drop_train_anomalies=true")
    target = target_flag_rate(cfg["threshold"])
    if not math.isclose(target, cascade["rho"], rel_tol=0.0, abs_tol=RHO_TOLERANCE):
        raise ValueError(f"cascade.rho {cascade['rho']} differs from the threshold's {target}")
    names = list(cascade["policies"])
    wanted = [cascade["main"], *cascade["cost_grid"].values()]
    missing = [name for name in wanted if name not in names]
    if missing or LLM_ONLY in names:
        raise ValueError(f"cascade.policies lacks {missing} or defines {LLM_ONLY!r}: {names}")

    base_metrics = _read_json(baseline / METRICS_FILE)
    if base_metrics["period"] != period:
        raise ValueError(f"{baseline}: period {base_metrics['period']!r}, expected {period!r}")
    verify_metrics = _read_json(verify / METRICS_FILE)
    if verify_metrics.get("dry_run"):
        raise ValueError(f"{verify} is a dry run: it holds no verdict")
    return base_metrics, verify_metrics


def _check_repeat_config(seeds: Sequence[int], repeat: Path, verify_metrics: Mapping) -> int:
    """The repeat run belongs to this replicate and to the same verifier; returns its run index."""
    metrics = _read_json(repeat / METRICS_FILE)
    if metrics.get("dry_run"):
        raise ValueError(f"{repeat} is a dry run: it holds no verdict")
    if len(seeds) != 1:
        raise ValueError(f"a replay with a repeat run takes one detector seed, got {list(seeds)}")
    index = metrics["run_index"]
    if index < 2 or index != seeds[0] + 1:
        raise ValueError(
            f"detector seed {seeds[0]} pairs with LLM run {seeds[0] + 1} (D-205e), but {repeat} "
            f"has run_index {index}; run 1 needs no repeat run"
        )
    if verify_metrics.get("run_index", 1) != 1:
        raise ValueError(f"the verify run must be LLM run 1, got {verify_metrics['run_index']}")
    modes = (verify_metrics.get("selection_mode"), metrics.get("selection_mode"))
    if modes != ("all", "new_templates"):
        raise ValueError(
            "selection_mode must be 'all' in the verify run and 'new_templates' in the repeat "
            f"run, got {modes}"
        )
    for key in SAME_VERIFIER:
        if metrics[key] != verify_metrics[key]:
            raise ValueError(
                f"{key} differs between the LLM runs: {verify_metrics[key]!r}, {metrics[key]!r}"
            )
    return index


def _load(cfg: Mapping, verify: Path, repeat: Path | None) -> _Data:
    """Period windows, content (digests, verdicts), then train, val and the parse."""
    period = cfg["gate_baselines"]["period"]
    processed_root = Path(cfg["paths"]["processed_dir"])
    main_dir = processed_root / processed_key(cfg)
    period_dir, period_split = main_dir, "test"
    if period == "validation":
        pilot_cfg = {**cfg, "split": {**cfg["split"], "drop_val_anomalies": False}}
        period_dir, period_split = processed_root / processed_key(pilot_cfg), "val"
        if (period_dir / "vocab.json").read_bytes() != (main_dir / "vocab.json").read_bytes():
            raise ValueError(f"vocab.json differs between {main_dir} and {period_dir}")

    frame = read_windows(period_dir, period_split)
    content = load_content(cfg["dataset"])
    digests = line_digests(content)
    judgements = load_judgements(
        _read_jsonl(verify / VERDICTS_FILE), frame, content, cfg["llm"]["prompt"]
    )
    repeated = {}
    if repeat is not None:
        repeated = load_judgements(
            _read_jsonl(repeat / VERDICTS_FILE), frame, content, cfg["llm"]["prompt"]
        )
    del content
    gc.collect()

    train = read_windows(main_dir, "train")
    val = read_windows(main_dir, "val")
    if period == "validation":
        check_pilot_val(val, frame)
    vocab = Vocab.from_json(main_dir / "vocab.json")
    parsed = read_parsed(Path(cfg["parser"]["parsed_dir"]) / cfg["gate_baselines"]["parsed_key"])
    if len(digests) != len(parsed):
        raise ValueError(f"{len(digests)} log lines, but {len(parsed)} parsed lines")
    for windows in (train, val, frame):
        check_join(windows, parsed, vocab)
    templates = train_templates(vocab, train["line_pos"], parsed)
    val_keys = window_keys(val, parsed, templates)
    keys = window_keys(frame, parsed, templates)
    del parsed

    train_digests = frozenset(window_digest(digests, p) for p in train["line_pos"])
    period_digests = [window_digest(digests, p) for p in frame["line_pos"]]
    new = [{k for k in window if k is not None} for window in keys]
    line_pos = list(frame["line_pos"])
    windows = PeriodWindows(
        group_ids=frame["group_id"].tolist(),
        timestamps=frame["timestamp"].to_numpy(),
        first_line=np.asarray([p[0] for p in line_pos], dtype=np.int64),
        event_ids=[np.asarray(e) for e in frame["event_ids"]],
        keys=keys,
        digests=period_digests,
        in_train=filter_mask(train_digests, period_digests),
    )
    return _Data(
        windows=windows,
        line_counts={g: len(p) for g, p in zip(windows.group_ids, line_pos, strict=True)},
        val=val,
        val_has_new=np.asarray([any(k is not None for k in w) for w in val_keys], dtype=bool),
        judgements=judgements,
        repeat=repeated,
        n_new=np.asarray([len(n) for n in new], dtype=np.int64),
        widened_only=np.asarray(
            [bool(n) and all(text is not None for _, text in n) for n in new], dtype=bool
        ),
        counts=count_keys(keys),
        vocab=vocab,
        main_dir=main_dir,
    )


def _check_verdicts(
    data: _Data,
    judgements: Mapping[str, Judgement],
    verify: Path,
    *,
    every: bool,
    expected: int,
    expected_key: str,
) -> None:
    """The verdicts answer exactly the windows the LLM run had to take, with the same N(S).

    Those are all windows of the period (`every`), or its new-template windows.
    """
    ids = data.windows.group_ids
    new = {
        g: {k for k in keys if k is not None}
        for g, keys in zip(ids, data.windows.keys, strict=True)
    }
    wanted = set(ids) if every else {g for g in ids if new[g]}
    got = set(judgements)
    if got != wanted:
        raise ValueError(
            f"verdict ids differ from the windows to verify: {len(wanted - got)} missing, "
            f"{len(got - wanted)} extra"
        )
    if len(got) != expected:
        raise ValueError(f"{len(got)} verdicts, cascade_run.{expected_key} is {expected}")

    rows = _read_jsonl(verify / WINDOWS_FILE)
    if len(rows) != len(got) or {r["id"] for r in rows} != got:
        raise ValueError(f"{WINDOWS_FILE} and {VERDICTS_FILE} of {verify} hold different ids")
    differ = [r["id"] for r in rows if {tuple(k) for k in r["new_templates"]} != new[r["id"]]]
    if differ:
        raise ValueError(
            f"N(S) differs from {WINDOWS_FILE} for {len(differ)} windows, e.g. {differ[:3]}"
        )


def _baseline_predictions(data: _Data, baseline: Path, seeds: Sequence[int]) -> pd.DataFrame:
    columns = ["group_id", "n_new", "keyword"]
    for seed in seeds:
        columns += [f"routing_only_seed{seed}", f"score_seed{seed}"]
    frame = pd.read_parquet(baseline / PREDICTIONS_FILE, columns=columns)
    if frame["group_id"].tolist() != data.windows.group_ids:
        raise ValueError(f"{baseline}: group_id differs from the windows of the period")
    if not np.array_equal(frame["n_new"].to_numpy(), data.n_new):
        raise ValueError(f"{baseline}: n_new differs from the recomputed N(S)")
    return frame


def _decisions_of_gate1(
    cfg: Mapping,
    data: _Data,
    predictions: pd.DataFrame,
    base_metrics: Mapping,
    seeds: Sequence[int],
) -> dict[int, Decision]:
    """Gate-1 threshold per seed; it and routing-only must equal the baseline run's."""
    out = {}
    for seed in seeds:
        source_run = cfg["gate_baselines"]["source_run"].format(seed=seed)
        source = pd.read_parquet(
            Path(source_run) / "scores.parquet",
            columns=["split", "group_id", SOURCE_SCORE_COLUMN],
        )
        rows = source[source["split"] == "val"]
        if rows["group_id"].tolist() != data.val["group_id"].tolist():
            raise ValueError(f"{source_run}: val windows differ from the processed val split")
        decision = gate1_decision(
            rows[SOURCE_SCORE_COLUMN].to_numpy(), data.val_has_new, cfg["threshold"]
        )
        saved = base_metrics["gate1"][f"seed{seed}"]
        if (decision.tau, decision.inclusive) != (saved["threshold"], saved["inclusive"]):
            raise ValueError(
                f"seed {seed}: gate-1 threshold ({decision.tau!r}, "
                f"inclusive={decision.inclusive}) differs from the baseline run "
                f"({saved['threshold']!r}, {saved['inclusive']})"
            )
        flags = apply_threshold(
            predictions[f"score_seed{seed}"], decision.tau, inclusive=decision.inclusive
        )
        routing = routing_only_flags(data.n_new > 0, flags, data.windows.in_train)
        if not np.array_equal(routing, predictions[f"routing_only_seed{seed}"].to_numpy()):
            raise ValueError(f"seed {seed}: routing_only differs from the baseline run")
        out[seed] = decision
    return out


# ---- replay --------------------------------------------------------------------------------


def _replay_all(
    cfg: Mapping,
    data: _Data,
    predictions: pd.DataFrame,
    decisions: Mapping[int, Decision],
    policies: Mapping[str, CascadePolicy],
    run_dir: Path,
    logger: logging.Logger,
) -> dict[tuple[str, int], ReplayResult]:
    """Every policy for every seed; one detector at a time, one Gate1 (and memo) per seed."""
    results = {}
    for seed, decision in decisions.items():
        source_run = cfg["gate_baselines"]["source_run"].format(seed=seed)
        cfg_k = {**cfg, "seed": seed, "score_from": source_run}
        checkpoint = score_from_checkpoint(cfg_k)
        detector = get_detector(cfg_k["model"], data.vocab.size)
        detector.load_checkpoint(checkpoint)
        record_vocab_hash(data.main_dir / "vocab.json", run_dir, source_run, logger)
        gate1 = Gate1(
            detector.score, data.windows, predictions[f"score_seed{seed}"].to_numpy(), decision
        )
        for name, policy in policies.items():
            results[name, seed] = replay(
                data.windows,
                data.judgements,
                gate1,
                policy,
                cfg["cascade"]["on_missing_gate1"],
            )
        del detector, gate1
        gc.collect()
    return results


def _llm_only_result(data: _Data) -> ReplayResult:
    """LLM-only in the shape of a replay: every window is sent, and its own verdict decides."""
    ids = data.windows.group_ids
    frame = pd.DataFrame(
        {
            "group_id": pd.Series(ids, dtype=object),
            "pred": llm_only_flags(ids, data.judgements),
            "route": "gate2",
            "decided_by": "llm",
            "verdict": pd.Series([data.judgements[g].verdict for g in ids], dtype=object),
            "judged_by": pd.Series(ids, dtype=object),
            "own_verdict_differs": False,
            "deciding_keys": "[]",
            "n_deleted": np.zeros(len(ids), dtype=np.int64),
            "emptied": False,
            "gate1_score": np.nan,
        }
    )
    return ReplayResult(
        decisions=frame, registry=None, judged=list(ids), unanswered=[], no_counter={}
    )


def _registry_frame(registry: TemplateRegistry) -> pd.DataFrame:
    """One row per template, in the order of first appearance."""
    rows = [
        (
            drain_id,
            text,
            row.state.value,
            row.normal,
            row.anomalous,
            row.uncertain,
            row.first_seen,
            row.last_seen,
            row.settled_at,
            row.n_verified,
        )
        for (drain_id, text), row in registry.rows.items()
    ]
    return pd.DataFrame(rows, columns=REGISTRY_COLUMNS)


def _registries(
    results: Mapping[tuple[str, int], ReplayResult], seeds: Sequence[int]
) -> pd.DataFrame:
    """One registry per policy; gate-1 verdicts never update it, so seeds cannot differ."""
    frames = []
    for (name, seed), result in results.items():
        if seed != seeds[0] or result.registry is None:
            continue
        first = _registry_frame(result.registry)
        for other in seeds[1:]:
            if not first.equals(_registry_frame(results[name, other].registry)):
                raise ValueError(f"policy {name}: registry differs between seeds")
        first.insert(0, "policy", name)
        frames.append(first)
    if not frames:
        return pd.DataFrame(columns=["policy", *REGISTRY_COLUMNS])
    return pd.concat(frames, ignore_index=True)


# ---- outputs -------------------------------------------------------------------------------


def _counts(decisions: pd.DataFrame) -> dict[str, int]:
    route, decided_by = decisions["route"], decisions["decided_by"]
    masks = {
        "n_registry": route == "registry",
        "n_gate2": route == "gate2",
        "n_gate1": route == "gate1",
        "n_cache": decided_by == "cache",
        "n_filter": decided_by == "filter",
        "n_unverified": decided_by == "unverified",
        "n_shortened": (decisions["n_deleted"] > 0) & ~decisions["emptied"],
        "n_emptied": decisions["emptied"],
        "n_own_verdict_differs": decisions["own_verdict_differs"],
    }
    return {name: int(mask.sum()) for name, mask in masks.items()}


def _cost(result: ReplayResult, data: _Data) -> dict:
    """What the cascade needs, whatever the verify run took from its disk cache."""
    return llm_cost(
        [data.judgements[g] for g in result.judged],
        n_windows=len(data.windows.group_ids),
        n_lines=sum(data.line_counts.values()),
        verified_lines=sum(data.line_counts[g] for g in result.judged),
        n_unanswered=len(result.unanswered),
    )


def _llm_only_count(data: _Data, available: bool) -> dict:
    tokens = None
    if available:
        judged = data.judgements.values()
        tokens = {
            "prompt_tokens": sum(j.prompt_tokens for j in judged),
            "completion_tokens": sum(j.completion_tokens for j in judged),
        }
    return {"calls": len(data.windows.group_ids), "tokens": tokens, "available": available}


def _calls_frame(results: Mapping[tuple[str, int], ReplayResult], data: _Data) -> pd.DataFrame:
    """One row per call the cascade needs; `position` is the window's index in the period."""
    position = {g: i for i, g in enumerate(data.windows.group_ids)}
    rows = []
    for (name, seed), result in results.items():
        calls = [(position[g], g, True) for g in result.judged]
        calls += [(position[g], g, False) for g in result.unanswered]
        rows += [(name, seed, *call) for call in sorted(calls)]
    return pd.DataFrame(rows, columns=["policy", "seed", "position", "group_id", "answered"])


def _template_lines(data: _Data) -> pd.DataFrame:
    rows = []
    for group_id, keys in zip(data.windows.group_ids, data.windows.keys, strict=True):
        rows += [(group_id, offset, *key) for offset, key in enumerate(keys) if key is not None]
    return pd.DataFrame(rows, columns=["group_id", "offset", "drain_id", "text"])


def _judgement_row(j: Judgement, keys: Sequence[TemplateKey | None]) -> dict:
    return {
        "id": j.window_id,
        "verdict": j.verdict,
        "cited": j.cited,
        "new_lines": new_line_groups(j, keys),
        "calls": j.calls,
        "prompt_tokens": j.prompt_tokens,
        "completion_tokens": j.completion_tokens,
        "latency_ms": j.latency_ms,
    }


def _nan_to_none(value):
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_nan_to_none(v) for v in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _write(
    run_dir: Path,
    data: _Data,
    predictions: pd.DataFrame,
    results: Mapping[tuple[str, int], ReplayResult],
    registry: pd.DataFrame,
    seeds: Sequence[int],
) -> None:
    frames = []
    for (name, seed), result in results.items():
        frame = result.decisions.copy()
        frame.insert(0, "policy", name)
        frame.insert(1, "seed", seed)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(run_dir / DECISIONS_FILE, index=False)
    registry.to_parquet(run_dir / REGISTRY_FILE, index=False)
    windows = {
        "group_id": data.windows.group_ids,
        "timestamp": data.windows.timestamps,
        "n_new": data.n_new,
        "widened_only": data.widened_only,
        "in_train": data.windows.in_train,
        "keyword": predictions["keyword"].to_numpy(),
    }
    for seed in seeds:
        windows[f"routing_only_seed{seed}"] = predictions[f"routing_only_seed{seed}"].to_numpy()
    pd.DataFrame(windows).to_parquet(run_dir / PERIOD_WINDOWS_FILE, index=False)
    _template_lines(data).to_parquet(run_dir / TEMPLATE_LINES_FILE, index=False)
    with open(run_dir / JUDGEMENTS_FILE, "w", encoding="utf-8") as f:
        for group_id, keys in zip(data.windows.group_ids, data.windows.keys, strict=True):
            if group_id in data.judgements:
                row = _judgement_row(data.judgements[group_id], keys)
                f.write(json.dumps(_nan_to_none(row)) + "\n")
    _calls_frame(results, data).to_parquet(run_dir / CALLS_FILE, index=False)


# ---- the run -------------------------------------------------------------------------------


def run(cfg: Mapping, run_dir: Path, logger: logging.Logger) -> None:
    """Replay every policy of `cfg["cascade"]` over one period, for every detector seed."""
    run_dir = Path(run_dir)
    cascade, seeds = cfg["cascade"], list(cfg["gate_baselines"]["seeds"])
    runs_dir = Path(cfg["paths"]["runs_dir"])
    baseline = runs_dir / cfg["cascade_run"]["baseline_run"]
    verify = runs_dir / cfg["cascade_run"]["verify_run"]
    base_metrics, verify_metrics = _check_config(cfg, baseline, verify)
    repeat_name, repeat, llm_run_index = cfg["cascade_run"].get("repeat_run"), None, 1
    if repeat_name is not None:
        repeat = runs_dir / repeat_name
        llm_run_index = _check_repeat_config(seeds, repeat, verify_metrics)
    policies = _policies(cascade)

    data = _load(cfg, verify, repeat)
    n_windows = len(data.windows.group_ids)
    # LLM-only is LLM run 1 (spec 4.4), so only the replicate of run 1 can hold it.
    available = repeat is None and set(data.judgements) == set(data.windows.group_ids)
    log_section(
        logger,
        "data",
        {
            "raw_dir": cfg["dataset"]["raw_dir"],
            "processed dir": data.main_dir,
            "period": cfg["gate_baselines"]["period"],
            "baseline run": baseline,
            "verify run": verify,
            **({"repeat run": repeat, "LLM run": llm_run_index} if repeat else {}),
            "windows period": n_windows,
            "windows in train (n(S))": int(data.windows.in_train.sum()),
            "vocab size": data.vocab.size,
            "verdicts": len(data.judgements),
            **({"verdicts repeated": len(data.repeat)} if repeat else {}),
            **data.counts,
        },
    )
    _check_verdicts(
        data,
        data.judgements,
        verify,
        every=verify_metrics.get("selection_mode") == "all",
        expected=cfg["cascade_run"]["expected_judgements"],
        expected_key="expected_judgements",
    )
    if repeat is not None:
        _check_verdicts(
            data,
            data.repeat,
            repeat,
            every=False,
            expected=cfg["cascade_run"]["expected_repeat"],
            expected_key="expected_repeat",
        )
        data = replace(data, judgements={**data.judgements, **data.repeat})
    predictions = _baseline_predictions(data, baseline, seeds)
    decisions = _decisions_of_gate1(cfg, data, predictions, base_metrics, seeds)
    gate1 = {
        f"seed{seed}": {
            "threshold": d.tau,
            "inclusive": d.inclusive,
            "val_flag_rate": d.val_flag_rate,
        }
        for seed, d in decisions.items()
    }
    log_section(logger, "gate1", gate1)

    results = _replay_all(cfg, data, predictions, decisions, policies, run_dir, logger)
    names = list(policies)
    if available:
        names.append(LLM_ONLY)
        llm_only = _llm_only_result(data)
        results.update({(LLM_ONLY, seed): llm_only for seed in seeds})
    results = {(name, seed): results[name, seed] for name in names for seed in seeds}
    registry = _registries(results, seeds)

    cost = {
        cell: {f"seed{k}": _cost(results[name, k], data) for k in seeds}
        for cell, name in cascade["cost_grid"].items()
    }
    cost[LLM_ONLY] = _llm_only_count(data, available)
    cost["no_counter"] = dict(sorted(results[cascade["main"], seeds[0]].no_counter.items()))
    log_section(logger, "cost", cost)

    _write(run_dir, data, predictions, results, registry, seeds)
    metrics = {
        "period": cfg["gate_baselines"]["period"],
        "dataset": cfg["dataset"]["name"],
        "seeds": seeds,
        "main": cascade["main"],
        "selection": data.counts,
        "gate1": gate1,
        "max_lines": cfg["dataset"].get("max_lines"),
        "policies": {
            name: {f"seed{k}": _counts(results[name, k].decisions) for k in seeds} for name in names
        },
        "cost": cost,
    }
    if repeat is not None:
        metrics.update(llm_run_index=llm_run_index, repeat_run=repeat_name)
    path = run_dir / METRICS_FILE
    path.write_text(json.dumps(_nan_to_none(metrics), indent=1, allow_nan=False), encoding="utf-8")
    log_section(logger, "outputs", {"run_dir": run_dir, "metrics": path})
