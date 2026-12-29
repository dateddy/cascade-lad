"""Join cascade replays with the labels of their period and report them (S9-7, S9-8, spec 4.2).

The only place where labels meet the cascade. The replays ran without labels; here every check of
periods, policies, seeds and window ids happens before the label file is opened. Detection rows
and stage-2 views come from `score_row` and `flagged_view`, paired differences from
`evaluation.metrics`; intervals resample calendar days (D-76fa).

Two periods, two rules for the labels:

- validation: the labels of D_val+ (invariant 5(c), D-dd63), one replay with every detector seed;
- test: the labels of the test split, opened once (invariant 5(b), D-c84d), one replay for each
  replicate, detector seed s with LLM run s + 1 (D-205e), or every seed with LLM run 1 when
  `cascade_eval.one_llm_run` is set (D-2dfb). It also scores the baselines of the minimum bar and
  judges the hypotheses (`evaluation.replicates`).
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from cascadelad.data.prepare import processed_key
from cascadelad.evaluation.metrics import calendar_days, paired_bootstrap_diff
from cascadelad.evaluation.pilot import join_labels, largest_groups
from cascadelad.evaluation.replicates import (
    HypothesisThresholds,
    judge_h1,
    judge_h2,
    judge_h4,
    minimum_bar,
    run_agreement,
)
from cascadelad.evaluation.report import NA, format_ci_table, format_table
from cascadelad.methods.gate_baselines import flagged_view, format_flagged_table, score_row
from cascadelad.utils.run import log_section
from cascadelad.verifiers.new_templates import TemplateKey
from cascadelad.verifiers.registry import State

VALIDATION, TEST = "validation", "test"
LABEL_SPLITS = {VALIDATION: "val", TEST: "test"}  # val.parquet of D_val+, test.parquet
SPLIT_NAMES = {VALIDATION: "validation (D_val+)", TEST: "test"}
METRICS_FILE = "metrics.json"
DETAILS_FILE = "details.json"
ROUTING_ONLY = "routing_only"
KEYWORD = "keyword"
CONTROLS = (ROUTING_ONLY, KEYWORD)
LLM_ONLY = "llm_only"  # LLM run 1, compared with every replicate (spec 4.4)
DETECTOR_ONLY = "detector_only"
ALWAYS_ANOMALY = "always_anomaly"
UNSEEN_SEQUENCE = "unseen_sequence"
BASELINES = (DETECTOR_ONLY, ALWAYS_ANOMALY, UNSEEN_SEQUENCE)  # test only (spec 4.6)
SEEDLESS = (KEYWORD, LLM_ONLY, ALWAYS_ANOMALY, UNSEEN_SEQUENCE)  # one detection row
MAIN_COST = "registry_cache"  # cost cell of the main policy
SUMMARY_KEYS = ("precision", "recall", "f1", "fp", "fn")  # of the main policy, for the run index
SENSITIVITY = "sensitivity: uncertain as normal"
VERDICT_NAMES = ("normal", "anomalous", "uncertain", "none")  # none: format error
SETTLED = (State.ALLOWED, State.FLAGGED, State.ESCALATED)
DETECTION_KEYS = (
    "tp", "fp", "fn", "tn", "precision", "recall", "f1", "specificity", "mcc", "flag_rate",
)  # fmt: skip
INTERVAL_KEYS = ("f1", "f1_ci_low", "f1_ci_high")
J_KEYS = ("j", "j_ci_low", "j_ci_high")
_N_EXAMPLES = 3  # ids quoted in an error message


@dataclass(frozen=True)
class Replay:
    """The files of one replay run; none of them holds a label."""

    metrics: dict
    windows: pd.DataFrame
    decisions: pd.DataFrame
    calls: pd.DataFrame
    registry: pd.DataFrame
    template_lines: pd.DataFrame
    judgements: list[dict]


@dataclass(frozen=True)
class Checked:
    """The replay after all checks, every per-window item in the order of `ids`."""

    ids: list[str]
    days: np.ndarray
    new: np.ndarray  # bool: N(S) is not empty
    keys: list[dict[int, TemplateKey]]  # offset -> new template
    routing: dict[int, np.ndarray]
    decisions: dict[tuple[str, int], pd.DataFrame]
    answered: dict[tuple[str, int], np.ndarray]  # positions of the answered calls
    n_unanswered: dict[tuple[str, int], int]
    judgements: dict[str, dict]
    registry: dict[str, dict[TemplateKey, State]]


@dataclass(frozen=True)
class Labels:
    window: np.ndarray
    line: list[np.ndarray]


# ---- checks, all before any label is read ---------------------------------------------------


def _check_config(cfg: Mapping) -> None:
    """Which labels this run may read; refused before any file is opened."""
    period, ce = cfg["gate_baselines"]["period"], cfg["cascade_eval"]
    drop_val = cfg["split"]["drop_val_anomalies"]
    if (period, drop_val) not in ((VALIDATION, False), (TEST, True)):
        raise ValueError(
            "labels may be read for the validation period with its anomalous windows (invariant "
            f"5(c), D-dd63: gate_baselines.period={VALIDATION}, split.drop_val_anomalies=false) "
            f"or for the test split (invariant 5(b): period={TEST}, drop_val_anomalies=true), "
            f"got period={period!r}, drop_val_anomalies={drop_val!r}"
        )
    if cfg["gate_baselines"]["ci_unit"] != "day":
        raise ValueError("cascade evaluation resamples calendar days: need ci_unit=day (D-76fa)")
    if period == VALIDATION:
        if ce["replay_run"] == "???":
            raise ValueError("set cascade_eval.replay_run on the command line")
        return
    seeds, runs = cfg["gate_baselines"]["seeds"], ce.get("replay_runs")
    if not isinstance(runs, list) or len(runs) != len(seeds) or len(set(runs)) != len(runs):
        raise ValueError(
            f"the test split is evaluated once, over every replicate (D-c84d): "
            f"cascade_eval.replay_runs needs one run for each seed of {list(seeds)}, got {runs!r}"
        )
    if not ce.get("hypotheses"):
        raise ValueError("the test split needs cascade_eval.hypotheses (D-7c42)")
    HypothesisThresholds(**ce["hypotheses"])  # a bad threshold stops here, not after the labels
    unpaired = [n for n in (KEYWORD, *ce["minimum_bar"]) if n not in ce["paired_against"]]
    if unpaired:
        raise ValueError(f"H1 and the minimum bar need {unpaired} in cascade_eval.paired_against")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_replay(replay_dir: Path) -> Replay:
    return Replay(
        metrics=json.loads((replay_dir / METRICS_FILE).read_text(encoding="utf-8")),
        windows=pd.read_parquet(replay_dir / "windows.parquet"),
        decisions=pd.read_parquet(replay_dir / "decisions.parquet"),
        calls=pd.read_parquet(replay_dir / "calls.parquet"),
        registry=pd.read_parquet(replay_dir / "registry.parquet"),
        template_lines=pd.read_parquet(replay_dir / "template_lines.parquet"),
        judgements=_read_jsonl(replay_dir / "judgements.jsonl"),
    )


def _examples(ids) -> str:
    return ", ".join(sorted(map(str, ids))[:_N_EXAMPLES])


def _check_names(cfg: Mapping, metrics: Mapping, seeds: Sequence[int]) -> None:
    """Period, dataset, seeds and policy names of the replay run."""
    ce, period = cfg["cascade_eval"], cfg["gate_baselines"]["period"]
    # not policies of every replay; _check_replicates looks for LLM-only
    others = CONTROLS if period == VALIDATION else (*CONTROLS, *BASELINES, LLM_ONLY)
    for key, expected in (("period", period), ("dataset", cfg["dataset"]["name"])):
        if metrics.get(key) != expected:
            raise ValueError(f"replay run has {key}={metrics.get(key)!r}, expected {expected!r}")
    if list(metrics["seeds"]) != list(seeds):
        raise ValueError(f"replay run has seeds {metrics['seeds']}, expected {seeds}")
    policies = metrics["policies"]
    wanted = {
        "main": [metrics["main"]],
        "cascade_eval.paired_against": [n for n in ce["paired_against"] if n not in others],
        "cascade_eval.confirmation_pair": list(ce["confirmation_pair"]),
    }
    for source, names in wanted.items():
        missing = [n for n in names if n not in policies]
        if missing:
            raise ValueError(f"{source}: policies {missing} are not in the replay run")
    for name, per_seed in policies.items():
        missing = [k for k in seeds if f"seed{k}" not in per_seed]
        if missing:
            raise ValueError(f"replay run: policy {name} has no seeds {missing}")


def _aligned(frame: pd.DataFrame, ids: Sequence[str], what: str) -> pd.DataFrame:
    """`frame` in the order of `ids`, one row per id."""
    got = frame["group_id"]
    missing, extra = set(ids) - set(got), set(got) - set(ids)
    if missing or extra or got.duplicated().any():
        raise ValueError(
            f"{what}: window ids differ from windows.parquet ({len(missing)} missing, "
            f"{len(extra)} extra, {int(got.duplicated().sum())} duplicated; "
            f"e.g. {_examples(missing | extra)})"
        )
    return frame.set_index("group_id").loc[list(ids)].reset_index()


def _template_key(drain_id, text) -> TemplateKey:
    return (str(drain_id), None if pd.isna(text) else str(text))


def _check_replay(cfg: Mapping, replay: Replay, seeds: Sequence[int]) -> Checked:
    """All consistency checks between the files of one replay. Reads no label."""
    _check_names(cfg, replay.metrics, seeds)
    seeds, policies = list(replay.metrics["seeds"]), list(replay.metrics["policies"])
    windows = replay.windows
    ids = windows["group_id"].tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("windows.parquet: duplicate group_id")
    if not windows["timestamp"].is_monotonic_increasing:
        raise ValueError("windows.parquet is not in chronological order")
    position = {window_id: i for i, window_id in enumerate(ids)}
    pairs = [(name, seed) for name in policies for seed in seeds]

    found = set(zip(replay.decisions["policy"], replay.decisions["seed"], strict=True))
    if found != set(pairs):
        raise ValueError(
            f"decisions: policy x seed pairs differ from metrics.json, "
            f"missing {sorted(set(pairs) - found)}, extra {sorted(found - set(pairs))}"
        )
    extra = set(zip(replay.calls["policy"], replay.calls["seed"], strict=True)) - set(pairs)
    if extra:
        raise ValueError(f"calls: unknown policy x seed {sorted(extra)}")

    judgements = {record["id"]: record for record in replay.judgements}
    if len(judgements) != len(replay.judgements) or set(judgements) - set(ids):
        raise ValueError("judgements.jsonl: duplicate or unknown window ids")

    decisions, answered, n_unanswered = {}, {}, {}
    by_pair = dict(tuple(replay.decisions.groupby(["policy", "seed"], sort=False)))
    for name, seed in pairs:
        what = f"{name} seed {seed}"
        frame = _aligned(by_pair[(name, seed)], ids, f"decisions of {what}")
        calls = replay.calls[(replay.calls["policy"] == name) & (replay.calls["seed"] == seed)]
        ok = calls["answered"].astype(bool)
        called, unmet = calls.loc[ok, "group_id"], calls.loc[~ok, "group_id"]
        llm = set(frame.loc[frame["decided_by"] == "llm", "group_id"])
        unverified = set(frame.loc[frame["decided_by"] == "unverified", "group_id"])
        if calls["group_id"].duplicated().any() or set(called) != llm:
            raise ValueError(
                f"calls of {what}: answered ids differ from the windows decided by llm "
                f"(e.g. {_examples(set(called) ^ llm)})"
            )
        if set(unmet) - unverified:
            raise ValueError(f"calls of {what}: unanswered ids that are not unverified windows")
        if llm - set(judgements):
            raise ValueError(
                f"calls of {what}: no judgement for {_examples(llm - set(judgements))}"
            )
        decisions[(name, seed)] = frame
        answered[(name, seed)] = np.asarray([position[g] for g in called], dtype=np.int64)
        n_unanswered[(name, seed)] = len(unmet)

    keys: list[dict[int, TemplateKey]] = [{} for _ in ids]
    lines = replay.template_lines
    for window_id, offset, drain_id, text in zip(
        lines["group_id"], lines["offset"], lines["drain_id"], lines["text"], strict=True
    ):
        if window_id not in position:
            raise ValueError(f"template_lines: unknown window {window_id}")
        keys[position[window_id]][int(offset)] = _template_key(drain_id, text)
    new = windows["n_new"].to_numpy() > 0
    if not np.array_equal(new, np.asarray([bool(k) for k in keys])):
        raise ValueError("windows.n_new and template_lines disagree on new-template windows")

    routing = {}
    for seed in seeds:
        routing[seed] = windows[f"routing_only_seed{seed}"].to_numpy()
        if not (routing[seed][new] == 1).all():
            raise ValueError(f"routing_only_seed{seed} does not flag every new-template window")

    registry: dict[str, dict[TemplateKey, State]] = {name: {} for name in policies}
    rows = replay.registry
    if set(rows["policy"]) - set(policies):
        raise ValueError("registry.parquet: unknown policy")
    for name, drain_id, text, state in zip(
        rows["policy"], rows["drain_id"], rows["text"], rows["state"], strict=True
    ):
        registry[name][_template_key(drain_id, text)] = State(state)
    for (name, seed), frame in decisions.items():
        unknown = {k for cell in frame["deciding_keys"] for k in _deciding(cell)} - set(
            registry[name]
        )
        if unknown:
            raise ValueError(f"{name} seed {seed}: deciding keys not in the registry: {unknown}")

    return Checked(
        ids=ids,
        days=calendar_days(windows["timestamp"].to_numpy()),
        new=new,
        keys=keys,
        routing=routing,
        decisions=decisions,
        answered=answered,
        n_unanswered=n_unanswered,
        judgements=judgements,
        registry=registry,
    )


def _shared_windows(replay: Replay) -> pd.DataFrame:
    """The columns of windows.parquet that do not depend on the detector seed."""
    windows = replay.windows
    return windows[[c for c in windows.columns if not c.startswith(f"{ROUTING_ONLY}_seed")]]


def _check_replicates(
    replays: Sequence[Replay], seeds: Sequence[int], one_llm_run: bool = False
) -> None:
    """The replays are the replicates of one experiment (D-205e). Reads no label.

    With `one_llm_run` every seed replays the verdicts of LLM run 1 (D-2dfb).
    """
    first = replays[0]
    own = [n for n in first.metrics["policies"] if n != LLM_ONLY]
    for seed, r in zip(seeds, replays, strict=True):
        index = r.metrics.get("llm_run_index", 1)
        wanted = 1 if one_llm_run else seed + 1
        if index != wanted:
            raise ValueError(f"the replay of seed {seed} used LLM run {index}, not {wanted}")
        policies = list(r.metrics["policies"])
        if (LLM_ONLY in policies) != (index == 1):
            raise ValueError(f"{LLM_ONLY} belongs to the replay of LLM run 1 only, got {policies}")
        if [n for n in policies if n != LLM_ONLY] != own:
            raise ValueError(f"the replay of seed {seed} has other policies: {policies}")
        if r.metrics["main"] != first.metrics["main"]:
            raise ValueError(f"the replay of seed {seed} has main {r.metrics['main']!r}")
        same = _shared_windows(r).equals(_shared_windows(first))
        if not same or not r.template_lines.equals(first.template_lines):
            raise ValueError(f"the replay of seed {seed} has other windows or new templates")
        if one_llm_run:
            if r.judgements != first.judgements:
                raise ValueError(f"the replay of seed {seed} has other verdicts of LLM run 1")
            if not _llm_only_pred(r).equals(_llm_only_pred(first)):
                raise ValueError(f"the replay of seed {seed} has another {LLM_ONLY}")


def _llm_only_pred(replay: Replay) -> pd.Series:
    rows = replay.decisions[replay.decisions["policy"] == LLM_ONLY]
    return rows.set_index("group_id")["pred"].sort_index()


def _check_costs(parts: Sequence[tuple[Replay, Checked]]) -> None:
    """The costs H2 compares: the main policy's own calls, and every token known."""
    for r, data in parts:
        for seed in data.routing:
            key = (r.metrics["main"], seed)
            cell = r.metrics["cost"][MAIN_COST][f"seed{seed}"]
            if cell["calls"] != len(data.answered[key]) + data.n_unanswered[key]:
                raise ValueError(f"seed {seed}: cost.{MAIN_COST} does not count the calls of {key}")
            if not cell["tokens_complete"]:
                raise ValueError(f"seed {seed}: cost.{MAIN_COST} lacks the tokens of some calls")
    if not parts[0][0].metrics["cost"][LLM_ONLY]["available"]:
        raise ValueError(f"cost.{LLM_ONLY} of LLM run 1 has no tokens")


def _read_baselines(
    cfg: Mapping, ids: Sequence[str], seeds: Sequence[int]
) -> dict[str, dict[int, np.ndarray]]:
    """Stored predictions of the baselines of spec 4.6 that no replay holds. Reads no label."""
    ce, ids = cfg["cascade_eval"], list(ids)
    path = Path(cfg["paths"]["runs_dir"]) / ce["baseline_run"] / "predictions.parquet"
    columns = {seed: f"{DETECTOR_ONLY}_seed{seed}" for seed in seeds}
    stored = pd.read_parquet(path, columns=["group_id", *columns.values()])
    if stored["group_id"].tolist() != ids:
        raise ValueError(f"{path}: window ids differ from the replay")
    out = {
        DETECTOR_ONLY: {seed: stored[name].to_numpy() for seed, name in columns.items()},
        ALWAYS_ANOMALY: {seed: np.ones(len(ids), dtype=np.int8) for seed in seeds},
        UNSEEN_SEQUENCE: {},
    }
    column = f"pred_{UNSEEN_SEQUENCE}"
    for seed in seeds:
        path = Path(ce["source_run"].format(seed=seed)) / "scores.parquet"
        scores = pd.read_parquet(path, columns=["split", "group_id", column])
        scores = scores[scores["split"] == TEST]
        if scores["group_id"].tolist() != ids:
            raise ValueError(f"{path}: window ids differ from the replay")
        out[UNSEEN_SEQUENCE][seed] = scores[column].to_numpy()
    if any((p != out[UNSEEN_SEQUENCE][seeds[0]]).any() for p in out[UNSEEN_SEQUENCE].values()):
        raise ValueError(f"{UNSEEN_SEQUENCE} differs between seeds, but it has none")
    return out


def _deciding(cell: str) -> list[TemplateKey]:
    return [(str(drain_id), text) for drain_id, text in json.loads(cell)]


# ---- labels ---------------------------------------------------------------------------------


def _read_labels(label_path: Path, ids: Sequence[str]) -> Labels:
    """The only read of a label column, after every check."""
    frame = pd.read_parquet(label_path, columns=["group_id", "label", "line_labels"])
    window = join_labels(ids, ids, frame[["group_id", "label"]])
    lines = frame.set_index("group_id")["line_labels"].loc[list(ids)]
    return Labels(window=window, line=[np.asarray(v, dtype=np.int64) for v in lines])


# ---- per policy and seed --------------------------------------------------------------------


def _ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


def _key_list(keys) -> list[list]:
    """Templates as [[drain_id, text or None], ...], (id, None) before (id, text)."""
    ordered = sorted(keys, key=lambda k: (k[0], k[1] is not None, k[1] or ""))
    return [list(k) for k in ordered]


def _views(cfg: Mapping, data: Checked, y, pred, seed: int, timestamps) -> dict:
    """Both stage-2 views: on the windows routing-only flags, and on the new-template ones."""
    return {
        "flagged": flagged_view(cfg, y, pred, data.routing[seed], timestamps),
        "new_template": flagged_view(cfg, y, pred, data.new.astype(np.int8), timestamps),
    }


def _stage1(data: Checked, frame: pd.DataFrame, widened_only: np.ndarray, counts: Mapping) -> dict:
    """Routing shares and the realized gate-1 flag rate; the replay's own counts are copied."""
    route = frame["route"].to_numpy()
    gate1 = route == "gate1"
    flagged = gate1 & (frame["decided_by"].to_numpy() != "below_threshold")
    n = len(route)
    out = dict(counts)
    out.update(
        n_windows=n,
        n_gate1=int(gate1.sum()),
        n_gate1_flagged=int(flagged.sum()),
        gate1_flag_rate=_ratio(int(flagged.sum()), int(gate1.sum())),
        n_gate2=int((route == "gate2").sum()),
        gate2_share=_ratio(int((route == "gate2").sum()), n),
        n_registry=int((route == "registry").sum()),
        registry_share=_ratio(int((route == "registry").sum()), n),
        n_gate2_widened_only=int(((route == "gate2") & widened_only).sum()),
    )
    return out


def _verdicts(data: Checked, called: np.ndarray, y: np.ndarray) -> tuple[dict, int]:
    """Shares and anomaly rates of the verdicts this policy called."""
    names = np.asarray([data.judgements[data.ids[i]]["verdict"] or "none" for i in called])
    unknown = sorted(set(names.tolist()) - set(VERDICT_NAMES))
    if unknown:
        raise ValueError(f"unknown verdicts {unknown}, expected {VERDICT_NAMES}")
    shares = {}
    for name in VERDICT_NAMES:
        positions = called[names == name]
        shares[name] = {
            "count": len(positions),
            "share": _ratio(len(positions), len(called)),
            "n_anomalous": int(y[positions].sum()),
            "anomaly_rate": _ratio(int(y[positions].sum()), len(positions)),
        }
    return shares, shares["none"]["count"]


def _explainer(
    citations: Sequence[Sequence[Sequence[int]]],
    lines: Sequence[np.ndarray],
    anomalous_window: Sequence[int],
    hit_k: Sequence[int],
) -> dict:
    """Evidence precision and Hit@k of one explainer, one entry of `citations` per window.

    A citation is a group of offsets (one prompt line), anomalous when any of them is.
    """
    precisions, hits, n_uncited = [], {k: 0 for k in hit_k}, 0
    for groups, labels, anomalous in zip(citations, lines, anomalous_window, strict=True):
        marks = [bool(labels[list(group)].any()) for group in groups]
        if marks:
            precisions.append(sum(marks) / len(marks))
        else:
            n_uncited += 1
        if anomalous:
            for k in hit_k:
                hits[k] += any(marks[:k])
    n_tp = int(sum(anomalous_window))
    return {
        "n_anomalous_verdicts": len(citations),
        "n_without_citation": n_uncited,
        "evidence_precision": float(np.mean(precisions)) if precisions else float("nan"),
        "n_true_positives": n_tp,
        **{f"hit_at_{k}": _ratio(hits[k], n_tp) for k in hit_k},
    }


def _explanation(data: Checked, called: np.ndarray, labels: Labels, hit_k) -> dict:
    """The LLM's citations next to the trivial explainer, on the same windows (D-8f35)."""
    positions = [i for i in called if data.judgements[data.ids[i]]["verdict"] == "anomalous"]
    lines = [labels.line[i] for i in positions]
    anomalous = [int(labels.window[i]) for i in positions]
    return {
        name: _explainer(
            [data.judgements[data.ids[i]][field] for i in positions], lines, anomalous, hit_k
        )
        for name, field in (("llm", "cited"), ("trivial", "new_lines"))
    }


def _damage(
    data: Checked, frame: pd.DataFrame, y: np.ndarray, states: Mapping[TemplateKey, State]
) -> dict:
    """Windows a settled state decided wrongly, with no call (spec 4.2).

    A window with several deciding templates counts once in the totals, once in each state among
    them and once for each template.
    """
    by = frame["decided_by"].to_numpy()
    false_alarm = (by == "state") & (y == 0)
    skipped = np.isin(by, ("below_threshold", "filter"))
    missed = (frame["route"].to_numpy() == "gate1") & skipped & data.new & (y == 1)
    by_state = {s.value: {"false_alarms": 0, "missed": 0} for s in SETTLED}
    by_template: dict[TemplateKey, dict] = {}
    for kind, mask in (("false_alarms", false_alarm), ("missed", missed)):
        for i in np.flatnonzero(mask):
            keys = _deciding(frame["deciding_keys"].iloc[i])
            for state in {states[k] for k in keys}:
                by_state[state.value][kind] += 1
            for key in keys:
                row = by_template.setdefault(key, {"false_alarms": 0, "missed": 0})
                row[kind] += 1
    return {
        "false_alarms": int(false_alarm.sum()),
        "missed": int(missed.sum()),
        "by_state": by_state,
        "by_template": [
            {"drain_id": k[0], "text": k[1], "state": states[k].value, **by_template[k]}
            for k in map(tuple, _key_list(by_template))
        ],
    }


def _sensitivity(cfg, data: Checked, frame: pd.DataFrame, y, timestamps) -> dict:
    """The row where a window an uncertain verdict decided is read as normal (D-6591)."""
    flip = (frame["verdict"] == "uncertain") & frame["decided_by"].isin(("llm", "cache"))
    pred = np.where(flip.to_numpy(), 0, frame["pred"].to_numpy())
    return {"n_flipped": int(flip.sum()), **score_row(cfg, y, pred, None, timestamps)}


def _systems(cfg: Mapping, replay: Replay, data: Checked, labels: Labels) -> dict:
    """{system: {"seed<k>": everything about it}} for every policy and both controls."""
    y, timestamps = labels.window, replay.windows["timestamp"].to_numpy()
    widened_only = replay.windows["widened_only"].to_numpy().astype(bool)
    hit_k = cfg["cascade_eval"]["hit_k"]
    out: dict = {}
    for (name, seed), frame in data.decisions.items():
        pred = frame["pred"].to_numpy()
        called = data.answered[(name, seed)]
        verdicts, n_format = _verdicts(data, called, y)
        out.setdefault(name, {})[f"seed{seed}"] = {
            "detection": score_row(cfg, y, pred, None, timestamps),
            **_views(cfg, data, y, pred, seed, timestamps),
            "stage1": _stage1(
                data, frame, widened_only, replay.metrics["policies"][name][f"seed{seed}"]
            ),
            "n_calls_answered": len(called),
            "n_calls_unanswered": data.n_unanswered[(name, seed)],
            "verdicts": verdicts,
            "n_format_errors": n_format,
            "format_error_rate": _ratio(n_format, len(called)),
            "explanation": _explanation(data, called, labels, hit_k),
            "damage": _damage(data, frame, y, data.registry[name]),
            "sensitivity": _sensitivity(cfg, data, frame, y, timestamps),
        }
    keyword = replay.windows[KEYWORD].to_numpy()
    keyword_row = score_row(cfg, y, keyword, None, timestamps)
    for name in CONTROLS:
        out[name] = {}
        for seed, routed in data.routing.items():
            pred = routed if name == ROUTING_ONLY else keyword
            row = keyword_row
            if name == ROUTING_ONLY:
                row = score_row(cfg, y, pred, None, timestamps)
            out[name][f"seed{seed}"] = {
                "detection": row,
                **_views(cfg, data, y, pred, seed, timestamps),
            }
    return out


def _merged_systems(
    cfg: Mapping,
    parts: Sequence[tuple[Replay, Checked]],
    labels: Labels,
    baselines: Mapping[str, Mapping[int, np.ndarray]],
) -> dict:
    """`_systems` of every replay, joined by seed, and the systems that no replay repeats.

    LLM-only stands at every seed with the same predictions, as the keyword rule does: only its
    view on the routing-only windows depends on the seed.
    """
    y, out = labels.window, {}
    for replay, data in parts:
        for name, per_seed in _systems(cfg, replay, data, labels).items():
            out.setdefault(name, {}).update(per_seed)
    timestamps = parts[0][0].windows["timestamp"].to_numpy()
    if not baselines:
        return out
    seed_1, data_1 = next(iter(parts[0][1].routing)), parts[0][1]  # the replicate of LLM run 1
    llm_only = data_1.decisions[(LLM_ONLY, seed_1)]["pred"].to_numpy()
    for _, data in parts:
        for seed in data.routing:
            views = _views(cfg, data, y, llm_only, seed, timestamps)
            out[LLM_ONLY][f"seed{seed}"] = {**out[LLM_ONLY][f"seed{seed_1}"], **views}
            for name, preds in baselines.items():
                out.setdefault(name, {})[f"seed{seed}"] = {
                    "detection": score_row(cfg, y, preds[seed], None, timestamps),
                    **_views(cfg, data, y, preds[seed], seed, timestamps),
                }
    return out


# ---- registry, groups, pairs ----------------------------------------------------------------


def _registry_summary(data: Checked, states: Mapping[TemplateKey, State], labels: Labels) -> dict:
    """Templates per final state and the wrong ones (spec 4.2, evaluation only)."""
    in_window: dict[TemplateKey, bool] = {}  # some window containing the template is anomalous
    own_line: dict[TemplateKey, bool] = {}  # some line of the template itself is anomalous
    for i, lines in enumerate(data.keys):
        for offset, key in lines.items():
            in_window[key] = in_window.get(key, False) or bool(labels.window[i])
            own_line[key] = own_line.get(key, False) or bool(labels.line[i][offset])

    def listed(keys) -> list[dict]:
        return [{"drain_id": k[0], "text": k[1]} for k in map(tuple, _key_list(keys))]

    allowed = [k for k, s in states.items() if s is State.ALLOWED]
    flagged = [k for k, s in states.items() if s is State.FLAGGED]
    wrong_allowed = [k for k in allowed if in_window.get(k, False)]
    wrong_flagged = [k for k in flagged if not own_line.get(k, False)]
    return {
        "states": {s.value: sum(v is s for v in states.values()) for s in State},
        "wrong_allowed": {
            "count": len(wrong_allowed),
            "n_allowed": len(allowed),
            "n_own_line_anomalous": sum(own_line.get(k, False) for k in wrong_allowed),
            "templates": listed(wrong_allowed),
        },
        "wrong_flagged": {
            "count": len(wrong_flagged),
            "n_flagged": len(flagged),
            "templates": listed(wrong_flagged),
        },
    }


def _leave_one_group_out(
    cfg: Mapping, data: Checked, preds: Mapping, y: np.ndarray, timestamps: np.ndarray
) -> list[dict]:
    """Period F1 and J of each compared system with one of the largest N(S) groups removed.

    `preds` maps system -> {seed: predictions}. The groups are chosen without labels.
    """
    positions_new = np.flatnonzero(data.new)
    groups = largest_groups(
        [frozenset(data.keys[i].values()) for i in positions_new], cfg["cascade_eval"]["top_groups"]
    )
    rows = []
    for key, members in groups:
        removed = positions_new[members]
        keep = np.ones(y.size, dtype=bool)
        keep[removed] = False
        systems: dict = {}
        for name, per_seed in preds.items():
            systems[name] = {}
            for seed, pred in per_seed.items():
                row = dict.fromkeys((*INTERVAL_KEYS, *J_KEYS), float("nan"))
                if keep.any():
                    full = score_row(cfg, y[keep], pred[keep], None, timestamps[keep])
                    view = flagged_view(
                        cfg, y[keep], pred[keep], data.routing[seed][keep], timestamps[keep]
                    )
                    row = {k: full[k] for k in INTERVAL_KEYS} | {k: view[k] for k in J_KEYS}
                systems[name][f"seed{seed}"] = row
        rows.append(
            {
                "new_templates": _key_list(key),
                "n_removed": int(removed.size),
                "n_anomalous_removed": int(y[removed].sum()),
                "n_normal_removed": int(removed.size - y[removed].sum()),
                "systems": systems,
            }
        )
    return rows


def _paired(cfg: Mapping, y, preds_a: Mapping, preds_b: Mapping, metric: str, days) -> dict:
    """metric(a) - metric(b) per seed, both on the same resampled days, and the mean difference."""
    boot = cfg["evaluation"]["bootstrap"]
    out = {}
    for seed, a in preds_a.items():
        diff, low, high = paired_bootstrap_diff(
            y, a, preds_b[seed], metric, boot["n_resamples"], boot["seed"], boot["ci_level"],
            None, days,
        )  # fmt: skip
        out[f"seed{seed}"] = {"diff": diff, "ci_low": low, "ci_high": high}
    return {"diff": float(np.mean([v["diff"] for v in out.values()])), **out}


# ---- replicates -----------------------------------------------------------------------------


def _merged_cost(replays: Sequence[Replay], seeds: Sequence[int]) -> dict:
    """The cost cells of every replay joined by seed; LLM-only from the replay of LLM run 1."""
    out: dict = {}
    for seed, r in zip(seeds, replays, strict=True):
        for cell, value in r.metrics["cost"].items():
            if cell == "no_counter":
                out.setdefault(cell, {})[f"seed{seed}"] = value
            elif cell != LLM_ONLY:
                out.setdefault(cell, {}).update(value)
    out[LLM_ONLY] = replays[0].metrics["cost"][LLM_ONLY]
    return out


def _policy_costs(parts: Sequence[tuple[Replay, Checked]]) -> dict:
    """{policy: {"seed<k>": calls and input tokens}}; tokens are None when a call lacks them."""
    out: dict = {}
    for _, data in parts:
        for (name, seed), positions in data.answered.items():
            tokens = [data.judgements[data.ids[i]].get("prompt_tokens") for i in positions]
            unmet = data.n_unanswered[(name, seed)]
            known = not unmet and None not in tokens
            out.setdefault(name, {})[f"seed{seed}"] = {
                "calls": len(positions) + unmet,
                "prompt_tokens": sum(tokens) if known else None,
            }
    return out


def _judge(
    cfg: Mapping, seeds, main: str, systems: Mapping, paired_f1, paired_j, cost: Mapping
) -> tuple[dict, dict]:
    """(hypotheses, minimum bar) from numbers already computed; the rules are in `replicates`."""
    ce = cfg["cascade_eval"]
    t = HypothesisThresholds(**ce["hypotheses"])
    runs = [systems[main][f"seed{k}"] for k in seeds]
    main_cost = [cost[MAIN_COST][f"seed{k}"] for k in seeds]
    llm_only = cost[LLM_ONLY]
    hypotheses = {
        "H1": judge_h1(
            [r["flagged"]["spec_flag"] for r in runs],
            [r["flagged"]["rec_flag"] for r in runs],
            paired_f1[f"vs_{KEYWORD}"],
            t,
        ),
        "H2": judge_h2(
            [r["detection"]["f1"] for r in runs],
            systems[LLM_ONLY][f"seed{seeds[0]}"]["detection"]["f1"],
            main_cost,
            {"calls": llm_only["calls"], "prompt_tokens": llm_only["tokens"]["prompt_tokens"]},
            t,
        ),
        "H4": judge_h4(paired_j["_vs_".join(ce["confirmation_pair"])], t),
    }
    return hypotheses, minimum_bar({n: paired_f1[f"vs_{n}"] for n in ce["minimum_bar"]})


def _agreement_of(parts: Sequence[tuple[Replay, Checked]]) -> dict:
    """Agreement of the LLM runs on the new-template windows, in the order of the runs."""
    return run_agreement(
        [
            {
                g: data.judgements[g]["verdict"]
                for g, new in zip(data.ids, data.new, strict=True)
                if new
            }
            for _, data in parts
        ]
    )


def _verdict_table(results: Mapping[str, Mapping], decimals: int) -> str:
    """One row for each part of each rule: value, threshold, lower bounds, outcome."""
    rows = [
        [
            name, part, p["value"], p["threshold"],
            ", ".join(_cell(low, decimals) for low in p.get("ci_lows", {}).values()) or NA,
            "yes" if p["passed"] else "no",
            "PASS" if result["passed"] else "FAIL",
        ]
        for name, result in results.items()
        for part, p in result["parts"].items()
    ]  # fmt: skip
    header = ["rule", "part", "value", "threshold", "CI lows", "part met", "rule outcome"]
    return _table(header, rows, decimals)


# ---- output ---------------------------------------------------------------------------------


def _mean(values: Sequence):
    """Mean over seeds, key by key; undefined in one seed makes the mean undefined."""
    first = values[0]
    if isinstance(first, Mapping):
        return {key: _mean([v[key] for v in values]) for key in first}
    if isinstance(first, (int, float, np.number)) and not isinstance(first, bool):
        return float(np.mean(values))
    return first


def _clean(value):
    """NaN as None and numpy scalars as Python ones, for JSON."""
    if isinstance(value, Mapping):
        return {key: _clean(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _compact(per_seed: Mapping) -> dict:
    """The three-seed mean of one system, without the per-template lists."""
    seeds = list(per_seed.values())
    out = {
        "detection": _mean([{k: s["detection"][k] for k in DETECTION_KEYS} for s in seeds]),
        "flagged": _mean([s["flagged"] for s in seeds]),
        "new_template": _mean([s["new_template"] for s in seeds]),
    }
    if "stage1" in seeds[0]:
        for key in ("stage1", "verdicts", "format_error_rate", "explanation"):
            out[key] = _mean([s[key] for s in seeds])
        out["sensitivity"] = _mean(
            [{k: s["sensitivity"][k] for k in ("n_flipped", *DETECTION_KEYS)} for s in seeds]
        )
    return out


def _cell(value, decimals: int) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return NA
    return f"{value:.{decimals}f}" if isinstance(value, float) else str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence], decimals: int) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = (_cell(c, decimals).replace("|", "\\|").replace("\n", " ") for c in row)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _detection_tables(cfg: Mapping, systems: Mapping, seeds: Sequence[int]) -> tuple[str, str]:
    ev = cfg["evaluation"]
    rows = {}
    for name, per_seed in systems.items():
        runs = [per_seed[f"seed{k}"]["detection"] for k in seeds]
        rows[name] = runs[:1] if name in SEEDLESS else runs
    for name, per_seed in systems.items():
        if name not in CONTROLS + BASELINES:
            runs = [per_seed[f"seed{k}"]["sensitivity"] for k in seeds]
            rows[f"{name} ({SENSITIVITY})"] = runs[:1] if name in SEEDLESS else runs
    common = {
        "dataset": cfg["dataset"]["name"],
        "split": SPLIT_NAMES[cfg["gate_baselines"]["period"]],
        "seeds": seeds,
    }
    main = format_table(
        rows,
        **common,
        threshold="replayed cascade",
        decimals=ev["decimals"],
        ddof=ev["std_ddof"],
    )
    cis = format_ci_table(
        rows, **common, ci_level=ev["bootstrap"]["ci_level"], decimals=ev["decimals"]
    )
    return main, cis


def _log_tables(
    logger: logging.Logger, cfg: Mapping, details: Mapping, seeds, registries: Mapping
) -> None:
    decimals = cfg["evaluation"]["decimals"]
    hit_k = cfg["cascade_eval"]["hit_k"]
    systems = details["systems"]
    policies = [n for n in systems if n not in CONTROLS + BASELINES]
    runs = [(n, k, systems[n][f"seed{k}"]) for n in policies for k in seeds]
    detection, cis = _detection_tables(cfg, systems, seeds)
    tables = [("detection", detection), ("confidence intervals", cis)]

    views, new_views = (
        {
            name: {f"seed{k}": {"flagged": per_seed[f"seed{k}"][view]} for k in seeds}
            for name, per_seed in systems.items()
        }
        for view in ("flagged", "new_template")
    )
    tables.append(("stage 2, routing-only flags", format_flagged_table(views, seeds, decimals)))
    body = format_flagged_table(new_views, seeds, decimals).split("\n", 1)[1]
    tables.append(("stage 2, new-template windows", "new-template windows only\n" + body))

    stage1 = [
        ("gate1", "n_gate1"), ("gate1 flagged", "n_gate1_flagged"),
        ("flag rate", "gate1_flag_rate"), ("gate2", "n_gate2"), ("gate2 share", "gate2_share"),
        ("registry", "n_registry"), ("registry share", "registry_share"),
        ("widened only", "n_gate2_widened_only"), ("shortened", "n_shortened"),
        ("emptied", "n_emptied"),
    ]  # fmt: skip
    tables.append(
        (
            "stage 1",
            _table(
                ["system", "seed", *(title for title, _ in stage1)],
                [[n, k, *(s["stage1"][key] for _, key in stage1)] for n, k, s in runs],
                decimals,
            ),
        )
    )
    tables.append(
        (
            "verdicts called",
            _table(
                ["system", "seed", "verdict", "count", "share", "anomalous", "anomaly rate"],
                [
                    [n, k, name, v["count"], v["share"], v["n_anomalous"], v["anomaly_rate"]]
                    for n, k, s in runs
                    for name, v in s["verdicts"].items()
                ],
                decimals,
            ),
        )
    )
    tables.append(
        (
            "calls",
            _table(
                ["system", "seed", "answered", "unanswered", "format errors", "rate"],
                [
                    [
                        n,
                        k,
                        s["n_calls_answered"],
                        s["n_calls_unanswered"],
                        s["n_format_errors"],
                        s["format_error_rate"],
                    ]  # fmt: skip
                    for n, k, s in runs
                ],
                decimals,
            ),
        )
    )
    tables.append(
        (
            "registry",
            _table(
                [
                    "policy",
                    *(s.value for s in State),
                    "wrong allowed",
                    "allowed",
                    "own line anomalous",
                    "wrong flagged",
                    "flagged",
                ],  # fmt: skip
                [
                    [
                        name,
                        *(r["states"][s.value] for s in State),
                        r["wrong_allowed"]["count"],
                        r["wrong_allowed"]["n_allowed"],
                        r["wrong_allowed"]["n_own_line_anomalous"],
                        r["wrong_flagged"]["count"],
                        r["wrong_flagged"]["n_flagged"],
                    ]
                    for name, r in registries.items()
                ],
                decimals,
            ),
        )
    )
    tables.append(
        (
            "damage of settled states",
            _table(
                ["system", "seed", "false alarms", "missed",
                 *(f"{s.value} {kind}" for s in SETTLED for kind in ("false alarms", "missed"))],
                [
                    [n, k, s["damage"]["false_alarms"], s["damage"]["missed"],
                     *(s["damage"]["by_state"][st.value][kind]
                       for st in SETTLED for kind in ("false_alarms", "missed"))]
                    for n, k, s in runs
                ],
                decimals,
            ),
        )
    )  # fmt: skip
    main = details["main"]
    tables.append(
        (
            f"damage by template ({main})",
            _table(
                ["seed", "template", "text", "state", "false alarms", "missed"],
                [
                    [k, t["drain_id"], t["text"], t["state"], t["false_alarms"], t["missed"]]
                    for k in seeds
                    for t in systems[main][f"seed{k}"]["damage"]["by_template"]
                ],
                decimals,
            ),
        )
    )
    tables.append(
        (
            "explanation",
            _table(
                ["system", "seed", "explainer", "anomalous verdicts", "no citation",
                 "evidence precision", "true positives",
                 *(f"Hit@{k}" for k in hit_k)],  # fmt: skip
                [
                    [n, k, who, e["n_anomalous_verdicts"], e["n_without_citation"],
                     e["evidence_precision"], e["n_true_positives"],
                     *(e[f"hit_at_{h}"] for h in hit_k)]
                    for n, k, s in runs
                    for who, e in s["explanation"].items()
                ],
                decimals,
            ),
        )
    )  # fmt: skip
    tables.append(
        (
            "leave one group out",
            _table(
                ["N(S) left out", "removed", "anomalous", "normal", "system", "seed",
                 "F1", "F1 low", "F1 high", "J", "J low", "J high"],  # fmt: skip
                [
                    [json.dumps(row["new_templates"], ensure_ascii=False), row["n_removed"],
                     row["n_anomalous_removed"], row["n_normal_removed"], name, k,
                     *(row["systems"][name][f"seed{k}"][key]
                       for key in (*INTERVAL_KEYS, *J_KEYS))]
                    for row in details["leave_one_group_out"]
                    for name in row["systems"]
                    for k in seeds
                ],
                decimals,
            ),
        )
    )  # fmt: skip
    tables.append(
        (
            "paired differences (main minus other; J on new-template windows)",
            _table(
                ["metric", "comparison", "seed", "diff", "CI low", "CI high"],
                [
                    [metric, name, k, *(d[f"seed{k}"][x] for x in ("diff", "ci_low", "ci_high"))]
                    for metric, group in (("F1", "paired_f1"), ("J", "paired_j"))
                    for name, d in details[group].items()
                    for k in seeds
                ],
                decimals,
            ),
        )
    )
    if "hypotheses" in details:
        tables.append(("hypotheses", _verdict_table(details["hypotheses"], decimals)))
        bar = {"spec 4.6": details["minimum_bar"]}
        tables.append(("minimum bar (F1 of the main policy minus)", _verdict_table(bar, decimals)))
    logger.info("[eval]")
    for title, table in tables:
        logger.info("%s:\n%s", title, table)


# ---- the run --------------------------------------------------------------------------------


def run(cfg: Mapping, run_dir: Path, logger: logging.Logger) -> None:
    """Evaluate one replay (validation) or one per replicate (test); write metrics and details.

    The label file is read once, after every check of the replays and the stored baselines passed.
    """
    _check_config(cfg)
    ce, period = cfg["cascade_eval"], cfg["gate_baselines"]["period"]
    seeds, on_test = list(cfg["gate_baselines"]["seeds"]), period == TEST
    one_llm_run = on_test and bool(ce.get("one_llm_run", False))
    runs_dir = Path(cfg["paths"]["runs_dir"])
    names = list(ce["replay_runs"]) if on_test else [ce["replay_run"]]
    seeds_of = [[seed] for seed in seeds] if on_test else [seeds]
    replays = [_read_replay(runs_dir / name) for name in names]
    parts = [(r, _check_replay(cfg, r, own)) for r, own in zip(replays, seeds_of, strict=True)]
    first = parts[0][1]
    baselines: dict[str, dict[int, np.ndarray]] = {}
    if on_test:
        _check_replicates(replays, seeds, one_llm_run)
        _check_costs(parts)
        baselines = _read_baselines(cfg, first.ids, seeds)
    # the windows and their N(S) are the same in every replay; only the routing has a seed
    data = replace(first, routing={k: v for _, d in parts for k, v in d.routing.items()})

    label_path = (
        Path(cfg["paths"]["processed_dir"]) / processed_key(cfg) / f"{LABEL_SPLITS[period]}.parquet"
    )
    labels = _read_labels(label_path, data.ids)
    y, timestamps = labels.window, replays[0].windows["timestamp"].to_numpy()
    main = replays[0].metrics["main"]

    systems = _merged_systems(cfg, parts, labels, baselines)
    preds: dict[str, dict[int, np.ndarray]] = {}
    for _, d in parts:
        for (name, seed), frame in d.decisions.items():
            preds.setdefault(name, {})[seed] = frame["pred"].to_numpy()
    if on_test:
        preds[LLM_ONLY] = dict.fromkeys(seeds, preds[LLM_ONLY][seeds[0]])
    preds.update(baselines)
    preds[ROUTING_ONLY] = data.routing
    preds[KEYWORD] = dict.fromkeys(seeds, replays[0].windows[KEYWORD].to_numpy())
    compared = list(dict.fromkeys([main, *ce["paired_against"]]))
    paired_f1 = {
        f"vs_{other}": _paired(cfg, y, preds[main], preds[other], "f1", data.days)
        for other in ce["paired_against"]
    }
    pair = ce["confirmation_pair"]
    new_preds = [{k: p[data.new] for k, p in preds[name].items()} for name in pair]
    paired_j = {"_vs_".join(pair): _paired(cfg, y[data.new], *new_preds, "j", data.days[data.new])}

    summaries = [
        {name: _registry_summary(d, states, labels) for name, states in d.registry.items()}
        for _, d in parts
    ]
    registry, registries = summaries[0], summaries[0]
    main_registry = summaries[0][main]
    cost, inputs = replays[0].metrics["cost"], {"replay_run": names[0]}
    if on_test:
        by_seed = dict(zip(seeds, summaries, strict=True))
        policies = [n for n in summaries[0] if n != LLM_ONLY]
        registry = {n: {f"seed{k}": by_seed[k][n] for k in seeds} for n in policies}
        registries = {f"{n} seed {k}": by_seed[k][n] for n in policies for k in seeds}
        states = _mean([by_seed[k][main]["states"] for k in seeds])
        main_registry = {"mean_states": states, **registry[main]}
        cost = {**_merged_cost(replays, seeds), "policies": _policy_costs(parts)}
        inputs = {key: ce[key] for key in ("replay_runs", "baseline_run", "source_run")}
        inputs["one_llm_run"] = one_llm_run
    details = {
        "period": period,
        "main": main,
        "systems": systems,
        "registry": registry,
        "leave_one_group_out": _leave_one_group_out(
            cfg, data, {name: preds[name] for name in compared}, y, timestamps
        ),
        "paired_f1": paired_f1,
        "paired_j": paired_j,
    }
    damage = {
        f"seed{k}": systems[main][f"seed{k}"]["damage"] for k in seeds
    }  # by_template stays per seed: the templates may differ
    totals = [{k: d[k] for k in ("false_alarms", "missed", "by_state")} for d in damage.values()]
    block = {
        "n_windows": len(data.ids),
        "n_days": int(np.unique(data.days).size),
        "n_anomalous": int(y.sum()),
        "n_normal": int(y.size - y.sum()),
        "n_new_template": int(data.new.sum()),
        "systems": {name: _compact(per_seed) for name, per_seed in systems.items()},
        "paired_f1": paired_f1,
        "paired_j": paired_j,
        "registry": main_registry,
        "damage": {"mean": _mean(totals), **damage},
    }
    if on_test:
        hypotheses, bar = _judge(cfg, seeds, main, systems, paired_f1, paired_j, cost)
        judged = {"hypotheses": hypotheses, "minimum_bar": bar}
        if not one_llm_run:  # one run agrees with itself
            judged["agreement"] = _agreement_of(parts)
        details.update(judged)
        summary = {k: block["systems"][main]["detection"][k] for k in SUMMARY_KEYS}
        block = {**summary, **block, **judged}
    metrics = {
        "period": period,
        "dataset": cfg["dataset"]["name"],
        "main": main,
        "seeds": seeds,
        period: block,
        "cost": cost,
        "inputs": inputs,
    }

    paths = {}
    for name, content in ((METRICS_FILE, metrics), (DETAILS_FILE, details)):
        paths[name] = run_dir / name
        text = json.dumps(_clean(content), indent=1, ensure_ascii=False, allow_nan=False)
        paths[name].write_text(text, encoding="utf-8")
    log_section(
        logger,
        "data",
        {
            "replay run": ", ".join(str(runs_dir / name) for name in names),
            "labels": label_path,
            **{k: v for k, v in block.items() if k.startswith("n_")},
        },
    )
    _log_tables(logger, cfg, details, seeds, registries)
    log_section(logger, "outputs", paths)
