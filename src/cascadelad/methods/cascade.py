"""The two-gate cascade replayed over one period in start-time order (spec 3.5).

`replay` handles one window at a time: route it (step 2), then the registry state decides it,
or gate 2 does (verdict, cache, registry update: steps 5-8), or gate 1 does (scores without
ALLOWED events, threshold, filter, verdict: steps 3-5). A verdict is read when its window is
reached and changes the routing of later windows only (D-12a4). Verdicts are given, never
requested. No I/O, and nothing here reads a label.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cascadelad.evaluation.thresholds import Decision, apply_threshold
from cascadelad.verifiers.judgements import Judgement, cited_keys
from cascadelad.verifiers.new_templates import TemplateKey
from cascadelad.verifiers.registry import RegistryPolicy, State, TemplateRegistry

ON_MISSING_GATE1 = ("keep_flag", "error")
SETTLED_FLAGGING = (State.FLAGGED, State.ESCALATED)
DECISION_COLUMNS = [
    "group_id",
    "pred",
    "route",
    "decided_by",
    "verdict",
    "judged_by",
    "own_verdict_differs",
    "deciding_keys",
    "n_deleted",
    "emptied",
    "gate1_score",
]


@dataclass(frozen=True)
class PeriodWindows:
    """The windows of one period, one entry per window, in chronological order."""

    group_ids: list[str]
    timestamps: np.ndarray
    first_line: np.ndarray
    event_ids: list[np.ndarray]
    keys: list[list[TemplateKey | None]]  # one per line; None for a known line
    digests: list[bytes]  # identifies n(S)
    in_train: np.ndarray  # n(S) equals that of a train window

    def __post_init__(self) -> None:
        n = len(self.group_ids)
        for name in ("timestamps", "first_line", "event_ids", "keys", "digests", "in_train"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has {len(getattr(self, name))} entries for {n} windows")
        if len(set(self.group_ids)) != n:
            raise ValueError("duplicate group_id")
        for group_id, keys, events in zip(self.group_ids, self.keys, self.event_ids, strict=True):
            if len(keys) != len(events):
                raise ValueError(f"window {group_id}: {len(keys)} keys for {len(events)} events")
        times, lines = np.asarray(self.timestamps), np.asarray(self.first_line)
        if (times[1:] < times[:-1]).any():
            raise ValueError("timestamps must not decrease")
        if (lines[1:] <= lines[:-1]).any():
            raise ValueError("first_line must increase strictly")


@dataclass(frozen=True)
class CascadePolicy:
    registry: RegistryPolicy | None  # None: no registry
    cache: bool


class Gate1:
    """Detector score and flag of a window without its ALLOWED events (steps 3 and 4)."""

    def __init__(
        self,
        score_fn: Callable[[pd.DataFrame], np.ndarray],
        windows: PeriodWindows,
        stored_scores: np.ndarray,
        decision: Decision,
    ) -> None:
        if len(stored_scores) != len(windows.group_ids):
            raise ValueError(
                f"{len(stored_scores)} stored scores for {len(windows.group_ids)} windows"
            )
        self.score_fn = score_fn
        self.windows = windows
        self.stored_scores = np.asarray(stored_scores, dtype=float)
        self.decision = decision
        self._rescored: dict[tuple[int, bytes], float] = {}

    def score(self, i: int, deleted: np.ndarray) -> float:
        """s(S) of window `i`; the detector runs only if some but not all events are deleted."""
        if not deleted.any():
            return float(self.stored_scores[i])
        if deleted.all():
            return 0.0
        memo = (i, deleted.tobytes())
        if memo not in self._rescored:
            frame = pd.DataFrame(
                {
                    "group_id": [self.windows.group_ids[i]],
                    "event_ids": [np.asarray(self.windows.event_ids[i])[~deleted]],
                    "timestamp": [self.windows.timestamps[i]],
                }
            )
            self._rescored[memo] = float(self.score_fn(frame)[0])
        return self._rescored[memo]

    def flags(self, i: int, deleted: np.ndarray) -> tuple[float, bool]:
        """(score, flagged). A window left empty is never flagged (D-c442)."""
        score = self.score(i, deleted)
        if deleted.any() and deleted.all():
            return score, False
        flag = apply_threshold([score], self.decision.tau, inclusive=self.decision.inclusive)
        return score, bool(flag[0])


def allowed_events(keys: Sequence[TemplateKey | None], registry: TemplateRegistry) -> np.ndarray:
    """True on the lines gate 1 deletes: ALLOWED ids, never widened templates (D-d13b)."""
    return np.asarray(
        [k is not None and k[1] is None and registry.state(k) is State.ALLOWED for k in keys],
        dtype=bool,
    )


def route(new: frozenset[TemplateKey], registry: TemplateRegistry | None) -> str:
    """Step 2 (D-8083): "registry", "gate2" or "gate1" from the states of N(S)."""
    if registry is None:
        return "gate2" if new else "gate1"
    if any(registry.state(key) in SETTLED_FLAGGING for key in new):
        return "registry"
    return "gate2" if registry.open_keys(new) else "gate1"


@dataclass(frozen=True)
class ReplayResult:
    decisions: pd.DataFrame  # one row per window
    registry: TemplateRegistry | None
    judged: list[str]  # one window id per verifier call, in order
    unanswered: list[str]  # gate-1 calls the cascade needs but has no verdict for
    no_counter: dict[str, int]  # why a fresh gate-2 verdict raised no counter


@dataclass
class _State:
    """What one replay has learned so far."""

    registry: TemplateRegistry | None
    # value: (position of the verdict among all calls, judgement)
    gate2_cache: dict[object, tuple[int, Judgement]] = field(default_factory=dict)
    gate1_cache: dict[bytes, Judgement] = field(default_factory=dict)
    judged: list[str] = field(default_factory=list)
    unanswered: list[str] = field(default_factory=list)
    unanswered_digests: set[bytes] = field(default_factory=set)
    no_counter: Counter = field(default_factory=Counter)


def replay(
    windows: PeriodWindows,
    judgements: Mapping[str, Judgement],
    gate1: Gate1,
    policy: CascadePolicy,
    on_missing_gate1: str,
) -> ReplayResult:
    """Decide every window in order, starting from an empty registry and empty caches."""
    if on_missing_gate1 not in ON_MISSING_GATE1:
        raise ValueError(
            f"on_missing_gate1 must be one of {ON_MISSING_GATE1}, got {on_missing_gate1!r}"
        )
    registry = None if policy.registry is None else TemplateRegistry(policy.registry)
    state = _State(registry)
    rows = []
    for i, window_id in enumerate(windows.group_ids):
        # first-appearance order keeps the registry rows deterministic
        ordered = list(dict.fromkeys(k for k in windows.keys[i] if k is not None))
        new = frozenset(ordered)
        if registry is not None:
            registry.observe(ordered, window_id)
        target = route(new, registry)
        if target == "registry":
            row = _registry_step(new, state)
        elif target == "gate2":
            row = _gate2_step(i, new, windows, judgements, policy, state)
        else:
            row = _gate1_step(i, new, windows, judgements, gate1, policy, on_missing_gate1, state)
        rows.append({"group_id": window_id, "route": target, **row})
    return ReplayResult(
        decisions=_decision_frame(rows),
        registry=registry,
        judged=state.judged,
        unanswered=state.unanswered,
        no_counter=dict(state.no_counter),
    )


def _registry_step(new: frozenset[TemplateKey], state: _State) -> dict:
    """Step 2: a FLAGGED or ESCALATED template flags the window; no verdict is read."""
    deciding = [k for k in new if state.registry.state(k) in SETTLED_FLAGGING]
    return _row(1, "state", deciding=deciding)


def _gate2_step(
    i: int,
    new: frozenset[TemplateKey],
    windows: PeriodWindows,
    judgements: Mapping[str, Judgement],
    policy: CascadePolicy,
    state: _State,
) -> dict:
    """Steps 5-8 at gate 2: cached or fresh verdict, registry update, decision."""
    window_id, digest = windows.group_ids[i], windows.digests[i]
    registry = state.registry
    # the templates open BEFORE this verdict key both the cache lookup and the store
    open_keys = frozenset() if registry is None else registry.open_keys(new)
    cache_keys = [digest] if registry is None else [(key, digest) for key in open_keys]

    hits = [state.gate2_cache[k] for k in cache_keys if k in state.gate2_cache]
    fresh = not hits
    if fresh:
        judgement = _own_verdict(window_id, judgements)
        order = len(state.judged)
        state.judged.append(window_id)
        if registry is not None:
            registry.count_call(open_keys)
    else:
        order, judgement = min(hits, key=lambda entry: entry[0])  # judged first (D-4e6e)

    if registry is not None:
        cited = cited_keys(judgement, windows.keys[i])
        reason = registry.update(new, digest, judgement.verdict, cited, window_id)
        if fresh and reason is not None:
            state.no_counter[reason] += 1
    if policy.cache and judgement.verdict is not None:
        for key in cache_keys:
            state.gate2_cache.setdefault(key, (order, judgement))
    return _verdict_row(window_id, judgement, fresh, judgements)


def _gate1_step(
    i: int,
    new: frozenset[TemplateKey],
    windows: PeriodWindows,
    judgements: Mapping[str, Judgement],
    gate1: Gate1,
    policy: CascadePolicy,
    on_missing_gate1: str,
    state: _State,
) -> dict:
    """Steps 3-5 and 8 at gate 1. A gate-1 verdict never updates the registry (D-f17c)."""
    window_id, digest = windows.group_ids[i], windows.digests[i]
    if state.registry is None:
        deleted = np.zeros(len(windows.keys[i]), dtype=bool)
    else:
        deleted = allowed_events(windows.keys[i], state.registry)
    score, flagged = gate1.flags(i, deleted)
    n_deleted = int(deleted.sum())
    scored = {
        "deciding": new,  # non-empty here only when every new template is ALLOWED
        "n_deleted": n_deleted,
        "emptied": n_deleted > 0 and bool(deleted.all()),
        "gate1_score": score,
    }
    if not flagged:
        return _row(0, "below_threshold", **scored)
    if windows.in_train[i]:
        return _row(0, "filter", **scored)

    judgement = state.gate1_cache.get(digest)
    fresh = judgement is None
    if fresh:
        if window_id not in judgements and on_missing_gate1 == "keep_flag":
            if not (policy.cache and digest in state.unanswered_digests):
                state.unanswered.append(window_id)
                state.unanswered_digests.add(digest)
            return _row(1, "unverified", **scored)
        judgement = _own_verdict(window_id, judgements)
        state.judged.append(window_id)
        if policy.cache and judgement.verdict is not None:
            state.gate1_cache[digest] = judgement
    return _verdict_row(window_id, judgement, fresh, judgements, **scored)


def _own_verdict(window_id: str, judgements: Mapping[str, Judgement]) -> Judgement:
    if window_id not in judgements:
        raise ValueError(f"window {window_id}: no verdict to decide it with")
    return judgements[window_id]


def _extras(
    deciding: Sequence[TemplateKey] = (),
    n_deleted: int = 0,
    emptied: bool = False,
    gate1_score: float = np.nan,
) -> dict:
    ordered = sorted(deciding, key=lambda k: (k[0], k[1] is not None, k[1] or ""))
    return {
        "deciding_keys": json.dumps([list(k) for k in ordered]),
        "n_deleted": n_deleted,
        "emptied": emptied,
        "gate1_score": gate1_score,
    }


def _row(pred: int, decided_by: str, **extras) -> dict:
    """A decision made without a verdict."""
    return {
        "pred": pred,
        "decided_by": decided_by,
        "verdict": None,
        "judged_by": None,
        "own_verdict_differs": False,
        **_extras(**extras),
    }


def _verdict_row(
    window_id: str,
    judgement: Judgement,
    fresh: bool,
    judgements: Mapping[str, Judgement],
    **extras,
) -> dict:
    """Step 8: normal clears the window; anything else, a format error included, flags it."""
    own = judgements.get(window_id)
    return {
        "pred": int(judgement.flagged),
        "decided_by": "llm" if fresh else "cache",
        "verdict": judgement.verdict,
        "judged_by": judgement.window_id,
        "own_verdict_differs": not fresh and own is not None and own.verdict != judgement.verdict,
        **_extras(**extras),
    }


def _decision_frame(rows: list[dict]) -> pd.DataFrame:
    dtypes = {
        "pred": "int8",
        "own_verdict_differs": bool,
        "n_deleted": "int64",
        "emptied": bool,
        "gate1_score": float,
    }
    # object dtype keeps None for "no verdict"
    return pd.DataFrame(
        {
            name: pd.Series([r[name] for r in rows], dtype=dtypes.get(name, object))
            for name in DECISION_COLUMNS
        }
    )
