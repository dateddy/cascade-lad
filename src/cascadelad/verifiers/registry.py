"""The template registry (S9-1, spec 3.5 steps 1 and 7). Nothing here reads a label.

One row per new template, keyed by `TemplateKey`, so a widened template and a new id stay apart
(D-d13b). A counter rises at most once per normalized window (D-b2fe, D-3d01), an anomalous
verdict counts only for the cited templates (D-b2fe), a format error counts for none (D-f18d),
and a settled template is never re-checked (D-12a4). No I/O.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

from cascadelad.verifiers.new_templates import TemplateKey

VERDICTS = ("normal", "anomalous", "uncertain")


class State(str, Enum):
    NEW = "NEW"
    PENDING = "PENDING"
    ALLOWED = "ALLOWED"
    FLAGGED = "FLAGGED"
    ESCALATED = "ESCALATED"


OPEN_STATES = (State.NEW, State.PENDING)


@dataclass(frozen=True)
class RegistryPolicy:
    """K, A and U of spec 3.5 step 7; `cited_only=False` is the all-open-templates policy."""

    k: int
    a: int
    u: int
    cited_only: bool

    def __post_init__(self) -> None:
        for name in ("k", "a", "u"):
            if getattr(self, name) < 1:
                raise ValueError(f"registry limit {name} must be >= 1, got {getattr(self, name)}")


@dataclass
class TemplateRow:
    state: State
    normal: int
    anomalous: int
    uncertain: int
    first_seen: str
    last_seen: str
    settled_at: str | None  # window whose verdict settled the template
    n_verified: int
    counted: set[bytes] = field(default_factory=set)  # windows that raised any of the counters


class TemplateRegistry:
    """Rows of every new template seen so far; empty at construction."""

    def __init__(self, policy: RegistryPolicy) -> None:
        self.policy = policy
        self.rows: dict[TemplateKey, TemplateRow] = {}

    def observe(self, keys: Iterable[TemplateKey], window_id: str) -> None:
        """Enter unseen templates as NEW and record when each was last seen."""
        for key in keys:
            if key in self.rows:
                self.rows[key].last_seen = window_id
            else:
                self.rows[key] = TemplateRow(
                    state=State.NEW,
                    normal=0,
                    anomalous=0,
                    uncertain=0,
                    first_seen=window_id,
                    last_seen=window_id,
                    settled_at=None,
                    n_verified=0,
                )

    def state(self, key: TemplateKey) -> State:
        row = self.rows.get(key)
        return State.NEW if row is None else row.state

    def open_keys(self, keys: Iterable[TemplateKey]) -> frozenset[TemplateKey]:
        """The templates still waiting for a decision: NEW or PENDING."""
        return frozenset(key for key in keys if self.state(key) in OPEN_STATES)

    def count_call(self, keys: Iterable[TemplateKey]) -> None:
        """Count one verifier call for every template of the verified window."""
        for key in self._observed(keys):
            self.rows[key].n_verified += 1

    def update(
        self,
        keys: Iterable[TemplateKey],
        digest: bytes,
        verdict: str | None,
        cited: frozenset[TemplateKey],
        window_id: str,
    ) -> str | None:
        """Apply one gate-2 verdict to the open templates of a window (spec 3.5 step 7).

        `digest` identifies the normalized window and `verdict` is None on a format error.
        Returns None when at least one counter rose, otherwise the reason: "format_error",
        "no_cited_open_template" or "already_counted".
        """
        if verdict is not None and verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {verdict!r}, expected one of {VERDICTS} or None")
        open_keys = self.open_keys(self._observed(keys))
        if not open_keys:
            raise ValueError(f"window {window_id}: no open template, it must not be verified")
        if verdict is None:
            return "format_error"
        eligible = open_keys
        if verdict == "anomalous" and self.policy.cited_only:
            eligible = open_keys & cited
        if not eligible:
            return "no_cited_open_template"

        rose = False
        for key in eligible:
            row = self.rows[key]
            if digest in row.counted:
                continue
            row.counted.add(digest)
            self._raise_counter(row, verdict, window_id)
            rose = True
        return None if rose else "already_counted"

    def _observed(self, keys: Iterable[TemplateKey]) -> frozenset[TemplateKey]:
        keys = frozenset(keys)
        unknown = keys - self.rows.keys()
        if unknown:
            raise KeyError(f"templates never observed: {sorted(unknown, key=repr)}")
        return keys

    def _raise_counter(self, row: TemplateRow, verdict: str, window_id: str) -> None:
        if verdict == "normal":
            row.normal += 1
            count, limit, settled = row.normal, self.policy.k, State.ALLOWED
        elif verdict == "anomalous":
            row.anomalous += 1
            count, limit, settled = row.anomalous, self.policy.a, State.FLAGGED
        else:
            row.uncertain += 1
            count, limit, settled = row.uncertain, self.policy.u, State.ESCALATED
        if count >= limit:
            row.state = settled
            row.settled_at = window_id
        else:
            row.state = State.PENDING
