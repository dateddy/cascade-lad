"""Verdict records as cited lines of a window (spec 3.5 steps 5-7, D-bc51). No label is read.

`evidence_lines` of a record are 1-based prompt line numbers after consecutive identical lines were
collapsed. Two windows with the same n(S) may collapse differently, so citations are kept as 0-based
line offsets inside the window, which always align.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from cascadelad.verifiers.new_templates import TemplateKey
from cascadelad.verifiers.prompt import build_messages, render_line_pos

LABEL_NORMAL = "normal"


@dataclass(frozen=True)
class Judgement:
    window_id: str
    verdict: str | None  # None exactly for a format error
    cited: tuple[tuple[int, ...], ...]  # one group of offsets per cited prompt line, cited order
    line_groups: tuple[tuple[int, ...], ...]  # offsets of every prompt line, in prompt order
    calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    @property
    def flagged(self) -> bool:
        """An uncertain window, and one with a format error, is flagged (D-f18d)."""
        return self.verdict != LABEL_NORMAL


def _judgement(
    record: Mapping, line_pos: Sequence[int], content: pd.Series, prompt_cfg: Mapping
) -> Judgement:
    """The judgement of one record, after proving that it answered this window's prompt."""
    window_id = record["id"]
    if bool(record["format_error"]) != (record["verdict"] is None):
        raise ValueError(f"window {window_id}: format_error and verdict disagree")
    rendered = render_line_pos(line_pos, content, prompt_cfg)
    chars = sum(len(m["content"]) for m in build_messages(rendered, prompt_cfg))
    if chars != record["prompt_chars"]:
        raise ValueError(
            f"window {window_id}: prompt has {chars} characters, record says "
            f"{record['prompt_chars']}; content or prompt differs"
        )
    groups = tuple(tuple(offsets) for offsets in rendered.line_map)
    numbers = record["evidence_lines"]
    bad = [n for n in numbers if not 1 <= n <= len(groups)]
    if bad:
        raise ValueError(f"window {window_id}: cited lines outside 1..{len(groups)}: {bad[:3]}")
    return Judgement(
        window_id=window_id,
        verdict=record["verdict"],
        cited=tuple(groups[n - 1] for n in numbers),
        line_groups=groups,
        calls=int(record["calls"]),
        prompt_tokens=int(record["prompt_tokens"]),
        completion_tokens=int(record["completion_tokens"]),
        latency_ms=float(record["latency_ms"]),
    )


def load_judgements(
    records: Sequence[Mapping], windows: pd.DataFrame, content: pd.Series, prompt_cfg: Mapping
) -> dict[str, Judgement]:
    """Judgements by window id from verdicts.jsonl records.

    `windows` has `group_id` and `line_pos`; records may come in any order and need not cover
    every window.
    """
    if windows["group_id"].duplicated().any():
        raise ValueError("duplicate group_id in windows")
    positions = dict(zip(windows["group_id"], windows["line_pos"], strict=True))
    judged: dict[str, Judgement] = {}
    for record in records:
        window_id = record["id"]
        if window_id in judged:
            raise ValueError(f"duplicate record for window {window_id}")
        if window_id not in positions:
            raise ValueError(f"record for unknown window {window_id}")
        judged[window_id] = _judgement(record, positions[window_id], content, prompt_cfg)
    return judged


def _check_keys(j: Judgement, keys: Sequence[TemplateKey | None]) -> None:
    n_lines = sum(len(group) for group in j.line_groups)
    if len(keys) != n_lines:
        raise ValueError(f"window {j.window_id}: {len(keys)} keys for {n_lines} lines")


def cited_keys(j: Judgement, keys: Sequence[TemplateKey | None]) -> frozenset[TemplateKey]:
    """New templates on the cited lines; `keys` may be of another window with the same n(S)."""
    _check_keys(j, keys)
    return frozenset(keys[o] for group in j.cited for o in group if keys[o] is not None)


def new_line_groups(j: Judgement, keys: Sequence[TemplateKey | None]) -> list[tuple[int, ...]]:
    """Prompt lines with at least one new-template line, in prompt order (D-8f35)."""
    _check_keys(j, keys)
    return [group for group in j.line_groups if any(keys[o] is not None for o in group)]
