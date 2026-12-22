"""Verdict parsing with one format retry (S8-3, D-6591)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Verdict:
    """Result of one verifier decision."""

    verdict: str
    reason: str
    evidence_lines: list[int]
    format_error: bool
    attempts: int
    raw_outputs: list[str]


def parse_verdict(text: str, labels: Sequence[str]) -> dict[str, Any] | None:
    """Parse strict JSON output; None when it is not in the required format."""
    try:
        obj = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    verdict = obj.get("verdict")
    if not isinstance(verdict, str) or verdict not in labels:
        return None
    reason = obj.get("reason")
    lines = obj.get("evidence_lines")
    return {
        "verdict": verdict,
        "reason": reason if isinstance(reason, str) else "",
        "evidence_lines": [x for x in lines if isinstance(x, int) and not isinstance(x, bool)]
        if isinstance(lines, list)
        else [],
    }


def decide(
    call: Callable[[list[dict[str, str]]], str],
    messages: Sequence[Mapping[str, str]],
    cfg: Mapping[str, Any],
) -> Verdict:
    """Call the verifier; retry with a format reminder, then fall back (D-6591).

    Exceptions raised by `call` propagate: a transport error is not a format error.
    """
    base = [dict(m) for m in messages]
    labels = cfg["labels"]
    texts: list[str] = []
    msgs = list(base)
    for attempt in range(1, 1 + int(cfg["retries"]) + 1):
        text = call(msgs)
        texts.append(text)
        parsed = parse_verdict(text, labels)
        if parsed is not None:
            return Verdict(
                verdict=parsed["verdict"],
                reason=parsed["reason"],
                evidence_lines=parsed["evidence_lines"],
                format_error=False,
                attempts=attempt,
                raw_outputs=texts,
            )
        msgs = base + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": cfg["format_reminder"]},
        ]
    return Verdict(
        verdict=cfg["on_format_error"],
        reason="",
        evidence_lines=[],
        format_error=True,
        attempts=len(texts),
        raw_outputs=texts,
    )
