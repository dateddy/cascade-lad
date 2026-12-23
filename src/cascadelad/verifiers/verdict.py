"""Verdict parsing with one format retry (S8-3, D-f18d).

Three outcomes stay apart: an error raised by the client is not a verdict and propagates; an answer
that is still malformed after the reminder gives ``verdict=None`` with ``format_error=True``; and
"uncertain" is always the LLM's own answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

LABEL_ANOMALOUS = "anomalous"
FINISH_REASON_CUT = "length"  # the answer hit max_tokens


class Reply(Protocol):
    """What `decide` reads from an answer; `client.LLMResponse` satisfies it."""

    @property
    def text(self) -> str: ...

    @property
    def finish_reason(self) -> str | None: ...


@dataclass(frozen=True)
class Verdict:
    """Result of one verifier decision; `verdict` is None exactly when `format_error` is True."""

    verdict: str | None
    reason: str
    evidence_lines: list[int]
    evidence_dropped: int  # cited line numbers outside the window
    evidence_missing: bool  # "anomalous" without any cited line; accepted, counted for the report
    evidence_over_limit: bool  # more than cfg["max_evidence_lines"] cited; accepted and kept whole
    format_error: bool
    attempts: int
    raw_outputs: list[str]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_verdict(text: str, labels: Sequence[str]) -> dict[str, Any] | None:
    """Parse strict JSON output; None when a field is missing or has the wrong type."""
    try:
        obj = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    reason, lines, verdict = (obj.get(k) for k in ("reason", "evidence_lines", "verdict"))
    if not isinstance(reason, str) or not reason.strip():
        return None
    if not isinstance(lines, list) or not all(_is_int(x) for x in lines):
        return None
    if not isinstance(verdict, str) or verdict not in labels:
        return None
    return {"verdict": verdict, "reason": reason, "evidence_lines": lines}


def decide(
    call: Callable[[list[dict[str, str]]], Reply],
    messages: Sequence[Mapping[str, str]],
    cfg: Mapping[str, Any],
    n_lines: int,
) -> Verdict:
    """Call the verifier; on a malformed or cut answer retry with a format reminder (D-f18d).

    `n_lines` is the number of numbered lines in the prompt (``len(rendered.line_map)``). Cited
    lines outside 1..n_lines are dropped and counted; they are not a format error. Neither is an
    "anomalous" verdict without evidence or a list over the limit: both flags describe the list
    as the LLM wrote it, before lines are dropped, and the order of the list is kept.
    Exceptions raised by `call` propagate: a transport error is not a format error.
    """
    base = [dict(m) for m in messages]
    texts: list[str] = []
    msgs = list(base)
    for attempt in range(1, 1 + int(cfg["retries"]) + 1):
        reply = call(msgs)
        texts.append(reply.text)
        cut = reply.finish_reason == FINISH_REASON_CUT
        parsed = None if cut else parse_verdict(reply.text, cfg["labels"])
        if parsed is not None:
            cited = parsed["evidence_lines"]
            kept = [x for x in cited if 1 <= x <= n_lines]
            return Verdict(
                verdict=parsed["verdict"],
                reason=parsed["reason"],
                evidence_lines=kept,
                evidence_dropped=len(cited) - len(kept),
                evidence_missing=parsed["verdict"] == LABEL_ANOMALOUS and not cited,
                evidence_over_limit=len(cited) > int(cfg["max_evidence_lines"]),
                format_error=False,
                attempts=attempt,
                raw_outputs=texts,
            )
        # A blank answer leaves no assistant turn: some providers reject one without content.
        answer = [{"role": "assistant", "content": reply.text}] if reply.text.strip() else []
        msgs = base + answer + [{"role": "user", "content": cfg["format_reminder"]}]
    return Verdict(
        verdict=None,
        reason="",
        evidence_lines=[],
        evidence_dropped=0,
        evidence_missing=False,
        evidence_over_limit=False,
        format_error=True,
        attempts=len(texts),
        raw_outputs=texts,
    )
