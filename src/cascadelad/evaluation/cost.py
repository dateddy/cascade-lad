"""Wall-clock timers (`infer_ms_per_window` in metrics.json) and LLM call and token counts.

The LLM figures are those of spec 4.2 Cost (D-3500, D-d589): calls and tokens first, then latency.
"""

import time
from collections.abc import Sequence
from typing import Protocol

import numpy as np

PER_WINDOWS = 1000


class Timer:
    """Context manager measuring wall-clock time in milliseconds into `elapsed_ms`."""

    elapsed_ms: float = float("nan")

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def ms_per_item(elapsed_ms: float, n_items: int) -> float:
    """Average milliseconds per item (e.g. per window)."""
    if n_items <= 0:
        raise ValueError(f"n_items must be positive, got {n_items}")
    return elapsed_ms / n_items


class LLMUsage(Protocol):
    """Usage of one answered window; `verifiers.judgements.Judgement` satisfies it."""

    @property
    def calls(self) -> int: ...

    @property
    def prompt_tokens(self) -> int: ...

    @property
    def completion_tokens(self) -> int: ...

    @property
    def latency_ms(self) -> float: ...


def llm_cost(
    judged: Sequence[LLMUsage],
    *,
    n_windows: int,
    n_lines: int,
    verified_lines: int,
    n_unanswered: int = 0,
) -> dict[str, float | int | bool | None]:
    """LLM cost of one system over a period of `n_windows` windows and `n_lines` log lines.

    `calls` counts windows sent; format reminders are counted apart, their tokens are included.
    An unanswered window is a call whose tokens are unknown, so `tokens_complete` is then False.
    `verified_lines` are the log lines of the answered windows.
    """
    if n_windows <= 0 or n_lines <= 0:
        raise ValueError(f"n_windows and n_lines must be positive, got {n_windows}, {n_lines}")
    calls = len(judged) + n_unanswered
    prompt_tokens = sum(j.prompt_tokens for j in judged)
    completion_tokens = sum(j.completion_tokens for j in judged)
    median = p95 = None
    if judged:
        median, p95 = (float(v) for v in np.percentile([j.latency_ms for j in judged], [50, 95]))
    return {
        "calls": calls,
        "answered": len(judged),
        "unanswered": n_unanswered,
        "reminder_calls": sum(j.calls - 1 for j in judged),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_complete": n_unanswered == 0,
        "calls_per_1000_windows": calls * PER_WINDOWS / n_windows,
        "prompt_tokens_per_1000_windows": prompt_tokens * PER_WINDOWS / n_windows,
        "completion_tokens_per_1000_windows": completion_tokens * PER_WINDOWS / n_windows,
        "prompt_tokens_per_verified_line": (
            prompt_tokens / verified_lines if judged and verified_lines else None
        ),
        "prompt_tokens_per_period_line": prompt_tokens / n_lines,
        "latency_ms_median": median,
        "latency_ms_p95": p95,
    }
