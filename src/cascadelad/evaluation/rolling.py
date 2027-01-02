"""Rolling folds for gate 2, which trains nothing (spec v0.4, 4.1).

The first `limit` windows are cut into consecutive parts. The leading parts are history only; each
later part is scored with the normal windows before it as the known ones.
"""

from __future__ import annotations

import numpy as np

Span = tuple[int, int]  # [start, end) in window numbers


def folds(n_windows: int, n_parts: int, n_history: int) -> list[Span]:
    """Scored spans in time order. Parts have equal size; the last one takes the remainder."""
    if not 1 <= n_history < n_parts:
        raise ValueError(f"need 1 <= n_history < n_parts, got {n_history} and {n_parts}")
    size = n_windows // n_parts
    if size < 1:
        raise ValueError(f"{n_windows} windows are too few for {n_parts} parts")
    starts = [size * i for i in range(n_history, n_parts)]
    return list(zip(starts, [*starts[1:], n_windows], strict=True))


def known_windows(window_labels: np.ndarray, start: int, drop_anomalies: bool = True) -> np.ndarray:
    """Numbers of the normal windows before `start`: the only labels a fold may use.

    `drop_anomalies=False` (assumption A2') gives every window before `start` and reads no label.
    """
    if not drop_anomalies:
        return np.arange(start)
    return np.flatnonzero(np.asarray(window_labels[:start]) == 0)
