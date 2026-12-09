"""Dedup view of the test set (spec 5.3, D-8293).

Many HDFS test sessions have a template count vector that also occurs in train. The dedup view
keeps only the test windows whose count vector does not occur in any train window. It reads
event ids only, never labels, and changes neither splits nor thresholds.
"""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np


def _count_key(event_ids: Iterable[int]) -> tuple[tuple[int, int], ...]:
    """Order-free identity of a window: its sorted (template id, count) pairs."""
    return tuple(sorted(Counter(int(e) for e in event_ids).items()))


def unseen_count_vector_mask(
    train_event_ids: Iterable[Sequence[int]], test_event_ids: Iterable[Sequence[int]]
) -> np.ndarray:
    """Boolean mask over test windows: True where the count vector is not in train.

    `<UNK>` is an ordinary id, so a window with a `<UNK>` event counts as unseen unless train
    has the same vector including `<UNK>` (train has none, by invariant 2).
    """
    seen = {_count_key(ids) for ids in train_event_ids}
    return np.fromiter((_count_key(ids) not in seen for ids in test_event_ids), dtype=bool)
