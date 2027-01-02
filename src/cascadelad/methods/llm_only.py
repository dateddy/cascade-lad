"""LLM-only reference system: one verifier verdict per window (spec 3.5, rho = 100%).

No registry, no cache, no gate. Nothing here reads a label.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from cascadelad.verifiers.judgements import Judgement


def llm_only_flags(group_ids: Sequence[str], judgements: Mapping[str, Judgement]) -> np.ndarray:
    """1 where the window's own verdict is not "normal" (int8), in the order of `group_ids`."""
    missing = [g for g in group_ids if g not in judgements]
    if missing:
        raise ValueError(
            f"LLM-only needs every verdict: {len(missing)} windows have none, e.g. {missing[:3]}"
        )
    return np.asarray([judgements[g].flagged for g in group_ids], dtype=np.int8)
