"""LLM-only flags (S9-6, spec 3.5 reference systems)."""

import numpy as np
import pytest

from cascadelad.methods.llm_only import llm_only_flags
from cascadelad.verifiers.judgements import Judgement


def judgement(window_id: str, verdict: str | None) -> Judgement:
    return Judgement(window_id, verdict, (), ((0,),), 1, 10, 1, 1.0)


def test_s9_6_llm_only_needs_every_verdict():
    ids = ["w0", "w1", "w2", "w3"]
    verdicts = ["normal", "anomalous", "uncertain", None]
    judgements = {i: judgement(i, v) for i, v in zip(ids, verdicts, strict=True)}

    flags = llm_only_flags(ids, judgements)
    assert flags.dtype == np.int8
    assert flags.tolist() == [0, 1, 1, 1]
    assert llm_only_flags(ids[::-1], judgements).tolist() == [1, 1, 1, 0]

    del judgements["w1"], judgements["w3"]
    with pytest.raises(ValueError, match=r"\b2\b"):
        llm_only_flags(ids, judgements)
