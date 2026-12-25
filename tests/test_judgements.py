"""Verdict records to cited lines (spec 3.5 steps 5-7, D-bc51). Fake records, no LLM."""

import pandas as pd
import pytest
from omegaconf import OmegaConf

from cascadelad.verifiers.judgements import cited_keys, load_judgements, new_line_groups
from cascadelad.verifiers.normalize import line_digests, window_digest
from cascadelad.verifiers.prompt import build_messages, render_line_pos


@pytest.fixture(scope="module")
def prompt_cfg():
    return OmegaConf.to_container(OmegaConf.load("configs/llm/prompt/v2.yaml"))


def _windows(*line_pos):
    return pd.DataFrame(
        {"group_id": [f"w{i}" for i in range(len(line_pos))], "line_pos": list(line_pos)}
    )


def _record(window_id, line_pos, content, prompt_cfg, **fields):
    messages = build_messages(render_line_pos(line_pos, content, prompt_cfg), prompt_cfg)
    record = {
        "id": window_id,
        "prompt_chars": sum(len(m["content"]) for m in messages),
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "latency_ms": 250.0,
        "calls": 1,
        "verdict": "anomalous",
        "format_error": False,
        "evidence_lines": [1],
    }
    return {**record, **fields}


def _judge(lines, prompt_cfg, **fields):
    content = pd.Series(lines)
    pos = list(range(len(lines)))
    record = _record("w0", pos, content, prompt_cfg, **fields)
    return load_judgements([record], _windows(pos), content, prompt_cfg)["w0"]


def test_s9_1_citation_maps_through_collapsed_lines(prompt_cfg):
    j = _judge(["a", "a", "a", "b", "c", "c"], prompt_cfg, evidence_lines=[3, 1])
    assert j.cited == ((4, 5), (0, 1, 2))  # cited order is kept
    assert j.line_groups == ((0, 1, 2), (3,), (4, 5))


def test_s9_1_citation_is_one_based(prompt_cfg):
    assert _judge(["a", "b"], prompt_cfg, evidence_lines=[1]).cited == ((0,),)
    assert _judge(["a", "b"], prompt_cfg, evidence_lines=[2]).cited == ((1,),)
    for number in (0, 3, -1):
        with pytest.raises(ValueError):
            _judge(["a", "b"], prompt_cfg, evidence_lines=[number])


def test_s9_1_cited_keys_use_offsets_not_prompt_numbers(prompt_cfg):
    first = ["cache error 5", "cache error 5", "disk fault 1"]
    second = ["cache error 5", "cache error 6", "disk fault 1"]
    digests = line_digests(first + second)
    assert window_digest(digests, [0, 1, 2]) == window_digest(digests, [3, 4, 5])

    content = pd.Series(first + second)
    record = _record("w0", [0, 1, 2], content, prompt_cfg, evidence_lines=[2])
    judged = load_judgements([record], _windows([0, 1, 2], [3, 4, 5]), content, prompt_cfg)["w0"]
    other = render_line_pos([3, 4, 5], content, prompt_cfg)
    assert len(judged.line_groups) == 2 and len(other.line_map) == 3

    keys = [("T1", None), ("T1", None), ("T2", None)]
    assert cited_keys(judged, keys) == {("T2", None)}
    # Prompt line 2 of the second window is its offset 1: another template.
    assert [keys[o] for o in other.line_map[2 - 1]] == [("T1", None)]


def test_s9_1_citation_in_window_with_many_templates(prompt_cfg):
    lines = [f"message {i}" for i in range(50)]
    j = _judge(lines, prompt_cfg, evidence_lines=[50, 7, 1])
    keys = [None if i % 10 == 0 else (f"T{i}", None) for i in range(50)]
    keys[6] = ("T6", "widened <*>")
    assert cited_keys(j, keys) == {("T49", None), ("T6", "widened <*>")}  # line 1 is known
    with pytest.raises(ValueError):
        cited_keys(j, keys[:-1])


def test_s9_1_record_mismatch_raises(prompt_cfg):
    content = pd.Series(["a", "b", "c"])
    windows = _windows([0, 1])
    record = _record("w0", [0, 1], content, prompt_cfg)
    bad = [
        [record, record],
        [{**record, "id": "w9"}],
        [{**record, "format_error": True}],
        [{**record, "verdict": None}],
        [{**record, "evidence_lines": [3]}],
        [{**record, "prompt_chars": record["prompt_chars"] + 1}],
    ]
    for records in bad:
        with pytest.raises(ValueError):
            load_judgements(records, windows, content, prompt_cfg)
    with pytest.raises(ValueError):  # other content, so another prompt
        load_judgements([record], windows, pd.Series(["a", "longer", "c"]), prompt_cfg)
    with pytest.raises(ValueError):
        load_judgements([record], pd.concat([windows, windows]), content, prompt_cfg)


def test_s9_1_format_error_record_has_no_verdict(prompt_cfg):
    j = _judge(["a", "b"], prompt_cfg, verdict=None, format_error=True, evidence_lines=[], calls=2)
    assert j.verdict is None and j.cited == () and j.flagged and j.calls == 2
    assert not _judge(["a"], prompt_cfg, verdict="normal", evidence_lines=[]).flagged
    assert _judge(["a"], prompt_cfg, verdict="uncertain").flagged
    assert _judge(["a"], prompt_cfg, verdict="anomalous").flagged

    content = pd.Series(["a", "b"])  # records need neither window order nor full coverage
    records = [_record("w2", [1], content, prompt_cfg), _record("w0", [0], content, prompt_cfg)]
    out = load_judgements(records, _windows([0], [0, 1], [1]), content, prompt_cfg)
    assert set(out) == {"w0", "w2"}


def test_s9_7_new_line_groups_follow_prompt_order(prompt_cfg):
    j = _judge(["new b", "known", "new a", "new a", "known 2"], prompt_cfg, evidence_lines=[3])
    keys = [("B", None), None, ("A", None), ("A", None), None]
    assert new_line_groups(j, keys) == [(0,), (2, 3)]
    assert new_line_groups(j, [None] * 5) == []
