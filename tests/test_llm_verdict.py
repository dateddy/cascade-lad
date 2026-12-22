"""S8-3 / D-6591: verdict parsing, one format retry, then uncertain."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cascadelad.verifiers.verdict import decide, parse_verdict

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "llm" / "verdict" / "default.yaml"
CFG = OmegaConf.to_container(OmegaConf.load(CFG_PATH), resolve=True)
LABELS = CFG["labels"]


class FakeCall:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.seen = []

    def __call__(self, messages):
        self.seen.append(list(messages))
        i = min(len(self.seen) - 1, len(self.outputs) - 1)
        return self.outputs[i]


def _valid(label="normal"):
    return json.dumps({"reason": "r", "evidence_lines": [1, 2], "verdict": label})


MSGS = [{"role": "user", "content": "window"}]


@pytest.mark.parametrize("label", ["normal", "anomalous", "uncertain"])
def test_s8_3_valid_json_accepted_each_label(label):
    """S8-3: valid JSON with each allowed verdict is accepted on the first attempt."""
    call = FakeCall([_valid(label)])
    v = decide(call, MSGS, CFG)
    assert v.verdict == label
    assert not v.format_error
    assert v.attempts == 1
    assert len(call.seen) == 1
    assert v.reason == "r"
    assert v.evidence_lines == [1, 2]


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '["normal"]',
        '{"verdict": "Normal"}',
        '{"verdict": "maybe"}',
        '{"reason": "x"}',
        '```json {"verdict": "normal"}```',
    ],
)
def test_s8_3_invalid_label_or_shape_rejected(text):
    """S8-3: wrong JSON, shape or label is a format error (no fence stripping)."""
    assert parse_verdict(text, LABELS) is None


def test_s8_3_one_retry_with_reminder_then_accepted():
    """S8-3, D-6591: invalid output gets one retry with the format reminder."""
    call = FakeCall(["oops", _valid("anomalous")])
    v = decide(call, MSGS, CFG)
    assert v.verdict == "anomalous"
    assert not v.format_error
    assert v.attempts == 2
    assert call.seen[1][-2:] == [
        {"role": "assistant", "content": "oops"},
        {"role": "user", "content": CFG["format_reminder"]},
    ]


def test_s8_3_second_failure_gives_uncertain_format_error():
    """S8-3, D-6591: a second failure gives uncertain with format_error true."""
    v = decide(FakeCall(["oops", "still bad"]), MSGS, CFG)
    assert v.verdict == "uncertain"
    assert v.format_error
    assert v.attempts == 2
    assert v.raw_outputs == ["oops", "still bad"]


def test_s8_3_exactly_one_retry():
    """S8-3, D-6591: exactly 1 + retries calls, and the reminder appears once."""
    call = FakeCall(["bad"])
    decide(call, MSGS, CFG)
    assert len(call.seen) == 1 + CFG["retries"] == 2
    assert len(call.seen[1]) == len(MSGS) + 2


def test_s8_3_call_errors_propagate():
    """S8-3: a transport error is not a format error and propagates."""

    def boom(messages):
        raise RuntimeError("transport")

    with pytest.raises(RuntimeError):
        decide(boom, MSGS, CFG)


def test_s8_3_verdict_config():
    """S8-3, D-6591: config values."""
    assert CFG["labels"] == ["normal", "anomalous", "uncertain"]
    assert CFG["retries"] == 1
    assert CFG["on_format_error"] == "uncertain"
