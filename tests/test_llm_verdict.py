"""S8-3 / D-f18d: verdict parsing, one format retry, then a format error without a verdict."""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cascadelad.verifiers.client import LLMClient
from cascadelad.verifiers.verdict import decide, parse_verdict

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "llm" / "verdict" / "default.yaml"
CFG = OmegaConf.to_container(OmegaConf.load(CFG_PATH), resolve=True)
LABELS = CFG["labels"]


N_LINES = 5


@dataclass
class Reply:
    text: str
    finish_reason: str | None = "stop"


class FakeCall:
    """Answers with each output in turn (a str or a Reply); the last one repeats."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.seen = []

    def __call__(self, messages):
        self.seen.append(list(messages))
        i = min(len(self.seen) - 1, len(self.outputs) - 1)
        out = self.outputs[i]
        return out if isinstance(out, Reply) else Reply(out)


def _valid(label="normal"):
    return json.dumps({"reason": "r", "evidence_lines": [1, 2], "verdict": label})


MSGS = [{"role": "user", "content": "window"}]


@pytest.mark.parametrize("label", ["normal", "anomalous", "uncertain"])
def test_s8_3_valid_json_accepted_each_label(label):
    """S8-3: valid JSON with each allowed verdict is accepted on the first attempt."""
    call = FakeCall([_valid(label)])
    v = decide(call, MSGS, CFG, N_LINES)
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
    v = decide(call, MSGS, CFG, N_LINES)
    assert v.verdict == "anomalous"
    assert not v.format_error
    assert v.attempts == 2
    assert call.seen[1][-2:] == [
        {"role": "assistant", "content": "oops"},
        {"role": "user", "content": CFG["format_reminder"]},
    ]


def test_s8_3_second_failure_gives_null_format_error():
    """S8-3, D-f18d: a second failure gives no verdict, only format_error true."""
    v = decide(FakeCall(["oops", "still bad"]), MSGS, CFG, N_LINES)
    assert v.verdict is None
    assert v.format_error
    assert v.attempts == 2
    assert v.raw_outputs == ["oops", "still bad"]


def test_s8_3_llm_uncertain_is_not_format_error():
    """D-f18d: "uncertain" comes from the LLM only and is told apart from a format error."""
    v = decide(FakeCall([_valid("uncertain")]), MSGS, CFG, N_LINES)
    assert v.verdict == "uncertain" and not v.format_error


GOOD = {"reason": "r", "evidence_lines": [1], "verdict": "normal"}


@pytest.mark.parametrize(
    "change",
    [
        {"reason": None},
        {"reason": 3},
        {"reason": "  "},
        {"evidence_lines": None},
        {"evidence_lines": "1"},
        {"evidence_lines": [1, "2"]},
        {"evidence_lines": [1.0]},
        {"evidence_lines": [True]},
        {"verdict": None},
        {"verdict": ["normal"]},
        "reason",
        "evidence_lines",
        "verdict",
    ],
    ids=str,
)
def test_s8_3_missing_or_mistyped_field_is_format_error(change):
    """S8-3: each field is required with its type (a str change removes that field)."""
    if isinstance(change, str):
        bad = {k: v for k, v in GOOD.items() if k != change}
    else:
        bad = {**GOOD, **change}
    assert parse_verdict(json.dumps(GOOD), LABELS) == GOOD
    call = FakeCall([json.dumps(bad), json.dumps(GOOD)])
    v = decide(call, MSGS, CFG, N_LINES)
    assert v.attempts == 2 and v.verdict == "normal"


def test_s8_3_empty_evidence_accepted():
    """S8-3: an empty evidence list is a list of integers, not a format error."""
    v = decide(FakeCall([json.dumps({**GOOD, "evidence_lines": []})]), MSGS, CFG, N_LINES)
    assert v.attempts == 1 and v.evidence_lines == [] and v.evidence_dropped == 0


def test_s8_3_out_of_range_lines_dropped_and_counted():
    """S8-3: cited lines outside 1..n_lines are dropped and counted, with no retry."""
    text = json.dumps({**GOOD, "evidence_lines": [-1, 0, 1, N_LINES, N_LINES + 1]})
    v = decide(FakeCall([text]), MSGS, CFG, N_LINES)
    assert v.evidence_lines == [1, N_LINES]
    assert v.evidence_dropped == 3
    assert v.attempts == 1 and not v.format_error


@pytest.mark.parametrize(
    ("label", "lines", "missing"),
    [("anomalous", [], True), ("anomalous", [1], False), ("normal", [], False)],
)
def test_s8_3_anomalous_without_evidence_accepted_and_flagged(label, lines, missing):
    """S8-3: "anomalous" with no evidence is accepted at once, marked for the report."""
    text = json.dumps({"reason": "r", "evidence_lines": lines, "verdict": label})
    v = decide(FakeCall([text]), MSGS, CFG, N_LINES)
    assert v.verdict == label and v.attempts == 1 and not v.format_error
    assert v.evidence_missing is missing


@pytest.mark.parametrize(("n_cited", "over"), [(5, False), (6, True)])
def test_s8_3_over_limit_evidence_kept_in_order_and_flagged(n_cited, over):
    """S8-3: more than five cited lines are all kept, in the LLM's order, and marked."""
    cited = [9, 2, 7, 1, 8, 3][:n_cited]
    v = decide(FakeCall([json.dumps({**GOOD, "evidence_lines": cited})]), MSGS, CFG, 10)
    assert v.evidence_lines == cited
    assert v.evidence_over_limit is over
    assert v.attempts == 1 and v.evidence_dropped == 0


def test_s8_3_reminder_describes_fields_in_words():
    """S8-3: the reminder names the three fields in order, with no template to copy."""
    reminder = CFG["format_reminder"]
    places = [reminder.index(f'"{f}"') for f in ("reason", "evidence_lines", "verdict")]
    assert places == sorted(places)
    assert all(f'"{label}"' in reminder for label in LABELS)
    assert not any(c in reminder for c in "|{}[]")
    assert not any(c.isdigit() for c in reminder)


def test_s8_3_length_is_format_error():
    """S8-3: an answer cut at max_tokens is a format error even when its JSON parses."""
    cut = Reply(_valid(), "length")
    v = decide(FakeCall([cut, _valid("anomalous")]), MSGS, CFG, N_LINES)
    assert v.verdict == "anomalous" and v.attempts == 2
    v = decide(FakeCall([cut]), MSGS, CFG, N_LINES)
    assert v.verdict is None and v.format_error


def test_s8_3_client_complete_plugs_into_decide(tmp_path):
    """S8-1 + S8-3: the client's response drives decide; both attempts replay from the cache."""
    texts = ["oops", _valid("anomalous")]
    bodies = []

    def transport(base_url, body, api_key, timeout_s):
        bodies.append(body)
        message = {"content": texts[len(bodies) - 1]}
        return {"choices": [{"message": message, "finish_reason": "stop"}]}

    cfg = {
        "model": "m",
        "provider": "p",
        "base_url": "https://example.invalid/v1",
        "api_key_env": "K",
        "timeout_s": 1,
        "cache_dir": str(tmp_path),
    }
    cfg["retry"] = {
        "max_retries": 0,
        "backoff_initial_s": 0,
        "backoff_multiplier": 1,
        "backoff_max_s": 0,
    }
    live = decide(LLMClient(cfg, transport, env={"K": "k"}).complete, MSGS, CFG, N_LINES)
    replay = decide(LLMClient(cfg, transport, env={}).complete, MSGS, CFG, N_LINES)
    assert live.verdict == "anomalous" and live.attempts == 2
    assert replay == live
    assert len(bodies) == 2


def test_s8_3_exactly_one_retry():
    """S8-3, D-6591: exactly 1 + retries calls, and the reminder appears once."""
    call = FakeCall(["bad"])
    decide(call, MSGS, CFG, N_LINES)
    assert len(call.seen) == 1 + CFG["retries"] == 2
    assert len(call.seen[1]) == len(MSGS) + 2


def test_s8_3_call_errors_propagate():
    """S8-3: a transport error is not a format error and propagates."""

    def boom(messages):
        raise RuntimeError("transport")

    with pytest.raises(RuntimeError):
        decide(boom, MSGS, CFG, N_LINES)


def test_s8_3_verdict_config():
    """S8-3, D-f18d: config values; no fallback verdict exists."""
    assert CFG["labels"] == ["normal", "anomalous", "uncertain"]
    assert CFG["retries"] == 1
    assert CFG["max_evidence_lines"] == 5
    assert "on_format_error" not in CFG
