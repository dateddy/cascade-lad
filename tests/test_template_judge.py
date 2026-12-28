import hashlib
import math
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cascadelad.verifiers.client import LLMClient
from cascadelad.verifiers.template_judge import (
    TemplateJudge,
    as_array,
    build_messages,
    first_lines,
    judge_lines,
)

CONFIGS = Path(__file__).parents[1] / "configs" / "llm"
PROMPT = OmegaConf.to_container(OmegaConf.load(CONFIGS / "prompt" / "template_v1.yaml"))


class FakeServer:
    """Answers every call with the same candidates for the first token."""

    def __init__(self, *top, text="A"):
        self.top, self.text, self.bodies = top, text, []

    def __call__(self, base_url, body, api_key, timeout_s):
        self.bodies.append(body)
        candidates = [{"token": t, "logprob": math.log(p)} for t, p in self.top]
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": self.text},
                    "finish_reason": "length",
                    "logprobs": {"content": [{"token": self.text, "top_logprobs": candidates}]},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 1},
        }


def make_judge(tmp_path, server, name="qwen3_5_9b_local"):
    cfg = OmegaConf.to_container(OmegaConf.load(CONFIGS / f"{name}.yaml"), resolve=True)
    cfg["cache_dir"] = str(tmp_path / "cache")
    client = LLMClient(cfg, transport=server, env={"LLAMA_SERVER_KEY": "x"})
    return TemplateJudge(client, PROMPT)


def test_prompt_wording_is_frozen():
    text = PROMPT["system"] + "\n" + PROMPT["user"]
    assert hashlib.sha256(text.encode()).hexdigest() == (
        "1785a864d1cc70c43326a1c024c825590ce1542838adb7a2e53f673cb004863f"
    ), "template_v1 is frozen: write a new version file instead"


def test_prompt_has_no_severity():
    text = " ".join(m["content"] for m in build_messages("some line", PROMPT)).lower()
    for word in ("fatal", "failure", "severity", "new template", "first time", "flagged"):
        assert word not in text


def test_long_line_is_cut():
    user = build_messages("x" * 1000 + "END", PROMPT)[1]["content"]
    assert user.endswith("Message: " + "x" * 400)


def test_braces_and_empty_lines_are_shown_as_they_are():
    assert build_messages("a {line} {0}", PROMPT)[1]["content"].endswith("Message: a {line} {0}")
    assert build_messages("", PROMPT)[1]["content"].endswith("Message: (empty)")


def test_probabilities_sum_over_spellings(tmp_path):
    server = FakeServer(("A", 0.3), (" A", 0.1), ("B", 0.2), ("C", 0.2), ("The", 0.2))
    got = make_judge(tmp_path, server).judge("line")
    assert (got.a, got.b, got.c) == pytest.approx((0.5, 0.25, 0.25))
    assert not got.format_error


def test_letter_missing_from_the_candidates_counts_zero(tmp_path):
    got = make_judge(tmp_path, FakeServer(("B", 0.9))).judge("line")
    assert (got.a, got.b, got.c) == (0.0, 1.0, 0.0)


@pytest.mark.parametrize("text", ["The", " "])
def test_no_letter_is_format_error(tmp_path, text):
    got = make_judge(tmp_path, FakeServer(("The", 0.9), ("a", 0.1), text=text)).judge("line")
    assert got.format_error
    assert as_array([got]).tolist() == [[0.0, 0.0, 0.0]]


def test_missing_logprobs_raise(tmp_path):
    server = FakeServer(("A", 1.0))

    def without(*args):
        raw = server(*args)
        del raw["choices"][0]["logprobs"]
        return raw

    with pytest.raises(ValueError, match="no log-probabilities"):
        make_judge(tmp_path, without).judge("line")


def test_answers_are_equal_from_the_cache(tmp_path):
    server = FakeServer(("A", 0.7), ("B", 0.3))
    judge = make_judge(tmp_path, server)
    assert judge.judge("line") == judge.judge("line")
    assert len(server.bodies) == 1


def test_two_models_never_share_an_answer(tmp_path):
    server = FakeServer(("A", 1.0))
    make_judge(tmp_path, server).judge("line")
    make_judge(tmp_path, server, "llama3_1_8b_local").judge("line")
    assert len(server.bodies) == 2


def test_first_lines_are_distinct_and_in_order():
    content = ["k", "z9", "a1", "a1", "a2", "a3", "a4"]
    new_a, new_z = ("E7", None), ("E2", "wide <*>")
    keys = [[None, new_z], [new_a, new_a, new_a], [new_a, new_a]]
    pos = [[0, 1], [2, 3, 4], [5, 6]]
    got = first_lines(keys, pos, content, 3)
    assert list(got.items()) == [(new_z, [1]), (new_a, [2, 4, 5])]
    assert first_lines(keys, pos, content, 1) == {new_z: [1], new_a: [2]}


def test_one_call_per_template(tmp_path):
    server = FakeServer(("A", 1.0))
    keys = [[("E1", None)] * 3, [("E1", None), None, ("E2", None)]]
    content = ["one 1", "one 2", "one 3", "one 4", "known", "two"]
    lines = first_lines(keys, [[0, 1, 2], [3, 4, 5]], content, 1)
    got = judge_lines(make_judge(tmp_path, server), lines, content)
    assert list(got) == [("E1", None), ("E2", None)]
    shown = [b["messages"][1]["content"].rsplit("Message: ", 1)[1] for b in server.bodies]
    assert shown == ["one 1", "two"]
