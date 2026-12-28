"""One question per new template (spec v0.4, 3.5.1 step 1). Nothing here reads a label.

The LLM sees one log line and answers with one letter; the answer is read as the probabilities of
the letters at the first output token, rescaled to sum to 1.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cascadelad.verifiers.client import EmptyContentError, LLMClient, LLMResponse
from cascadelad.verifiers.new_templates import TemplateKey

LINE_FIELD = "{line}"


@dataclass(frozen=True)
class Judgement:
    """Probabilities of fault (a), handled (b) and routine (c); all 0 on a format error."""

    a: float
    b: float
    c: float
    format_error: bool = False


FORMAT_ERROR = Judgement(0.0, 0.0, 0.0, format_error=True)


def first_lines(
    keys: Sequence[Sequence[TemplateKey | None]],
    line_pos: Sequence[Sequence[int]],
    content: Sequence[str],
    n_lines: int,
) -> dict[TemplateKey, list[int]]:
    """Positions of the first `n_lines` lines with distinct content of every new template.

    Windows must be in time order. Templates come in order of first occurrence.
    """
    if n_lines < 1:
        raise ValueError(f"n_lines must be at least 1, got {n_lines}")
    found: dict[TemplateKey, list[int]] = {}
    for window, positions in zip(keys, line_pos, strict=True):
        for key, pos in zip(window, positions, strict=True):
            if key is None:
                continue
            lines = found.setdefault(key, [])
            if len(lines) < n_lines and all(content[pos] != content[p] for p in lines):
                lines.append(int(pos))
    return found


def build_messages(line: str, prompt_cfg: Mapping) -> list[dict[str, str]]:
    """The two chat messages for one log line."""
    shown = line[: prompt_cfg["max_chars"]] or prompt_cfg["empty_line"]
    # replace, not format: log lines are full of braces
    user = prompt_cfg["user"].replace(LINE_FIELD, shown)
    return [{"role": "system", "content": prompt_cfg["system"]}, {"role": "user", "content": user}]


def read_answer(response: LLMResponse, classes: Sequence[str]) -> Judgement:
    """Class probabilities, summed over the spellings of a letter (" A" and "A")."""
    if response.top_logprobs is None:
        raise ValueError("the response holds no log-probabilities: check llm.params")
    mass = dict.fromkeys(classes, 0.0)
    for token, logprob in response.top_logprobs:
        letter = token.strip()
        if letter in mass:
            mass[letter] += math.exp(logprob)
    total = sum(mass.values())
    if total <= 0.0:
        return FORMAT_ERROR
    return Judgement(*(mass[letter] / total for letter in classes))


class TemplateJudge:
    def __init__(self, client: LLMClient, prompt_cfg: Mapping) -> None:
        if prompt_cfg["user"].count(LINE_FIELD) != 1:
            raise ValueError(f"prompt {prompt_cfg['version']}: user needs one {LINE_FIELD}")
        self._client = client
        self._prompt = prompt_cfg

    def judge(self, line: str) -> Judgement:
        """The answer for one log line; a blank answer is a format error."""
        try:
            response = self._client.complete(build_messages(line, self._prompt))
        except EmptyContentError:
            return FORMAT_ERROR
        return read_answer(response, self._prompt["classes"])


def judge_lines(
    judge: TemplateJudge,
    lines: Mapping[TemplateKey, Sequence[int]],
    content: Sequence[str],
) -> dict[TemplateKey, list[Judgement]]:
    """Every template's answers, one per line of `lines`."""
    return {key: [judge.judge(content[p]) for p in pos] for key, pos in lines.items()}


def as_array(judgements: Sequence[Judgement]) -> np.ndarray:
    """(n, 3) probabilities; a format error is a row of zeros."""
    return np.asarray([(j.a, j.b, j.c) for j in judgements], dtype=float).reshape(-1, 3)
