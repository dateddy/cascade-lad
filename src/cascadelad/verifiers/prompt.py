"""Render a log window as numbered content lines for the LLM verifier (S8-2)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


def strip_headers(lines: Sequence[str], line_regex: str) -> list[str]:
    """Return the ``content`` group of each raw line; header fields are dropped.

    ``line_regex`` is the dataset's own regex (``configs/dataset/*.yaml``). A line that
    does not match raises ``ValueError`` naming its 0-based index: a header is never
    silently kept.
    """
    pattern = re.compile(line_regex)
    contents: list[str] = []
    for index, line in enumerate(lines):
        match = pattern.match(line.rstrip("\r\n"))
        if match is None:
            raise ValueError(f"line {index} does not match line_regex")
        contents.append(match.group("content") or "")
    return contents


def collapse_repeats(contents: Sequence[str]) -> list[tuple[str, int, list[int]]]:
    """Merge runs of consecutive identical lines into (content, count, positions)."""
    runs: list[tuple[str, int, list[int]]] = []
    for position, content in enumerate(contents):
        if runs and runs[-1][0] == content:
            last_content, _, positions = runs[-1]
            positions.append(position)
            runs[-1] = (last_content, len(positions), positions)
        else:
            runs.append((content, 1, [position]))
    return runs


@dataclass(frozen=True)
class RenderedWindow:
    """Prompt text plus the map from rendered line i (1-based) to original positions."""

    text: str
    line_map: list[list[int]]


def render_window(contents: Sequence[str], prompt_cfg: Mapping) -> RenderedWindow:
    """Number the collapsed content lines from 1 and join them with newlines."""
    if len(contents) == 0:
        raise ValueError("cannot render an empty window")
    rendered: list[str] = []
    line_map: list[list[int]] = []
    for number, (content, count, positions) in enumerate(collapse_repeats(contents), start=1):
        line = prompt_cfg["line_format"].format(i=number, content=content)
        if count > 1:
            line += prompt_cfg["repeat_format"].format(n=count)
        rendered.append(line)
        line_map.append(positions)
    return RenderedWindow(text="\n".join(rendered), line_map=line_map)


def build_messages(rendered: RenderedWindow, prompt_cfg: Mapping) -> list[dict[str, str]]:
    """Chat messages; ``str.replace`` (not format) keeps braces in log content safe."""
    return [
        {"role": "system", "content": prompt_cfg["system"]},
        {"role": "user", "content": prompt_cfg["user"].replace("{window}", rendered.text)},
    ]
