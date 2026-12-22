"""Render a log window as numbered content lines for the LLM verifier (S8-2)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import pandas as pd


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
    """Prompt text plus maps from rendered line i (1-based, so list item i - 1) to its lines.

    ``line_map`` holds positions inside the window (they index ``line_labels``); ``line_pos``
    holds stream positions, set only by ``render_line_pos``. A collapsed line has several.
    """

    text: str
    line_map: list[list[int]]
    line_pos: list[list[int]] | None = None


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


def render_line_pos(
    line_pos: Sequence[int], content: pd.Series, prompt_cfg: Mapping
) -> RenderedWindow:
    """Render the window whose lines sit at ``line_pos`` in ``content``.

    ``content`` is the content column of ``loader.load()``, whole and in its order. ``line_pos``
    is a row number of that frame, not a line number of the raw file: loaders sort by time, and
    HDFS also drops lines without a block and repeats lines with several. Load with the dataset
    config (``max_lines`` included) that built the processed data, or positions point elsewhere.
    """
    n = len(content)
    if not content.index.equals(pd.RangeIndex(n)):
        raise ValueError("content must keep the 0..n-1 index of loader.load(); it was reordered")
    positions = [int(p) for p in line_pos]
    bad = [p for p in positions if not 0 <= p < n]
    if bad:
        raise ValueError(f"line_pos outside 0..{n - 1}: {bad[:3]}")
    rendered = render_window(content.iloc[positions].tolist(), prompt_cfg)
    stream = [[positions[offset] for offset in offsets] for offsets in rendered.line_map]
    return replace(rendered, line_pos=stream)


def build_messages(rendered: RenderedWindow, prompt_cfg: Mapping) -> list[dict[str, str]]:
    """Chat messages; ``str.replace`` (not format) keeps braces in log content safe."""
    return [
        {"role": "system", "content": prompt_cfg["system"]},
        {"role": "user", "content": prompt_cfg["user"].replace("{window}", rendered.text)},
    ]
