"""Windows and prompts for a verifier run (S8-4). Nothing here holds or returns a label.

Labels stop at `load_content` and `processed_windows`: the first returns the content column alone,
the second reads two columns of the processed split. All later steps work on their output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cascadelad.data.grouping import assign_fixed_windows
from cascadelad.data.loaders import get_loader
from cascadelad.verifiers.prompt import build_messages, render_line_pos

WINDOW_COLUMNS = ["group_id", "line_pos"]


@dataclass(frozen=True)
class WindowPrompt:
    window_id: str
    messages: list[dict[str, str]]
    n_lines: int  # numbered lines in the prompt, repeats collapsed

    @property
    def chars(self) -> int:
        return sum(len(m["content"]) for m in self.messages)


def load_content(dataset_cfg: Mapping) -> pd.Series:
    """The content column of ``loader.load()``, in its order; labels are dropped right here."""
    return get_loader(dataset_cfg["loader"], dataset_cfg).load()["content"]


def fixed_windows(content: pd.Series, grouping: Mapping) -> pd.DataFrame:
    """Consecutive windows over `content` with the ids `prepare` gives them; no split."""
    lines = pd.DataFrame({"line_pos": range(len(content))})
    windowed, _ = assign_fixed_windows(lines, grouping["size"], grouping["step"])
    return windowed.groupby("group_id", sort=True)["line_pos"].agg(list).reset_index()


def processed_windows(processed_dir: Path, split: str) -> pd.DataFrame:
    """Ids and line positions of one processed split; `load_split` would also read the labels."""
    return pd.read_parquet(Path(processed_dir) / f"{split}.parquet", columns=WINDOW_COLUMNS)


def build_prompts(
    windows: pd.DataFrame, content: pd.Series, prompt_cfg: Mapping
) -> list[WindowPrompt]:
    """One prompt per window; `content` must come from the dataset config `windows` came from."""
    prompts = []
    for window_id, line_pos in zip(windows["group_id"], windows["line_pos"], strict=True):
        rendered = render_line_pos(line_pos, content, prompt_cfg)
        messages = build_messages(rendered, prompt_cfg)
        prompts.append(WindowPrompt(window_id, messages, len(rendered.line_map)))
    return prompts


def select_smoke(
    prompts: Sequence[WindowPrompt], n_longest: int, n_random: int, seed: int
) -> list[WindowPrompt]:
    """The longest prompts plus a random draw from the others (D-5c2b), in window order."""
    if len(prompts) < n_longest + n_random:
        raise ValueError(f"need {n_longest} + {n_random} windows, got {len(prompts)}")
    ranked = sorted(prompts, key=lambda p: (-p.chars, p.window_id))
    longest = ranked[:n_longest]
    rest = sorted(ranked[n_longest:], key=lambda p: p.window_id)
    drawn = np.random.default_rng(seed).choice(len(rest), size=n_random, replace=False)
    return sorted([*longest, *(rest[i] for i in drawn)], key=lambda p: p.window_id)
