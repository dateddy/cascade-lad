"""The new-template rule N(S) (S8-6, spec 3.5, D-d13b). Nothing here reads a label.

Ids and texts come from the parsed cache and join the processed windows on `line_pos`, so the
rule needs no change under `data/` (which would change every cache key).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cascadelad.data.vocab import Vocab

# (drain_id, None): id outside the train vocabulary. (drain_id, text): a widened template.
TemplateKey = tuple[str, str | None]

PARSED_COLUMNS = ["template_id", "template"]


@dataclass(frozen=True)
class TrainTemplates:
    ids: frozenset[str]  # V
    seen: frozenset[tuple[str, str]]  # (e, text) over the lines of D_tr


def train_templates(
    vocab: Vocab, train_line_pos: Iterable[Sequence[int]], parsed: pd.DataFrame
) -> TrainTemplates:
    """V and T(e) from the kept (normal-only) train windows.

    Lines are selected in one `take`, without a Python loop over them (HDFS has about 8M).
    """
    ids = frozenset(vocab.token_to_id) - {vocab.pad_token, vocab.unk_token}
    positions = [np.asarray(p, dtype=np.int64) for p in train_line_pos]
    pos = np.concatenate(positions) if positions else np.empty(0, dtype=np.int64)
    pairs = parsed[PARSED_COLUMNS].take(pos).drop_duplicates()
    return TrainTemplates(ids, frozenset(pairs.itertuples(index=False, name=None)))


def line_keys(
    ids: Sequence[str], texts: Sequence[str], train: TrainTemplates
) -> list[TemplateKey | None]:
    """The key of every line that is new, None for a known line. The rule lives only here."""
    keys: list[TemplateKey | None] = []
    for drain_id, text in zip(ids, texts, strict=True):
        if drain_id not in train.ids:
            keys.append((drain_id, None))
        elif (drain_id, text) not in train.seen:
            keys.append((drain_id, text))
        else:
            keys.append(None)
    return keys


def new_templates(
    ids: Sequence[str], texts: Sequence[str], train: TrainTemplates
) -> frozenset[TemplateKey]:
    """N(S) of one window."""
    return frozenset(k for k in line_keys(ids, texts, train) if k is not None)


def read_parsed(parsed_dir: Path) -> pd.DataFrame:
    """Id and template text per line; row number is `line_pos`.

    Read as categoricals: a few thousand distinct strings over millions of lines.
    """
    path = Path(parsed_dir) / "lines.parquet"
    if not path.exists():
        raise FileNotFoundError(f"parsed lines not found: {path}")
    return pd.read_parquet(path, columns=PARSED_COLUMNS, read_dictionary=PARSED_COLUMNS)


def check_join(windows: pd.DataFrame, parsed: pd.DataFrame, vocab: Vocab) -> None:
    """Prove that `parsed` is the parse the processed windows were built from."""
    drain_ids = parsed["template_id"].to_numpy()
    for group_id, line_pos, event_ids in zip(
        windows["group_id"], windows["line_pos"], windows["event_ids"], strict=True
    ):
        pos = np.asarray(line_pos, dtype=np.int64)
        if pos.size and (pos.min() < 0 or pos.max() >= len(drain_ids)):
            raise ValueError(
                f"window {group_id}: line_pos out of range for {len(drain_ids)} parsed lines"
            )
        if vocab.encode(drain_ids[pos]) != [int(e) for e in event_ids]:
            raise ValueError(
                f"window {group_id}: parsed template ids do not match the stored event_ids"
            )


def window_keys(
    windows: pd.DataFrame, parsed: pd.DataFrame, train: TrainTemplates
) -> list[list[TemplateKey | None]]:
    """Per window, one entry per line of `line_pos`."""
    drain_ids = parsed["template_id"].to_numpy()
    texts = parsed["template"].to_numpy()
    out = []
    for line_pos in windows["line_pos"]:
        pos = np.asarray(line_pos, dtype=np.int64)
        out.append(line_keys(drain_ids[pos], texts[pos], train))
    return out


def count_keys(keys: Sequence[Iterable[TemplateKey | None]]) -> dict[str, int]:
    """Windows with a non-empty N(S), split by whether an id outside V is among the reasons."""
    n_windows = new_id = 0
    for window in keys:
        new = [k for k in window if k is not None]
        if new:
            n_windows += 1
            new_id += any(text is None for _, text in new)
    return {"n_windows": n_windows, "new_id": new_id, "widened_only": n_windows - new_id}
