"""The line normalization n(S) and its digests (S8-6, D-3abc).

The regexes are fixed: they were agreed before any result and do not change after one is seen.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence

import numpy as np

# Order matters: the specific shapes go first, or <NUM> would take their digits.
REPLACEMENTS = (
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?"), "<IP>"),
    (re.compile(r"(?<![\w>:/.])\.{0,2}/(?=[\w.~])[^\s:,;()\[\]\"']+"), "<PATH>"),
    (
        re.compile(
            r"(?:[0-9a-fA-F]{2}:){5,}[0-9a-fA-F]{2}|0[xX][0-9a-fA-F]+|\b[0-9a-fA-F]{8}\b"
            r"|\b(?=[a-fA-F]*\d)[0-9a-fA-F]{4,}\b|\d+"
        ),
        "<NUM>",
    ),
)
LINE_DIGEST_BYTES = 8
WINDOW_DIGEST_BYTES = 16
DIGEST_DTYPE = "<u8"  # fixed byte order, so digests do not depend on the platform


def normalize_line(text: str) -> str:
    """Replace parameter values with type tokens."""
    for pattern, tag in REPLACEMENTS:
        text = pattern.sub(tag, text)
    return text


def line_digests(contents: Iterable[str]) -> np.ndarray:
    """One 64-bit digest per normalized line, in one pass and without keeping any line.

    The memo is keyed by normalized text: there are few of those shapes, while millions of raw
    lines are distinct.
    """
    memo: dict[str, bytes] = {}
    out = bytearray()
    for line in contents:
        shape = normalize_line(line)
        digest = memo.get(shape)
        if digest is None:
            digest = hashlib.blake2b(shape.encode("utf-8"), digest_size=LINE_DIGEST_BYTES).digest()
            memo[shape] = digest
        out += digest
    return np.frombuffer(out, dtype=DIGEST_DTYPE).astype(np.uint64, copy=False)


def window_digest(digests: np.ndarray, line_pos: Sequence[int]) -> bytes:
    """Digest of a window's line digests in line order; repeated lines are not collapsed."""
    lines = np.asarray(digests)[np.asarray(line_pos, dtype=np.int64)].astype(DIGEST_DTYPE)
    return hashlib.blake2b(lines.tobytes(), digest_size=WINDOW_DIGEST_BYTES).digest()
