"""S8-6: the line normalization n(S) (D-3abc). Every example is a train line."""

import hashlib

import numpy as np
import pytest

from cascadelad.verifiers.normalize import line_digests, normalize_line, window_digest

EXAMPLES = [
    ("generating core.304", "generating core.<NUM>"),
    ("CE sym 0, at 0x0b8580c0, mask 0x10", "CE sym <NUM>, at <NUM>, mask <NUM>"),
    (
        "ciod: LOGIN chdir(/p/gb2/draeger/benchmark/dat32k_060205) failed: "
        "No such file or directory",
        "ciod: LOGIN chdir(<PATH>) failed: No such file or directory",
    ),
    (
        "Target=ido://FF:F2:9F:16:E6:86:00:0D:60:E9:19:79/JTAG/14 Message=Pll failed to lock",
        "Target=ido://<NUM>/JTAG/<NUM> Message=Pll failed to lock",
    ),
    (
        "Received block blk_-1608999687919862906 of size 91178 from /10.250.10.6",
        "Received block <BLK> of size <NUM> from /<IP>",
    ),
    (
        "Deleting block blk_-8213344449220111733 file "
        "/mnt/hadoop/dfs/data/current/subdir39/blk_-8213344449220111733",
        "Deleting block <BLK> file <PATH>",
    ),
    ("iar 003a90fc dear 00c07208", "iar <NUM> dear <NUM>"),
]


@pytest.mark.parametrize(("line", "expected"), EXAMPLES)
def test_normalize_train_examples(line, expected):
    assert normalize_line(line) == expected


def test_normalize_path_needs_leading_slash():
    assert (
        normalize_line("force load/store alignment...............0")
        == "force load/store alignment...............<NUM>"
    )
    assert (
        normalize_line("Controlling BG/L rows [ 0 1 2 3 ]")
        == "Controlling BG/L rows [ <NUM> <NUM> <NUM> <NUM> ]"
    )


def test_window_digest_order_and_repeats_matter():
    digests = line_digests(["a", "b"])
    base = window_digest(digests, [0, 1])
    assert len(base) == 16
    assert window_digest(digests, [1, 0]) != base
    assert window_digest(digests, [0, 1, 1]) != base
    assert window_digest(digests.astype(">u8"), np.array([0, 1], dtype=np.int32)) == base


def test_line_digests_match_normalized_text():
    lines = ["core.1", "core.2", "core.x", "core.1"]
    digests = line_digests(iter(lines))
    assert digests.dtype == np.uint64
    expected = [
        int.from_bytes(
            hashlib.blake2b(normalize_line(t).encode("utf-8"), digest_size=8).digest(), "little"
        )
        for t in lines
    ]
    assert digests.tolist() == expected
    assert digests[0] == digests[1] != digests[2]
    assert line_digests([]).shape == (0,)
