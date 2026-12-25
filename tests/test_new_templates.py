"""S8-6: the new-template rule N(S) (spec 3.5, D-d13b)."""

import pandas as pd
import pytest

from cascadelad.data.vocab import Vocab
from cascadelad.verifiers import new_templates as nt

VOCAB_CFG = {"pad_token": "<PAD>", "unk_token": "<UNK>", "min_count": 1}
# line_pos 0-1 are kept train lines, 2 is a train window that was dropped as anomalous.
PARSED = pd.DataFrame(
    {
        "template_id": ["E1", "E2", "E2", "E2", "E3"],
        "template": ["start ok", "failed: denied", "failed: <*>", "failed: <*>", "new thing"],
    }
)
TRAIN_LINE_POS = [[0, 1]]


def fitted():
    vocab = Vocab.build([["E1", "E2"]], VOCAB_CFG)
    return vocab, nt.train_templates(vocab, TRAIN_LINE_POS, PARSED)


def test_s8_6_unknown_id_is_new():
    _, train = fitted()
    assert train.ids == {"E1", "E2"}  # pad and unk are not templates
    assert nt.new_templates(["E1", "E3"], ["start ok", "new thing"], train) == {("E3", None)}
    assert nt.new_templates(["<UNK>"], ["start ok"], train) == {("<UNK>", None)}


def test_s8_6_known_id_seen_text_is_not_new():
    _, train = fitted()
    ids, texts = ["E1", "E2"], ["start ok", "failed: denied"]
    assert nt.line_keys(ids, texts, train) == [None, None]
    assert nt.new_templates(ids, texts, train) == frozenset()


def test_s8_6_widened_text_keyed_by_id_and_text():
    _, train = fitted()
    keys = nt.new_templates(["E2", "E2"], ["failed: <*>", "failed: <*>"], train)
    assert keys == {("E2", "failed: <*>")}
    # A text seen in train under another id does not make it known.
    assert nt.line_keys(["E2"], ["start ok"], train) == [("E2", "start ok")]


def test_s8_6_text_seen_only_in_dropped_train_window_is_new():
    vocab, train = fitted()
    assert ("E2", "failed: <*>") not in train.seen
    windows = pd.DataFrame({"group_id": ["w0"], "line_pos": [[3, 0, 4]]})
    assert nt.window_keys(windows, PARSED, train) == [[("E2", "failed: <*>"), None, ("E3", None)]]
    kept = nt.train_templates(vocab, [[0, 1], [2]], PARSED)
    assert nt.window_keys(windows, PARSED, kept)[0][0] is None


def test_s8_6_join_mismatch_raises(tmp_path):
    vocab, _ = fitted()
    PARSED.to_parquet(tmp_path / "lines.parquet", index=False)
    parsed = nt.read_parsed(tmp_path)
    good = pd.DataFrame(
        {"group_id": ["w0"], "event_ids": [vocab.encode(["E1", "E3"])], "line_pos": [[0, 4]]}
    )
    nt.check_join(good, parsed, vocab)
    good.to_parquet(tmp_path / "windows.parquet")
    nt.check_join(pd.read_parquet(tmp_path / "windows.parquet"), parsed, vocab)  # array cells

    shifted = pd.DataFrame(
        {"group_id": ["w0", "w1"], "event_ids": [[2], [2]], "line_pos": [[0], [1]]}
    )
    with pytest.raises(ValueError, match="w1"):
        nt.check_join(shifted, parsed, vocab)
    for bad_pos in (5, -1):
        outside = pd.DataFrame({"group_id": ["w9"], "event_ids": [[1]], "line_pos": [[bad_pos]]})
        with pytest.raises(ValueError, match="w9.*out of range"):
            nt.check_join(outside, parsed, vocab)
    with pytest.raises(FileNotFoundError, match="lines.parquet"):
        nt.read_parsed(tmp_path / "missing")


def test_s8_6_count_splits_new_id_and_widened_only():
    keys = [
        [None, None],
        [("E3", None), ("E2", "x"), None],
        [("E2", "x"), ("E2", "x")],
        {("E4", None)},
        [],
    ]
    assert nt.count_keys(keys) == {"n_windows": 3, "new_id": 2, "widened_only": 1}
