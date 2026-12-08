import json

import numpy as np
import pandas as pd
import pytest

from cascadelad.analysis import unk_report as ur

PARAM = r"<\*>|<HEX>|<IP>|.*\d.*"


def test_drain_similarity_same_length():
    assert ur.drain_similarity(["a", "b", "c", "d"], ["a", "b", "x", "y"]) == 0.5


def test_drain_similarity_wildcard():
    # train-side wildcard matches, an unk-side wildcard does not (Drain matches raw lines)
    assert ur.drain_similarity(["a", "b"], ["a", "<*>"]) == 1.0
    assert ur.drain_similarity(["a", "<*>"], ["a", "b"]) == 0.5


def test_drain_similarity_diff_length_zero():
    assert ur.drain_similarity(["a", "b"], ["a", "b", "c"]) == 0.0


def test_literal_similarity_ignores_wildcards():
    assert ur.literal_similarity(["a", "<*>"], ["a", "<*>"]) == 0.5


def test_skeleton_collapses_params():
    toks = ["rank", "0x1f", "<HEX>", "<*>", "done", "r00=<HEX>"]
    assert ur.skeleton(toks, PARAM) == "rank <*> done <*>"


def test_unk_scale_window_share():
    events = [[2, 2, 1], [2, 2, 2], [1, 1, 2], [2, 2, 2]]
    out = ur.unk_scale(events, unk_id=1)
    assert out["windows_with_unk"] == 0.5
    assert out["unk_event_rate"] == pytest.approx(3 / 12)


def test_unk_concentration_top_share():
    out = ur.unk_concentration({"a": 6, "b": 3, "c": 1}, top_ks=[1, 2])
    assert out == {"top1": 0.6, "top2": 0.9}


def test_first_seen_order():
    ids = np.array(["E1", "E2", "E1", "E3", "E2"])
    assert ur.first_seen(ids) == {"E1": 0, "E2": 1, "E3": 3}


def test_nearest_train_template_picks_best():
    train = {"T1": ["a", "b", "c"], "T2": ["a", "x", "y"]}
    best, key = ur.nearest_train_template(["a", "b", "z"], train, ur.drain_similarity)
    assert key == "T1" and best == pytest.approx(2 / 3)


def _write_processed(tmp_path, with_labels=True):
    cols = {"event_ids": [[2, 1]], "line_pos": [[0, 1]], "timestamp": [pd.Timestamp("2005-06-03")]}
    if with_labels:
        cols |= {"label": [1], "line_labels": [[0, 1]], "group_id": ["w0"]}
    for name in ("train", "val", "test"):
        pd.DataFrame(cols).to_parquet(tmp_path / f"{name}.parquet", index=False)
    (tmp_path / "vocab.json").write_text(
        json.dumps(
            {
                "pad_token": "<PAD>",
                "unk_token": "<UNK>",
                "token_to_id": {"<PAD>": 0, "<UNK>": 1, "E1": 2},
            }
        ),
        encoding="utf-8",
    )


def test_unk_report_reads_no_label_columns(tmp_path, monkeypatch):
    _write_processed(tmp_path)
    seen = []
    real = pd.read_parquet

    def spy(path, *args, **kwargs):
        seen.append(kwargs.get("columns"))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    inputs = ur.load_windows(tmp_path)
    assert set(inputs) == {"train", "val", "test"}
    assert seen and all(c is not None for c in seen)
    forbidden = {"label", "line_labels"}
    assert all(forbidden.isdisjoint(c) for c in seen)
    assert all(set(df.columns) == {"event_ids", "line_pos", "timestamp"} for df in inputs.values())
