from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from cascadelad.data.loaders import get_loader

LOG = """\
081109 203518 35 INFO dfs.FSNamesystem: BLOCK* allocate blk_-100 to node
081109 203519 36 INFO dfs.DataNode$PacketResponder: Received block blk_200 of size 5
081109 203520 37 WARN dfs.FSNamesystem: replicate blk_-100 and blk_200 now
081109 203521 38 INFO dfs.DataNode: heartbeat without any id
081109 203522 39 INFO dfs.DataNode: Deleting block blk_300 file x
081109 203523 40 INFO dfs.DataNode: again blk_-100
"""
LABELS = "BlockId,Label\nblk_-100,Anomaly\nblk_200,Normal\nblk_300,Normal\n"


def make_cfg(tmp_path: Path, log: str = LOG, labels: str = LABELS, **overrides):
    (tmp_path / "HDFS.log").write_text(log, encoding="utf-8")
    (tmp_path / "anomaly_label.csv").write_text(labels, encoding="utf-8")
    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs" / "dataset" / "hdfs.yaml")
    cfg.raw_dir = str(tmp_path)
    cfg.label_file = "anomaly_label.csv"  # flat fixture layout; the real config uses preprocessed/
    cfg.update(overrides)
    return OmegaConf.to_container(cfg, resolve=True)


def load(tmp_path: Path, **overrides) -> pd.DataFrame:
    cfg = make_cfg(tmp_path, **overrides)
    return get_loader("hdfs", cfg).load()


RECEIVING = "Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106"
UNORDERED_LOG = """\
081109 203530 1 INFO dfs.DataNode: late blk_1 first
081109 203520 2 INFO dfs.DataNode: early blk_1 second
081109 203520 3 INFO dfs.DataNode: early blk_1 third
"""


def test_s1_1_dtypes(tmp_path):
    df = load(tmp_path)
    assert list(df.columns) == ["timestamp", "content", "group_id", "label"]
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert pd.api.types.is_string_dtype(df["content"])
    assert pd.api.types.is_string_dtype(df["group_id"])
    assert str(df["label"].dtype) == "int8"
    assert set(df["label"]) <= {0, 1}


def test_s1_2_group_granularity_broadcast(tmp_path):
    assert get_loader("hdfs", make_cfg(tmp_path)).label_granularity == "group"
    df = load(tmp_path)
    assert (df["group_id"] == "blk_-100").sum() == 3
    assert df.groupby("group_id")["label"].nunique().eq(1).all()
    assert df.loc[df["group_id"] == "blk_-100", "label"].eq(1).all()
    assert df.loc[df["group_id"] != "blk_-100", "label"].eq(0).all()


def test_s1_3_content_keeps_parameters(tmp_path):
    log = f"081109 203518 35 INFO dfs.DataNode$DataXceiver: {RECEIVING}\n"
    labels = "BlockId,Label\nblk_-1608999687919862906,Normal\n"
    df = load(tmp_path, log=log, labels=labels)
    assert df["content"].iloc[0] == RECEIVING
    assert "blk_-1608999687919862906" in df["content"].iloc[0]
    assert "10.250.19.102:54106" in df["content"].iloc[0]


def test_s1_4_sorted_stable(tmp_path):
    df = load(tmp_path, log=UNORDERED_LOG, labels="BlockId,Label\nblk_1,Normal\n")
    assert df["timestamp"].is_monotonic_increasing
    assert df["content"].tolist() == [
        "early blk_1 second",
        "early blk_1 third",
        "late blk_1 first",
    ]
    assert df.index.tolist() == [0, 1, 2]


def test_s1_4_max_lines_and_extra_rows_logged(tmp_path, caplog):
    with caplog.at_level("INFO", logger="cascadelad.data.loaders.hdfs"):
        df = load(tmp_path, max_lines=3)
    assert len(df) == 4  # 3 raw lines read, one of them has two block ids
    assert "read 3 raw lines, 4 rows (1 extra from multi-block lines)" in caplog.text

    caplog.clear()
    with caplog.at_level("INFO", logger="cascadelad.data.loaders.hdfs"):
        load(tmp_path)
    # 6 raw lines, one without a block id: 5 usable lines give 6 rows
    assert "read 6 raw lines, 6 rows (1 extra from multi-block lines)" in caplog.text


def test_columns_header_and_timestamp(tmp_path):
    df = load(tmp_path)
    assert list(df.columns) == ["timestamp", "content", "group_id", "label"]
    assert df["content"].iloc[0] == "BLOCK* allocate blk_-100 to node"
    assert df["timestamp"].iloc[0] == pd.Timestamp("2008-11-09 20:35:18")


def test_multi_block_line_gives_two_rows_and_no_block_line_dropped(tmp_path):
    df = load(tmp_path)
    assert (df["content"] == "replicate blk_-100 and blk_200 now").sum() == 2
    assert not df["content"].str.contains("heartbeat").any()
    assert len(df) == 6


def test_labels_are_joined(tmp_path):
    df = load(tmp_path)
    by_block = df.groupby("group_id")["label"].first().to_dict()
    assert by_block == {"blk_-100": 1, "blk_200": 0, "blk_300": 0}


def test_max_lines_keeps_first_lines_only(tmp_path):
    df = load(tmp_path, max_lines=3)
    assert set(df["group_id"]) == {"blk_-100", "blk_200"}
    assert len(df) == 4


def test_same_block_twice_in_one_line_gives_one_row(tmp_path):
    """D-bd28: a line naming one block twice is one row, not two."""
    log = "081109 203522 39 INFO dfs.DataNode: Deleting block blk_300 file /mnt/blk_300\n"
    df = load(tmp_path, log=log, labels="BlockId,Label\nblk_300,Normal\n")
    assert len(df) == 1
    assert df["group_id"].tolist() == ["blk_300"]


def test_hdfs_stats_report_dropped_lines(tmp_path):
    loader = get_loader("hdfs", make_cfg(tmp_path))
    loader.load()
    assert loader.stats["dropped lines (no group id)"] == 1  # the heartbeat line in LOG
    assert loader.stats["decode errors"] == 0


def test_crlf_line_endings_stripped(tmp_path):
    """D-eac4: bytes written with CRLF, so the test means the same on every OS."""
    cfg = make_cfg(tmp_path)
    (tmp_path / "HDFS.log").write_bytes(LOG.replace("\n", "\r\n").encode("utf-8"))
    df = get_loader("hdfs", cfg).load()
    assert len(df) == 6
    assert not df["content"].str.endswith("\r").any()
    assert not df["content"].str.contains("\r").any()


def test_invalid_byte_counted_as_decode_error(tmp_path):
    cfg = make_cfg(tmp_path)
    bad = b"081109 203524 41 INFO dfs.DataNode: Deleting block blk_300 bad\xff byte\n"
    (tmp_path / "HDFS.log").write_bytes(LOG.encode("utf-8") + bad)
    loader = get_loader("hdfs", cfg)
    df = loader.load()
    assert loader.stats["decode errors"] == 1
    assert len(df) == 7  # the line is kept with the replacement character
    assert chr(0xFFFD) in df["content"].iloc[-1]


def test_duplicate_block_id_in_labels_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    rows = "".join(f"blk_{k},Normal\n" for k in (5, 4, 3, 2))
    (tmp_path / "anomaly_label.csv").write_text("BlockId,Label\n" + rows + rows, encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"4 duplicate block ids in label file, e\.g\. \['blk_2', 'blk_3', 'blk_4'\]",
    ):
        get_loader("hdfs", cfg).load()


def test_label_outside_label_map_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    (tmp_path / "anomaly_label.csv").write_text(
        "BlockId,Label\nblk_-100,Anomaly\nblk_200,Weird\nblk_300,\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="outside label_map") as exc:
        get_loader("hdfs", cfg).load()
    assert "Weird" in str(exc.value) and "nan" in str(exc.value)


def test_unlabeled_block_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    (tmp_path / "anomaly_label.csv").write_text("BlockId,Label\nblk_-100,Anomaly\n")
    with pytest.raises(ValueError, match="no label"):
        get_loader("hdfs", cfg).load()


def test_malformed_line_raises_with_line_number(tmp_path):
    cfg = make_cfg(tmp_path)
    (tmp_path / "HDFS.log").write_text(LOG + "garbage line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 7"):
        get_loader("hdfs", cfg).load()
