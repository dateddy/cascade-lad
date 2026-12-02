import json
import logging
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from cascadelad.data import prepare as prepare_mod
from cascadelad.data.loaders import get_loader
from cascadelad.data.loaders.base import LOADER_STATS
from cascadelad.data.prepare import (
    LIST_COLUMNS,
    OUT_COLUMNS,
    SPLITS,
    anomaly_count,
    load_split,
    prepare,
    processed_key,
    unk_rate_label,
)
from cascadelad.data.vocab import Vocab

ROOT = Path(__file__).resolve().parents[1]
ANOMALOUS = {"blk_2", "blk_8"}  # blk_2 sits fully in train, blk_8 in test


def write_raw(raw: Path) -> None:
    """10 blocks, block k starts at hour k. blk_6 (last train candidate) ends in hour 7, i.e.
    after the first val block starts, so it is purged. blk_9 (test) has a template train lacks."""
    rows = []
    for k in range(10):
        end_hour = 7 if k == 6 else k
        rows.append((f"{k:02d}0000", f"Received block blk_{k} of size 5 from /10.0.0.{k}"))
        if k == 9:
            rows.append((f"{k:02d}0010", f"completely unrelated message here now blk_{k}"))
        rows.append((f"{end_hour:02d}0030", f"Deleting block blk_{k} file x"))
    rows.sort(key=lambda r: r[0])
    log = "".join(f"081109 {t} 1 INFO dfs.DataNode: {c}\n" for t, c in rows)
    raw.mkdir(parents=True)
    (raw / "HDFS.log").write_text(log, encoding="utf-8")
    labels = "BlockId,Label\n" + "".join(
        f"blk_{k},{'Anomaly' if f'blk_{k}' in ANOMALOUS else 'Normal'}\n" for k in range(10)
    )
    (raw / "anomaly_label.csv").write_text(labels, encoding="utf-8")


def make_cfg(tmp_path: Path) -> dict:
    raw = tmp_path / "raw"
    write_raw(raw)
    load = lambda *p: OmegaConf.load(ROOT / "configs" / Path(*p))  # noqa: E731
    cfg = OmegaConf.create(
        {
            "dataset": load("dataset", "hdfs.yaml"),
            "parser": load("parser", "drain.yaml"),
            "split": load("split", "chrono.yaml"),
            "vocab": load("vocab", "default.yaml"),
            "paths": {"processed_dir": str(tmp_path / "processed")},
        }
    )
    cfg.dataset.raw_dir = str(raw)
    cfg.dataset.label_file = "anomaly_label.csv"
    cfg.parser.parsed_dir = str(tmp_path / "parsed")
    return OmegaConf.to_container(cfg, resolve=True)


def test_outputs_leakage_and_vocab(tmp_path, caplog):
    cfg = make_cfg(tmp_path)
    logger = logging.getLogger("test_prepare")
    caplog.set_level(logging.INFO, logger="test_prepare")
    out = prepare(cfg, logger)

    assert sorted(p.name for p in out.iterdir()) == [
        "meta.json",
        "test.parquet",
        "train.parquet",
        "val.parquet",
        "vocab.json",
    ]
    train, val, test = (load_split(out, s) for s in ("train", "val", "test"))
    for df in (train, val, test):
        assert list(df.columns) == [
            "group_id",
            "event_ids",
            "timestamp",
            "label",
            "line_labels",
            "line_pos",
        ]

    assert set(train["group_id"]) == {
        "blk_0",
        "blk_1",
        "blk_3",
        "blk_4",
        "blk_5",
    }  # 2 dropped, 6 purged
    assert list(val["group_id"]) == ["blk_7"]
    assert list(test["group_id"]) == ["blk_8", "blk_9"]
    assert (train["label"] == 0).all()
    assert train["timestamp"].max() < test["timestamp"].min()

    vocab = Vocab.from_json(out / "vocab.json")
    train_events = {e for ids in train["event_ids"] for e in ids}
    assert train_events <= set(vocab.token_to_id.values())
    assert vocab.unk_id not in train_events
    test_ids = [e for ids in test["event_ids"] for e in ids]
    assert vocab.unk_id in test_ids  # blk_9's unseen template

    text = caplog.text
    for needle in (
        "[data]",
        "groups train: 5",
        "purged train: 1",
        "train anomalous dropped: 1",
        "vocab size:",
        "test unk rate:",
        "processed cache: miss",
        "fit_on: stream",
        "max_lines: all",
    ):
        assert needle in text, needle


def test_second_run_is_cache_hit_without_loading(tmp_path, monkeypatch, caplog):
    cfg = make_cfg(tmp_path)
    logger = logging.getLogger("test_prepare_hit")
    caplog.set_level(logging.INFO, logger="test_prepare_hit")
    first = prepare(cfg, logger)
    miss_unk = [ln for ln in caplog.text.splitlines() if "test unk rate:" in ln]

    def boom(*args, **kwargs):
        raise AssertionError("loader called on processed cache hit")

    monkeypatch.setattr(prepare_mod, "get_loader", boom)
    caplog.clear()
    assert prepare(cfg, logger) == first
    assert "processed cache: hit" in caplog.text
    assert "parse cache: not run" in caplog.text
    assert "fit_on: stream" in caplog.text
    assert "max_lines: all" in caplog.text
    assert "groups train: 5" in caplog.text
    for name in ("purged train", "purged val", "train anomalous dropped"):
        assert f"{name} (from build):" in caplog.text
    assert "vocab size:" in caplog.text
    assert [ln for ln in caplog.text.splitlines() if "test unk rate:" in ln] == miss_unk
    assert json.loads((first / "meta.json").read_text())["key"] == processed_key(cfg)


def test_key_ignores_parsed_dir_but_not_split(tmp_path):
    cfg = make_cfg(tmp_path)
    key = processed_key(cfg)
    other_dir = {**cfg, "parser": {**cfg["parser"], "parsed_dir": "elsewhere"}}
    assert processed_key(other_dir) == key
    other_split = {**cfg, "split": {**cfg["split"], "train_ratio": 0.6, "test_ratio": 0.3}}
    assert processed_key(other_split) != key


def edit_raw(cfg: dict, name: str, old: str, new: str, *, last: bool = False) -> None:
    path = Path(cfg["dataset"]["raw_dir"]) / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    if last:
        head, _, tail = text.rpartition(old)
        text = head + new + tail
    else:
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")


def test_key_changes_with_data_code(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    key = processed_key(cfg)
    monkeypatch.setattr(prepare_mod, "source_hash", lambda: "other-code")
    assert processed_key(cfg) != key


def test_key_changes_with_drain3_version(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    key = processed_key(cfg)
    monkeypatch.setattr(prepare_mod, "drain3_version", lambda: "0.0.0-other")
    assert processed_key(cfg) != key


def test_key_changes_when_raw_log_edited_or_truncated(tmp_path):
    cfg = make_cfg(tmp_path)
    key = processed_key(cfg)
    edit_raw(cfg, "HDFS.log", "size 5", "size 6")  # same length, different bytes
    edited = processed_key(cfg)
    assert edited != key
    log = Path(cfg["dataset"]["raw_dir"]) / "HDFS.log"
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    log.write_text("".join(lines[:-1]), encoding="utf-8")
    assert processed_key(cfg) != edited


def test_key_changes_when_label_file_edited(tmp_path):
    cfg = make_cfg(tmp_path)
    key = processed_key(cfg)
    edit_raw(cfg, "anomaly_label.csv", "blk_0,Normal", "blk_0,Anomaly")
    assert processed_key(cfg) != key


def test_key_ignores_lines_past_max_lines(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["dataset"]["max_lines"] = 2
    key = processed_key(cfg)
    edit_raw(cfg, "HDFS.log", "file x", "file y", last=True)  # past line 2
    assert processed_key(cfg) == key
    log = Path(cfg["dataset"]["raw_dir"]) / "HDFS.log"
    with open(log, "a", encoding="utf-8") as f:
        f.write("081109 230000 1 INFO dfs.DataNode: extra line blk_0\n")
    assert processed_key(cfg) == key
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    log.write_text("".join(lines[:3]), encoding="utf-8")  # truncated, first 2 lines kept
    assert processed_key(cfg) == key


def test_key_changes_when_line_within_max_lines_edited(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["dataset"]["max_lines"] = 2
    key = processed_key(cfg)
    log = Path(cfg["dataset"]["raw_dir"]) / "HDFS.log"
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[1] = lines[1].replace("INFO", "WARN", 1)
    log.write_text("".join(lines), encoding="utf-8")
    assert processed_key(cfg) != key


def test_stale_cache_not_reused_after_raw_change(tmp_path, caplog):
    cfg = make_cfg(tmp_path)
    logger = logging.getLogger("test_prepare_stale")
    caplog.set_level(logging.INFO, logger="test_prepare_stale")
    first = prepare(cfg, logger)
    edit_raw(cfg, "HDFS.log", "size 5", "size 6")
    caplog.clear()
    second = prepare(cfg, logger)
    assert second != first
    assert "processed cache: miss" in caplog.text


def test_hit_stats_come_from_files_not_meta(tmp_path, caplog):
    cfg = make_cfg(tmp_path)
    logger = logging.getLogger("test_prepare_meta")
    caplog.set_level(logging.INFO, logger="test_prepare_meta")
    out = prepare(cfg, logger)
    real_vocab = Vocab.from_json(out / "vocab.json").size

    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["stats"].update({"vocab size": 999, "parse cache": "miss", "groups train": 999})
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    caplog.clear()
    prepare(cfg, logger)
    assert f"vocab size: {real_vocab}" in caplog.text
    assert "999" not in caplog.text
    assert "parse cache: not run" in caplog.text
    assert "fit_on: stream" in caplog.text
    assert "parse cache: miss" not in caplog.text


def run_logged(cfg: dict, name: str, caplog) -> str:
    logger = logging.getLogger(name)
    caplog.set_level(logging.INFO, logger=name)
    caplog.clear()
    prepare(cfg, logger)
    return caplog.text


def with_split(cfg: dict, train: float, val: float, test: float) -> dict:
    split = {**cfg["split"], "train_ratio": train, "val_ratio": val, "test_ratio": test}
    return {**cfg, "split": split}


def test_parsing_keeps_content_byte_identical(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    loaded = get_loader(cfg["dataset"]["loader"], cfg["dataset"]).load()
    seen = []
    real = prepare_mod.build_windows

    def spy(lines, *args, **kwargs):
        seen.append(lines)
        return real(lines, *args, **kwargs)

    monkeypatch.setattr(prepare_mod, "build_windows", spy)
    prepare(cfg, logging.getLogger("t_content"))
    assert seen
    for lines in seen:
        assert {"template_id", "template"} <= set(lines.columns)
        assert lines["content"].tolist() == loaded.loc[lines.index, "content"].tolist()


def test_data_log_prints_fit_on_for_both_modes(tmp_path, caplog):
    cfg = make_cfg(tmp_path)
    assert "fit_on: stream" in run_logged(cfg, "t_stream", caplog)
    cfg["parser"]["fit_on"] = "train"
    miss = run_logged(cfg, "t_train", caplog)
    assert "fit_on: train" in miss and "processed cache: miss" in miss
    hit = run_logged(cfg, "t_train", caplog)
    assert "fit_on: train" in hit and "processed cache: hit" in hit


def test_stream_ratio_change_is_parse_cache_hit(tmp_path, caplog):
    cfg = make_cfg(tmp_path)
    assert "parse cache: miss" in run_logged(cfg, "t_s1", caplog)
    other = run_logged(with_split(cfg, 0.5, 0.2, 0.3), "t_s2", caplog)
    assert "processed cache: miss" in other and "parse cache: hit" in other


def test_train_ratio_change_is_parse_cache_miss(tmp_path, caplog):
    cfg = make_cfg(tmp_path)
    cfg["parser"]["fit_on"] = "train"
    assert "parse cache: miss" in run_logged(cfg, "t_t1", caplog)
    assert "parse cache: miss" in run_logged(with_split(cfg, 0.5, 0.2, 0.3), "t_t2", caplog)


def test_line_pos_unique_with_group_id(tmp_path):
    out = prepare(make_cfg(tmp_path), logging.getLogger("t_pos"))
    frames = [load_split(out, s) for s in ("train", "val", "test")]
    keys = []
    for df in frames:
        for gid, ids, pos in zip(df["group_id"], df["event_ids"], df["line_pos"], strict=True):
            assert len(ids) == len(pos) and list(pos) == sorted(pos)
            keys += [(gid, int(p)) for p in pos]
    assert len(keys) == len(set(keys))
    assert len({p for _, p in keys}) == len(keys)  # a position belongs to exactly one block


def read_splits(out: Path) -> dict[str, pd.DataFrame]:
    return {s: load_split(out, s) for s in ("train", "val", "test")}


class FakeLoader:
    """Line-labeled stream: 42 lines, one per minute, single source node."""

    ANOMALOUS_LINES = {5, 33, 37}  # window 1 (train), window 8 (test), window 9 (test)
    label_granularity = "line"

    def __init__(self, n: int = 42) -> None:
        self.n = n
        self.stats: dict[str, int] = {}

    def load(self) -> pd.DataFrame:
        self.stats = {k: 0 for k in LOADER_STATS}
        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2020-01-01", periods=self.n, freq="min"),
                "content": [f"event {i % 3} on node x{i}" for i in range(self.n)],
                "group_id": ["node"] * self.n,
                "label": [int(i in self.ANOMALOUS_LINES) for i in range(self.n)],
            }
        )


def fixed_cfg(tmp_path: Path, monkeypatch) -> dict:
    """10 windows of 4 lines (2 tail lines dropped): train w0..w6, val w7, test w8..w9."""
    cfg = make_cfg(tmp_path)
    cfg["dataset"]["grouping"] = {"mode": "fixed", "size": 4, "step": 4}
    monkeypatch.setattr(prepare_mod, "get_loader", lambda name, ds_cfg: FakeLoader())
    return cfg


def test_fixed_mode_no_window_crosses_split(tmp_path, monkeypatch, caplog):
    """S3-5 in prepare: full windows only, max-of-lines label, no window in two splits."""
    cfg = fixed_cfg(tmp_path, monkeypatch)
    text = run_logged(cfg, "t_fixed", caplog)
    frames = read_splits(prepare(cfg, logging.getLogger("t_f")))
    ids = [set(df["group_id"]) for df in frames.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    for df in frames.values():
        assert (df["event_ids"].map(len) == 4).all()
        assert (df["line_labels"].map(len) == 4).all()
        assert (df["label"] == df["line_labels"].map(max)).all()
    assert len(frames["train"]) == 6  # w1 (anomalous) dropped from 7
    assert frames["test"]["label"].tolist() == [1, 1]
    assert "tail lines dropped: 2" in text
    assert "purged train: 0" in text  # fixed windows are never purged
    assert "grouping: fixed" in text


def test_fixed_mode_val_test_lines_not_before_last_train(tmp_path, monkeypatch):
    """S3-1 (window data): every val/test line comes at or after the last train line."""
    frames = read_splits(prepare(fixed_cfg(tmp_path, monkeypatch), logging.getLogger("t_f1")))
    last_train = max(p for pos in frames["train"]["line_pos"] for p in pos)
    for name in ("val", "test"):
        assert min(p for pos in frames[name]["line_pos"] for p in pos) > last_train


def test_random_mode_end_to_end(tmp_path, caplog):
    cfg = make_cfg(tmp_path)
    cfg["split"].update(mode="random", seed=0)  # what configs/split/random.yaml adds
    text = run_logged(cfg, "t_random", caplog)
    frames = read_splits(prepare(cfg, logging.getLogger("t_random")))
    ids = [g for df in frames.values() for g in df["group_id"]]
    assert len(ids) == len(set(ids))
    assert (frames["train"]["label"] == 0).all() and (frames["val"]["label"] == 0).all()
    assert "split mode: random" in text and "purged train: 0" in text


def test_drop_train_false_fit_on_train_mask_includes_anomalous(tmp_path, monkeypatch, caplog):
    """D-3c69: with dirty train, Drain fits on the anomalous train block's lines too."""
    cfg = make_cfg(tmp_path)
    cfg["parser"]["fit_on"] = "train"
    cfg["split"]["drop_train_anomalies"] = False
    masks = []
    real = prepare_mod.parse_lines

    def spy(contents, parser_cfg, fit_mask=None):
        masks.append((contents, fit_mask))
        return real(contents, parser_cfg, fit_mask)

    monkeypatch.setattr(prepare_mod, "parse_lines", spy)
    text = run_logged(cfg, "t_dirty", caplog)
    contents, mask = masks[0]
    fitted = [c for c, m in zip(contents, mask, strict=True) if m]
    assert any("blk_2 " in c or c.endswith("blk_2") for c in fitted)  # blk_2 is anomalous
    assert "train anomalous kept: 1" in text and "train anomalous dropped: 0" in text
    train = read_splits(prepare(cfg, logging.getLogger("t_dirty")))["train"]
    assert set(train["group_id"]) >= {"blk_2"}


def test_fixed_grouping_with_group_labeled_loader_raises(tmp_path, monkeypatch):
    """A window label = max of broadcast session labels is meaningless; fail before loading."""
    cfg = make_cfg(tmp_path)
    cfg["dataset"]["grouping"] = {"mode": "fixed", "size": 4, "step": 4}
    real_get_loader = prepare_mod.get_loader

    def get_loader_no_load(name, ds_cfg):
        loader = real_get_loader(name, ds_cfg)
        assert loader.label_granularity == "group"

        def boom():
            raise AssertionError("load() called before the guard")

        loader.load = boom
        return loader

    monkeypatch.setattr(prepare_mod, "get_loader", get_loader_no_load)
    with pytest.raises(ValueError, match="fixed.*label_granularity.*group"):
        prepare(cfg, logging.getLogger("t_guard"))


def test_unknown_grouping_mode_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["dataset"]["grouping"] = {"mode": "sliding"}
    with pytest.raises(ValueError, match="unknown grouping mode"):
        prepare(cfg, logging.getLogger("t_bad"))


def test_output_has_line_labels(tmp_path):
    frames = read_splits(prepare(make_cfg(tmp_path), logging.getLogger("t_ll")))
    for df in frames.values():
        for label, line_labels, ids in zip(
            df["label"], df["line_labels"], df["event_ids"], strict=True
        ):
            assert len(line_labels) == len(ids)
            assert set(line_labels) == {label}  # HDFS: block label on every line


def logged(text: str, name: str) -> str:
    """Value of the last `name: value` line in a log text."""
    lines = [ln for ln in text.splitlines() if f"{name}:" in ln]
    assert lines, name
    return lines[-1].split(f"{name}:", 1)[1].strip()


def test_data_log_prints_counts_and_percent_per_split(tmp_path, caplog):
    """S3-7: absolute anomaly count and percentage for every split."""
    cfg = make_cfg(tmp_path)
    text = run_logged(cfg, "t_counts", caplog)
    frames = read_splits(prepare(cfg, logging.getLogger("t_counts")))
    for name, df in frames.items():
        n = int(df["label"].sum())
        assert logged(text, f"anomalies {name}") == f"{n} ({100 * n / len(df):.2f}%)"
        assert logged(text, f"groups {name}") == str(len(df))
    assert logged(text, "anomalies test") == "1 (50.00%)"  # blk_8 of blk_8, blk_9
    assert logged(text, "anomalies train") == "0 (0.00%)"


def test_anomaly_count_format():
    assert anomaly_count(pd.Series([0, 1, 1, 0])) == "2 (50.00%)"
    assert anomaly_count(pd.Series([0, 0, 0])) == "0 (0.00%)"
    assert anomaly_count(pd.Series([], dtype="int8")) == "0 (n/a)"


def test_logged_test_unk_rate_matches_recount(tmp_path, caplog):
    """S3-6: the printed test unk rate equals a recount on the written test parquet."""
    cfg = make_cfg(tmp_path)
    text = run_logged(cfg, "t_unk", caplog)
    out = prepare(cfg, logging.getLogger("t_unk"))
    vocab = Vocab.from_json(out / "vocab.json")
    assert vocab.token_to_id[vocab.pad_token] == 0 and vocab.token_to_id[vocab.unk_token] == 1
    ids = [e for seq in load_split(out, "test")["event_ids"] for e in seq]
    assert logged(text, "test unk rate") == f"{ids.count(vocab.unk_id) / len(ids):.4f}"


def test_data_log_prints_loader_counts_miss_and_hit(tmp_path, caplog):
    """D-109c, D-eac4: loader counts reach [data]; a hit reprints them from meta.json."""
    cfg = make_cfg(tmp_path)
    log = Path(cfg["dataset"]["raw_dir"]) / "HDFS.log"
    extra = b"081109 235959 1 INFO dfs.DataNode: heartbeat without any id\n"
    log.write_bytes(log.read_bytes().replace(b"size 5", b"size\xff5", 1) + extra)

    miss = run_logged(cfg, "t_lc", caplog)
    assert logged(miss, "decode errors") == "1"
    assert logged(miss, "dropped lines (no group id)") == "1"
    hit = run_logged(cfg, "t_lc", caplog)
    assert "processed cache: hit" in hit
    assert logged(hit, "decode errors (from build)") == "1"
    assert logged(hit, "dropped lines (no group id) (from build)") == "1"


def test_unk_rate_label_empty_is_na():
    assert unk_rate_label([], unk_id=1) == "n/a"
    assert unk_rate_label([[], []], unk_id=1) == "n/a"


def test_unk_rate_label_value():
    assert unk_rate_label([[1, 2], [3, 1, 1]], unk_id=1) == "0.6000"
    assert unk_rate_label([[2, 3]], unk_id=1) == "0.0000"


def test_empty_test_split_prints_na_on_hit(tmp_path, caplog):
    """D-e14d point 5: no test events prints n/a, not ZeroDivisionError.

    split_groups never gives an empty test split (it raises first), so the cached test.parquet
    is emptied by hand; the miss path shares unk_rate_label (unit tests above).
    """
    cfg = make_cfg(tmp_path)
    out = prepare(cfg, logging.getLogger("t_empty"))
    test_path = out / "test.parquet"
    pd.read_parquet(test_path).iloc[0:0].to_parquet(test_path, index=False)
    hit = run_logged(cfg, "t_empty", caplog)
    assert "processed cache: hit" in hit and logged(hit, "test unk rate") == "n/a"
    assert logged(hit, "anomalies test") == "0 (n/a)"


def test_hit_stats_counts_match_miss_stats(tmp_path, caplog):
    cfg = make_cfg(tmp_path)
    miss = run_logged(cfg, "t_hm", caplog)
    hit = run_logged(cfg, "t_hm", caplog)
    assert "processed cache: hit" in hit
    for name in ("train", "val", "test"):
        assert logged(hit, f"anomalies {name}") == logged(miss, f"anomalies {name}")
    for name in (
        "decode errors",
        "dropped lines (no group id)",
        "train anomalous kept",
        "val anomalous dropped",
        "tail lines dropped",
    ):
        assert logged(hit, f"{name} (from build)") == logged(miss, name)


def test_max_lines_default_is_all_and_dev_slice_is_100k():
    """D-346d: hdfs.yaml reads all lines; only the dev experiment sets the 100k smoke slice."""
    dataset = OmegaConf.load(ROOT / "configs" / "dataset" / "hdfs.yaml")
    dev = OmegaConf.load(ROOT / "configs" / "experiment" / "prepare_hdfs_dev.yaml")
    assert dataset.max_lines is None
    assert dev.dataset.max_lines == 100000
    assert {"override /dataset": "hdfs"} in OmegaConf.to_container(dev.defaults)


def test_data_log_prints_max_lines_slice(tmp_path, caplog):
    """D-346d: a smoke-slice run says so in [data], on miss and on hit."""
    cfg = make_cfg(tmp_path)
    cfg["dataset"]["max_lines"] = 1000
    assert "max_lines: 1000" in run_logged(cfg, "t_ml_miss", caplog)
    hit = run_logged(cfg, "t_ml_hit", caplog)
    assert "processed cache: hit" in hit and "max_lines: 1000" in hit


# --- load_split (D-c9f0) ---------------------------------------------------------------------


def test_load_split_list_columns_are_int_lists(tmp_path):
    out = prepare(make_cfg(tmp_path), logging.getLogger("t_ls1"))
    for name in SPLITS:
        df = load_split(out, name)
        for col in LIST_COLUMNS:
            for cell in df[col]:
                assert type(cell) is list
                assert all(type(v) is int for v in cell)


def test_load_split_pad_appends(tmp_path):
    """Regression: a numpy cell makes `ids + [0, 0]` add elementwise instead of padding."""
    out = prepare(make_cfg(tmp_path), logging.getLogger("t_ls2"))
    ids = load_split(out, "train")["event_ids"].iloc[0]
    padded = ids + [0, 0]
    assert len(padded) == len(ids) + 2
    assert padded[-2:] == [0, 0]


def test_load_split_bad_name_raises(tmp_path):
    with pytest.raises(ValueError, match="dev"):
        load_split(tmp_path, "dev")


def test_load_split_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.parquet"):
        load_split(tmp_path, "train")


def test_load_split_missing_column_raises(tmp_path):
    out = prepare(make_cfg(tmp_path), logging.getLogger("t_ls3"))
    pd.read_parquet(out / "val.parquet").drop(columns=["line_labels"]).to_parquet(
        tmp_path / "val.parquet", index=False
    )
    with pytest.raises(ValueError, match="line_labels"):
        load_split(tmp_path, "val")


def test_load_split_order_matches_read_parquet(tmp_path):
    out = prepare(make_cfg(tmp_path), logging.getLogger("t_ls4"))
    for name in SPLITS:
        raw = pd.read_parquet(out / f"{name}.parquet")
        df = load_split(out, name)
        assert list(df.columns) == OUT_COLUMNS
        assert df["group_id"].tolist() == raw["group_id"].tolist()
        assert df["timestamp"].tolist() == raw["timestamp"].tolist()
