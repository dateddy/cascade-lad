"""S8-2: windows rendered from line_pos hold the lines of the processed windows."""

import logging
import re
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from cascadelad.data.loaders import get_loader
from cascadelad.data.prepare import SPLITS, load_split, prepare
from cascadelad.verifiers.prompt import render_line_pos

ROOT = Path(__file__).resolve().parents[1]
PROMPT = OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "llm" / "prompt" / "v2.yaml"))
LOG = logging.getLogger("t_llm_window")
NODE = "R02-M1-N0-C:J12-U11"
BGL_LINES = 40
BGL_WINDOW = 4
BGL_ALERTS = {33, 38}  # time ranks, both in test windows


def make_cfg(tmp_path: Path, dataset: str, parser: str) -> dict:
    load = lambda *p: OmegaConf.load(ROOT / "configs" / Path(*p))  # noqa: E731
    cfg = OmegaConf.create(
        {
            "dataset": load("dataset", f"{dataset}.yaml"),
            "parser": load("parser", f"{parser}.yaml"),
            "split": load("split", "chrono.yaml"),
            "vocab": load("vocab", "default.yaml"),
            "paths": {"processed_dir": str(tmp_path / "processed")},
        }
    )
    cfg.dataset.raw_dir = str(tmp_path / "raw")
    cfg.parser.parsed_dir = str(tmp_path / "parsed")
    (tmp_path / "raw").mkdir()
    return OmegaConf.to_container(cfg, resolve=True)


def bgl_rows() -> list[tuple[int, str, str]]:
    """(second, label, content) in file order; the file is not in time order, and every second
    is shared by two lines, so the order of ties matters too."""
    rows = []
    for i in range(BGL_LINES):
        rank = i * 7 % BGL_LINES
        alert = rank in BGL_ALERTS
        text = "ALERT data TLB error interrupt" if alert else "cache parity error corrected"
        rows.append((rank // 2, "KERNDTLB" if alert else "-", f"{text} at 0x{i:04x}"))
    return rows


def bgl_setup(tmp_path: Path) -> tuple[dict, list[tuple[int, str, str]]]:
    cfg = make_cfg(tmp_path, "bgl", "drain_bgl")
    cfg["dataset"]["grouping"].update(size=BGL_WINDOW, step=BGL_WINDOW)
    rows = bgl_rows()
    lines = [
        f"{label} {1117838570 + sec} 2005.06.03 {NODE} 2005-06-03-15.42.{sec:02d}.000000 {NODE} "
        f"RAS KERNEL INFO {content}\n"
        for sec, label, content in rows
    ]
    (tmp_path / "raw" / "BGL.log").write_text("".join(lines), encoding="utf-8")
    return cfg, rows


def processed_windows(cfg: dict) -> pd.DataFrame:
    out = prepare(cfg, LOG)
    return pd.concat([load_split(out, s) for s in SPLITS], ignore_index=True)


def rendered_contents(rendered) -> list[str]:
    return [line.split(": ", 1)[1] for line in rendered.text.split("\n")]


def test_s8_2_bgl_window_matches_processed_when_timestamps_out_of_order(tmp_path):
    """S8-2: the text is that of the processed window, not of the same raw line numbers."""
    cfg, rows = bgl_setup(tmp_path)
    windows = processed_windows(cfg)
    content = get_loader("bgl", cfg["dataset"]).load()["content"]
    in_time_order = [c for _, _, c in sorted(rows, key=lambda row: row[0])]  # stable sort

    assert len(windows) == BGL_LINES // BGL_WINDOW
    assert windows["label"].sum() == len(BGL_ALERTS)
    n_differs = 0
    for w in windows.itertuples():
        first = int(w.group_id[1:]) * BGL_WINDOW
        rendered = render_line_pos(w.line_pos, content, PROMPT)
        got = rendered_contents(rendered)
        assert got == in_time_order[first : first + BGL_WINDOW]
        assert [int(c.startswith("ALERT")) for c in got] == w.line_labels
        assert rendered.line_pos == [[p] for p in w.line_pos]
        n_differs += got != [rows[p][2] for p in w.line_pos]
    assert n_differs == len(windows)  # reading BGL.log by line number would be wrong everywhere


def test_s8_2_hdfs_window_matches_processed_with_dropped_and_multi_block_lines(tmp_path):
    """S8-2: HDFS lines without a block are skipped, lines with two serve both sessions."""
    cfg = make_cfg(tmp_path, "hdfs", "drain")
    cfg["dataset"]["label_file"] = "anomaly_label.csv"
    rows = []
    for k in reversed(range(10)):  # the file runs backwards in time
        rows.append((f"{k:02d}0030", f"Deleting block blk_{k} file x"))
        rows.append((f"{k:02d}0020", "heartbeat without any block id"))
        rows.append((f"{k:02d}0010", f"Received block blk_{k} of size 5"))
    rows.append(("090015", "Moved blk_8 next to blk_9"))
    raw = tmp_path / "raw"
    (raw / "HDFS.log").write_text(
        "".join(f"081109 {t} 1 INFO dfs.DataNode: {c}\n" for t, c in rows), encoding="utf-8"
    )
    labels = "".join(f"blk_{k},Normal\n" for k in range(10))
    (raw / "anomaly_label.csv").write_text("BlockId,Label\n" + labels, encoding="utf-8")

    windows = processed_windows(cfg)
    content = get_loader("hdfs", cfg["dataset"]).load()["content"]
    in_time_order = [c for _, c in sorted(rows, key=lambda row: row[0])]
    texts = {}
    for w in windows.itertuples():
        got = rendered_contents(render_line_pos(w.line_pos, content, PROMPT))
        assert got == [c for c in in_time_order if w.group_id in re.findall(r"blk_\d+", c)]
        texts[w.group_id] = got
    assert "Moved blk_8 next to blk_9" in texts["blk_8"]
    assert "Moved blk_8 next to blk_9" in texts["blk_9"]


def test_s8_2_repeats_map_to_all_line_pos():
    """S8-2: a collapsed line maps to every stream position it stands for."""
    content = pd.Series(["x", "A", "B", "A", "A"])
    rendered = render_line_pos([1, 3, 4, 2], content, PROMPT)
    assert rendered.text == "1: A [×3]\n2: B"
    assert rendered.line_map == [[0, 1, 2], [3]]
    assert rendered.line_pos == [[1, 3, 4], [2]]


@pytest.mark.parametrize("line_pos", [[-1], [0, 3]])
def test_s8_2_bad_line_pos_or_index_raises(line_pos):
    """S8-2: positions outside the frame and a reordered frame raise instead of misreading."""
    content = pd.Series(["a", "b", "c"])
    with pytest.raises(ValueError, match="line_pos outside"):
        render_line_pos(line_pos, content, PROMPT)
    with pytest.raises(ValueError, match="index"):
        render_line_pos([0], content.iloc[::-1], PROMPT)
