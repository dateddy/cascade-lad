import logging
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from cascadelad.data.grouping import build_windows
from cascadelad.data.loaders import get_loader
from cascadelad.data.prepare import group_lines, load_split, prepare

ROOT = Path(__file__).resolve().parents[1]
NODE = "R02-M1-N0-C:J12-U11"


def write_bgl(raw: Path, n: int, anomalous: set[int]) -> None:
    """n lines, one per second; line i is an alert when i is in `anomalous`."""
    rows = []
    for i in range(n):
        sec = i % 60
        minute = (i // 60) % 60
        hour = i // 3600
        time = f"2005-06-03-{hour:02d}.{minute:02d}.{sec:02d}.000000"
        label = "KERNDTLB" if i in anomalous else "-"
        content = f"instruction cache parity error corrected {i % 3} at 0x{i:04x}"
        rows.append(
            f"{label} {1117838570 + i} 2005.06.03 {NODE} {time} {NODE} RAS KERNEL INFO {content}"
        )
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "BGL.log").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_cfg(tmp_path: Path, n: int, anomalous: set[int]) -> dict:
    raw = tmp_path / "raw"
    write_bgl(raw, n, anomalous)
    load = lambda *p: OmegaConf.load(ROOT / "configs" / Path(*p))  # noqa: E731
    cfg = OmegaConf.create(
        {
            "dataset": load("dataset", "bgl.yaml"),
            "parser": load("parser", "drain_bgl.yaml"),
            "split": load("split", "chrono.yaml"),
            "vocab": load("vocab", "default.yaml"),
            "paths": {"processed_dir": str(tmp_path / "processed")},
        }
    )
    cfg.dataset.raw_dir = str(raw)
    cfg.parser.parsed_dir = str(tmp_path / "parsed")
    return OmegaConf.to_container(cfg, resolve=True)


def windows_of(cfg: dict) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    lines = get_loader("bgl", cfg["dataset"]).load()
    grouped, n_tail, label_rule, _ = group_lines(lines, cfg["dataset"]["grouping"])
    return grouped, n_tail, build_windows(grouped, "content", label_rule=label_rule)


def test_bgl_250_lines_two_windows_tail_dropped(tmp_path):
    cfg = make_cfg(tmp_path, 250, set())
    grouped, n_tail, windows = windows_of(cfg)
    assert n_tail == 50
    assert len(grouped) == 200
    assert len(windows) == 2
    assert windows["line_labels"].map(len).tolist() == [100, 100]


def test_bgl_window_label_is_max_of_lines(tmp_path):
    # alert in window 0 (line 7); the alert at line 230 is in the dropped tail
    cfg = make_cfg(tmp_path, 250, {7, 230})
    _, _, windows = windows_of(cfg)
    assert windows["label"].tolist() == [1, 0]
    assert (windows["label"] == windows["line_labels"].map(max)).all()
    assert sum(windows["line_labels"].iloc[0]) == 1


def test_bgl_prepare_end_to_end_logs_tail(tmp_path, caplog):
    """1,050 lines = 10 windows + 50 tail lines: train w0..w6, val w7, test w8..w9."""
    cfg = make_cfg(tmp_path, 1050, {5, 950})  # w0 (train) and w9 (test)
    logger = logging.getLogger("t_bgl_prepare")
    caplog.set_level(logging.INFO, logger="t_bgl_prepare")
    out = prepare(cfg, logger)
    assert "tail lines dropped: 50" in caplog.text
    train, val, test = (load_split(out, s) for s in ("train", "val", "test"))
    assert len(test) == 2
    assert test["label"].tolist() == [0, 1]
    assert len(train) == 6 and len(val) == 1  # anomalous w0 dropped from train
    assert train["label"].sum() == 0
    assert (test["line_labels"].map(len) == 100).all()
