"""S8-4: window selection and prompt building without labels."""

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from cascadelad.data.loaders import base
from cascadelad.verifiers import windows as w

ROOT = Path(__file__).resolve().parents[1]
PROMPT = OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "llm" / "prompt" / "v2.yaml"))


def fake_prompts(n):
    """Lengths repeat (ties) and do not follow the window order."""
    return [
        w.WindowPrompt(f"w{i:09d}", [{"role": "user", "content": "x" * (1 + i * 37 % 200)}], 1)
        for i in range(n)
    ]


def ids(prompts):
    return [p.window_id for p in prompts]


def test_s8_4_select_reproducible_150_distinct():
    prompts = fake_prompts(1000)
    first = ids(w.select_smoke(prompts, 50, 100, seed=0))
    assert len(first) == len(set(first)) == 150
    assert first == sorted(first)
    assert ids(w.select_smoke(prompts[::-1], 50, 100, seed=0)) == first  # input order is irrelevant
    assert ids(w.select_smoke(prompts, 50, 100, seed=1)) != first


def test_s8_4_select_takes_longest():
    prompts = fake_prompts(1000)
    longest = sorted(prompts, key=lambda p: (-p.chars, p.window_id))[:50]
    assert set(ids(longest)) <= set(ids(w.select_smoke(prompts, 50, 100, seed=0)))
    assert ids(w.select_smoke(prompts, 50, 0, seed=0)) == sorted(ids(longest))


def test_s8_4_too_few_windows_raises():
    assert len(w.select_smoke(fake_prompts(150), 50, 100, seed=0)) == 150
    with pytest.raises(ValueError, match="149"):
        w.select_smoke(fake_prompts(149), 50, 100, seed=0)


def bgl_cfg(raw_dir, labels):
    """A small BGL log whose lines carry `labels`; size-2 windows, an odd line left over."""
    raw_dir.mkdir()
    node = "R02-M1-N0-C:J12-U11"
    lines = [
        f"{label} {1117838570 + i} 2005.06.03 {node} 2005-06-03-15.42.{i:02d}.000000 {node} "
        f"RAS KERNEL INFO message number {i}\n"
        for i, label in enumerate(labels)
    ]
    (raw_dir / "BGL.log").write_text("".join(lines), encoding="utf-8")
    cfg = OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "dataset" / "bgl.yaml"))
    return {**cfg, "raw_dir": str(raw_dir), "grouping": {"mode": "fixed", "size": 2, "step": 2}}


def test_s8_4_label_never_reaches_prompt(tmp_path):
    """Flipping every label changes nothing after load_content, and no label text shows up."""
    texts = []
    for name, labels in {"normal": ["-"] * 7, "alert": ["KERNDTLB"] * 7}.items():
        cfg = bgl_cfg(tmp_path / name, labels)
        assert base.get_loader("bgl", cfg).load()["label"].sum() == (7 if name == "alert" else 0)
        content = w.load_content(cfg)
        assert isinstance(content, pd.Series) and content.name == "content"
        found = w.fixed_windows(content, cfg["grouping"])
        assert list(found.columns) == w.WINDOW_COLUMNS
        prompts = w.build_prompts(found, content, PROMPT)
        assert not any("KERNDTLB" in m["content"] for p in prompts for m in p.messages)
        texts.append(prompts)
    assert texts[0] == texts[1]
    assert ids(texts[0]) == ["w000000000", "w000000001", "w000000002"]
    assert "1: message number 2\n2: message number 3" in texts[0][1].messages[1]["content"]
    assert texts[0][1].n_lines == 2


def test_s8_4_processed_reads_two_columns(tmp_path, monkeypatch):
    """The label columns of a processed split are not even read from disk."""
    frame = pd.DataFrame(
        {"group_id": ["w1"], "label": [1], "line_labels": [[0, 1]], "line_pos": [[4, 5]]}
    )
    frame.to_parquet(tmp_path / "test.parquet")
    asked = []
    read = pd.read_parquet

    def spy(path, columns=None):
        asked.append(columns)
        return read(path, columns=columns)

    monkeypatch.setattr(w.pd, "read_parquet", spy)
    got = w.processed_windows(tmp_path, "test")
    assert asked == [["group_id", "line_pos"]]
    assert list(got.columns) == ["group_id", "line_pos"]
    assert list(got["line_pos"][0]) == [4, 5]
