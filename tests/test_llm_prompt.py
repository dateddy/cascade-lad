"""Tests for verifier window rendering (S8-2)."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cascadelad.verifiers.prompt import (
    build_messages,
    collapse_repeats,
    render_window,
    strip_headers,
)

ROOT = Path(__file__).resolve().parents[1]
BGL_REGEX = OmegaConf.load(ROOT / "configs" / "dataset" / "bgl.yaml")["line_regex"]
HDFS_REGEX = OmegaConf.load(ROOT / "configs" / "dataset" / "hdfs.yaml")["line_regex"]
PROMPT = OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "llm" / "prompt" / "v1.yaml"))
PROMPT_V2 = OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "llm" / "prompt" / "v2.yaml"))

NODE = "R02-M1-N0-C:J12-U11"


def _bgl(label: str, unix: int, sec: int, text: str) -> str:
    stamp = f"2005-06-03-15.42.{sec:02d}.675872"
    return f"{label} {unix} 2005.06.03 {NODE} {stamp} {NODE} RAS KERNEL INFO {text}"


BGL_LINES = [
    _bgl("-", 1117838570, 50, "instruction cache parity error corrected"),
    _bgl("-", 1117838571, 51, "instruction cache parity error corrected"),
    _bgl("-", 1117838572, 52, "instruction cache parity error corrected"),
    _bgl("-", 1117838573, 53, "generating core.2275"),
    _bgl("-", 1117838574, 54, "data address 0x00544eb8 mapped"),
    _bgl("APPREAD", 1117838575, 55, "ciod: failed to read message prefix"),
]

HDFS_LINES = [
    "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block "
    "blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
    "081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: "
    "/mnt/hadoop/mapred/system/job_77001/job.jar. blk_-1608999687919862906",
]


def _bgl_window():
    return render_window(strip_headers(BGL_LINES, BGL_REGEX), PROMPT)


def test_s8_2_lines_numbered():
    """S8-2: rendered lines are numbered from 1, consecutively."""
    lines = _bgl_window().text.split("\n")
    assert len(lines) == 4
    for number, line in enumerate(lines, start=1):
        assert line.startswith(f"{number}: ")


def test_s8_2_headers_and_timestamps_removed_bgl():
    """S8-2: BGL timestamps and header fields are removed."""
    text = _bgl_window().text
    for banned in ("1117838570", "2005.06.03", "2005-06-03-15.42.50", NODE, "RAS KERNEL INFO"):
        assert banned not in text
    assert not any(line.split(": ", 1)[1].startswith("- ") for line in text.split("\n"))
    assert "APPREAD" not in text


def test_s8_2_headers_removed_hdfs():
    """S8-2: HDFS date, time, pid, level and component are removed."""
    text = render_window(strip_headers(HDFS_LINES, HDFS_REGEX), PROMPT).text
    for banned in ("081109", "203518", " 143 ", "INFO", "dfs.DataNode", "dfs.FSNamesystem"):
        assert banned not in text


def test_s8_2_parameter_values_kept():
    """S8-2: parameter values stay verbatim."""
    bgl_text = _bgl_window().text
    assert "core.2275" in bgl_text
    assert "0x00544eb8" in bgl_text
    hdfs_text = render_window(strip_headers(HDFS_LINES, HDFS_REGEX), PROMPT).text
    assert "blk_-1608999687919862906" in hdfs_text
    assert "10.250.19.102:54106" in hdfs_text


def test_s8_2_consecutive_repeats_collapsed():
    """S8-2: consecutive identical lines become one line ending in [×n]."""
    rendered = _bgl_window()
    first = rendered.text.split("\n")[0]
    assert first == "1: instruction cache parity error corrected [×3]"
    assert rendered.line_map[0] == [0, 1, 2]
    assert rendered.line_map[1] == [3]
    assert "[×" not in rendered.text.split("\n")[1]


def test_s8_2_non_consecutive_repeats_kept():
    """S8-2: A, B, A stay three lines without a marker."""
    assert [r[1] for r in collapse_repeats(["A", "B", "A"])] == [1, 1, 1]
    rendered = render_window(["A", "B", "A"], PROMPT)
    assert rendered.text == "1: A\n2: B\n3: A"


def test_s8_2_unmatched_line_raises():
    """S8-2: a line that does not match the regex raises and names its index."""
    with pytest.raises(ValueError, match="line 1"):
        strip_headers([BGL_LINES[0], "not a log line"], BGL_REGEX)


def test_s8_2_messages_hold_window_once():
    """S8-2: build_messages gives system + user; window text once; braces survive."""
    rendered = render_window(["payload {x} done", "other"], PROMPT)
    messages = build_messages(rendered, PROMPT)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"].count(rendered.text) == 1
    assert "{x}" in messages[1]["content"]
    assert "{window}" not in messages[1]["content"]


def test_s8_2_prompt_config_frozen():
    """S8-2, D-6367: prompt v1 is frozen, with one {window} and all three verdict labels."""
    assert PROMPT["frozen"] is True
    assert PROMPT["user"].count("{window}") == 1
    for label in ("normal", "anomalous", "uncertain", "evidence_lines"):
        assert label in PROMPT["user"]


@pytest.mark.parametrize("banned", ["flagged", "detector", "not been seen", "new"])
def test_s8_2_v2_is_neutral(banned):
    """D-280c: v2 never says why the window was sent to the verifier."""
    messages = build_messages(render_window(["a", "b"], PROMPT_V2), PROMPT_V2)
    assert banned in PROMPT["user"].replace("\n", " ")  # the check would catch v1
    for message in messages:
        assert banned not in " ".join(message["content"].lower().split())


def test_s8_2_v2_window_once_inside_log_tags():
    """S8-2: {window} appears once, between <log> and </log>."""
    user = PROMPT_V2["user"]
    assert user.count("{window}") == user.count("<log>") == user.count("</log>") == 1
    assert "<log>\n{window}\n</log>" in user
    rendered = render_window(["a", "b"], PROMPT_V2)
    assert f"<log>\n{rendered.text}\n</log>" in build_messages(rendered, PROMPT_V2)[1]["content"]


def test_s8_2_v2_names_labels_and_fields_in_order():
    """S8-2, D-280c: all three labels are offered; reason, evidence_lines, verdict in order."""
    user = PROMPT_V2["user"]
    fields = [user.index(f'- "{f}":') for f in ("reason", "evidence_lines", "verdict")]
    assert fields == sorted(fields)
    for label in ("normal", "anomalous", "uncertain"):
        assert f'"{label}"' in user[fields[-1] :]


def test_s8_2_v2_keeps_v1_system_and_line_format():
    """D-dd1a: v2 is an unfrozen version that changes only the user part of v1."""
    assert PROMPT_V2["version"] == "v2" and PROMPT_V2["frozen"] is False
    for field in ("system", "line_format", "repeat_format"):
        assert PROMPT_V2[field] == PROMPT[field]
