from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from cascadelad.verifiers.severity import read_severity, severe_lines
from cascadelad.verifiers.windows import load_content

CONFIGS = Path(__file__).parents[1] / "configs"
NODE = "R02-M1-N0-C:J12-U11"
SEVERITY = OmegaConf.to_container(OmegaConf.load(CONFIGS / "severity" / "bgl.yaml"))


def line(time: str, level: str, content: str) -> str:
    return f"- 1117838570 2005.06.03 {NODE} 2005-06-03-{time} {NODE} RAS KERNEL {level} {content}"


def make_cfg(tmp_path: Path, lines: list[str]) -> dict:
    (tmp_path / "BGL.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = OmegaConf.load(CONFIGS / "dataset" / "bgl.yaml")
    cfg.raw_dir = str(tmp_path)
    return OmegaConf.to_container(cfg)


def test_severity_follows_the_loader_order(tmp_path):
    cfg = make_cfg(
        tmp_path,
        [
            line("15.42.52.000000", "FATAL", "late"),
            line("15.42.50.000000", "INFO", "early"),
            line("15.42.51.000000", "ERROR", "middle"),
        ],
    )
    content = load_content(cfg)
    assert content.tolist() == ["early", "middle", "late"]
    assert read_severity(cfg, SEVERITY, content).tolist() == ["INFO", "ERROR", "FATAL"]


def test_equal_timestamps_keep_file_order(tmp_path):
    levels = ["FATAL", "INFO", "ERROR", "FAILURE"] * 10  # an unstable sort would shuffle these
    cfg = make_cfg(tmp_path, [line("15.42.50.000000", lv, "same text") for lv in levels])
    assert read_severity(cfg, SEVERITY, load_content(cfg)).tolist() == levels


def test_misaligned_content_raises(tmp_path):
    cfg = make_cfg(tmp_path, [line("15.42.50.0", "INFO", "a"), line("15.42.51.0", "FATAL", "b")])
    content = load_content(cfg)
    with pytest.raises(ValueError, match="line up"):
        read_severity(cfg, SEVERITY, content.iloc[::-1])
    with pytest.raises(ValueError, match="2 severities for 1"):
        read_severity(cfg, SEVERITY, content.iloc[:1])


def test_dataset_without_field_raises(tmp_path):
    cfg = make_cfg(tmp_path, [line("15.42.50.0", "INFO", "a")])
    with pytest.raises(ValueError, match="no severity is defined for dataset 'thunderbird'"):
        read_severity({**cfg, "name": "thunderbird"}, SEVERITY, load_content(cfg))


def test_line_without_severity_raises(tmp_path):
    cfg = make_cfg(tmp_path, [line("15.42.50.0", "INFO", "a"), line("15.42.51.0", "DOOM", "b")])
    with pytest.raises(ValueError, match="line 2: no severity"):
        read_severity(cfg, SEVERITY, load_content(cfg))


def test_shifted_header_still_gives_the_severity(tmp_path):
    # Real shape in BGL: the second node field is missing, so line_regex reads "Kill" as the level.
    shifted = (
        "- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL "
        "Kill job 20251 timed out. Block freed."
    )
    cfg = make_cfg(tmp_path, [shifted])
    assert read_severity(cfg, SEVERITY, load_content(cfg)).tolist() == ["FATAL"]


def test_severity_word_in_the_message_is_ignored(tmp_path):
    cfg = make_cfg(tmp_path, [line("15.42.50.0", "INFO", "x RAS KERNEL FATAL y")])
    assert read_severity(cfg, SEVERITY, load_content(cfg)).tolist() == ["INFO"]


def test_max_lines_is_respected(tmp_path):
    cfg = make_cfg(tmp_path, [line("15.42.50.0", "INFO", "a"), line("15.42.51.0", "FATAL", "b")])
    cfg["max_lines"] = 1
    assert read_severity(cfg, SEVERITY, load_content(cfg)).tolist() == ["INFO"]


def test_severe_lines():
    severity = np.asarray(["INFO", "FATAL", "ERROR", "FAILURE", "SEVERE", "WARNING"], object)
    assert severe_lines(severity, SEVERITY).tolist() == [False, True, False, True, False, False]


def test_unknown_level_raises():
    with pytest.raises(ValueError, match="CRITICAL"):
        severe_lines(np.asarray(["INFO", "CRITICAL"], object), SEVERITY)
    with pytest.raises(ValueError, match="not in levels"):
        severe_lines(np.asarray(["INFO"], object), {**SEVERITY, "severe": ["DOOM"]})
