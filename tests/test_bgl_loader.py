from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from cascadelad.data.loaders import get_loader
from cascadelad.data.loaders.base import LOADER_STATS

NODE = "R02-M1-N0-C:J12-U11"


def bgl_line(label: str, time: str, content: str, node: str = NODE, unix: int = 1117838570) -> str:
    """One BGL line; `time` is the <Time> field, e.g. 2005-06-03-15.42.50.675872."""
    head = f"{label} {unix} {time[:10].replace('-', '.')} {node} {time} {node} RAS KERNEL INFO"
    return head if content == "" else f"{head} {content}"


LOG = (
    "\n".join(
        [
            bgl_line("-", "2005-06-03-15.42.50.675872", "instruction cache parity error corrected"),
            bgl_line("KERNDTLB", "2005-06-03-15.42.51.000001", "data TLB error interrupt"),
            bgl_line(
                "-",
                "2005-06-03-15.42.52.000002",
                "ciod: LOGIN chdir(/p/gb1) at 0x1fff",
                "R02-M1-N1-C:J03-U01",
            ),
        ]
    )
    + "\n"
)


def make_cfg(tmp_path: Path, log: str = LOG, **overrides):
    (tmp_path / "BGL.log").write_text(log, encoding="utf-8")
    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs" / "dataset" / "bgl.yaml")
    cfg.raw_dir = str(tmp_path)
    cfg.update(overrides)
    return OmegaConf.to_container(cfg, resolve=True)


def load(tmp_path: Path, **kw) -> pd.DataFrame:
    return get_loader("bgl", make_cfg(tmp_path, **kw)).load()


def test_bgl_columns_and_dtypes(tmp_path):
    df = load(tmp_path)
    assert list(df.columns) == ["timestamp", "content", "group_id", "label"]
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert pd.api.types.is_string_dtype(df["content"])
    assert pd.api.types.is_string_dtype(df["group_id"])
    assert str(df["label"].dtype) == "int8"
    assert len(df) == 3


def test_bgl_line_labels_dash_is_normal(tmp_path):
    assert get_loader("bgl", make_cfg(tmp_path)).label_granularity == "line"
    df = load(tmp_path)
    assert df["label"].tolist() == [0, 1, 0]  # "-" is normal, KERNDTLB is an alert


def test_bgl_content_keeps_parameters(tmp_path):
    df = load(tmp_path)
    assert df["content"].iloc[2] == "ciod: LOGIN chdir(/p/gb1) at 0x1fff"
    assert df["content"].iloc[0] == "instruction cache parity error corrected"


def test_bgl_empty_content_ok(tmp_path):
    no_space = bgl_line("-", "2005-06-03-15.42.50.000001", "")
    trailing = bgl_line("-", "2005-06-03-15.42.51.000001", "") + " "
    df = load(tmp_path, log=no_space + "\n" + trailing + "\n")
    assert df["content"].tolist() == ["", ""]
    assert len(df) == 2


def test_bgl_malformed_line_raises_with_line_number(tmp_path):
    cfg = make_cfg(tmp_path, log=LOG + "garbage line\n")
    with pytest.raises(ValueError, match="line 4"):
        get_loader("bgl", cfg).load()


def test_bgl_stats_reported(tmp_path):
    loader = get_loader("bgl", make_cfg(tmp_path))
    loader.load()
    for key in LOADER_STATS:
        assert key in loader.stats
    assert loader.stats["decode errors"] == 0
    assert loader.stats["dropped lines (no group id)"] == 0


def test_bgl_decode_error_counted(tmp_path):
    cfg = make_cfg(tmp_path)
    bad = bgl_line("-", "2005-06-03-15.42.53.000003", "bad\xff byte")
    (tmp_path / "BGL.log").write_bytes(LOG.encode("utf-8") + bad.encode("latin-1") + b"\n")
    loader = get_loader("bgl", cfg)
    df = loader.load()
    assert loader.stats["decode errors"] == 1
    assert len(df) == 4  # kept, with the replacement character
    assert chr(0xFFFD) in df["content"].iloc[-1]


def test_bgl_crlf(tmp_path):
    cfg = make_cfg(tmp_path)
    (tmp_path / "BGL.log").write_bytes(LOG.replace("\n", "\r\n").encode("utf-8"))
    df = get_loader("bgl", cfg).load()
    assert len(df) == 3
    assert not df["content"].str.contains("\r").any()
    assert df["content"].iloc[0] == "instruction cache parity error corrected"


def test_bgl_max_lines(tmp_path):
    df = load(tmp_path, max_lines=2)
    assert len(df) == 2
    assert df["label"].tolist() == [0, 1]


def test_bgl_timestamp_order(tmp_path):
    """D-4141, D-b38b: stable sort by <Time>, microseconds kept, ties keep file order."""
    log = "\n".join(
        [
            bgl_line("-", "2005-06-03-15.42.50.000300", "late"),
            bgl_line("-", "2005-06-03-15.42.50.000100", "early one"),
            bgl_line("-", "2005-06-03-15.42.50.000100", "early two"),
        ]
    )
    df = load(tmp_path, log=log + "\n")
    assert df["content"].tolist() == ["early one", "early two", "late"]
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].iloc[0] == pd.Timestamp("2005-06-03 15:42:50.000100")
    assert df.index.tolist() == [0, 1, 2]


def test_bgl_group_id_is_node(tmp_path):
    """D-aaa5: group_id before grouping is the Node field."""
    df = load(tmp_path)
    assert df["group_id"].tolist() == [NODE, NODE, "R02-M1-N1-C:J03-U01"]


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def compose_experiment(experiment: str):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return compose(config_name="config", overrides=[f"experiment={experiment}", "run_name=t"])


@pytest.mark.parametrize("experiment", ["prepare_bgl", "prepare_bgl_dev"])
def test_bgl_config_loads(experiment):
    cfg = compose_experiment(experiment)
    assert cfg.dataset.loader == "bgl"
    assert (cfg.dataset.grouping.mode, cfg.dataset.grouping.size, cfg.dataset.grouping.step) == (
        "fixed",
        100,
        100,
    )
    assert cfg.split.mode == "chronological"
    assert [m.mask_with for m in cfg.parser.masking] == ["HEX", "IP"]  # D-e62a
    assert cfg.dataset.expected.log_lines == 4747963
    assert cfg.dataset.max_lines == (100000 if experiment.endswith("_dev") else None)


def test_bgl_2k_regex_matches_bgl():
    bgl = OmegaConf.load(CONFIGS / "dataset" / "bgl.yaml")
    bgl_2k = OmegaConf.load(CONFIGS / "dataset" / "bgl_2k.yaml")
    for key in ("line_regex", "timestamp_format", "normal_label", "loader"):
        assert bgl_2k[key] == bgl[key], key
