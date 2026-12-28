from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from cascadelad.data.loaders import get_loader

HEAD = "2005.11.09 tbird-admin1 Nov 10 00:14:31 local@tbird-admin1"


def load(tmp_path: Path, *lines: str) -> pd.DataFrame:
    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs" / "dataset" / "thunderbird.yaml")
    cfg.raw_dir = str(tmp_path)
    (tmp_path / cfg.log_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return get_loader(cfg.loader, OmegaConf.to_container(cfg)).load()


def test_loader_reads_thunderbird_lines(tmp_path):
    df = load(
        tmp_path,
        f"- 1131524071 {HEAD} postfix/postdrop[10896]: warning: unable to look up x",
        "R_CHK_DSK 1131524072 2005.11.09 dn228 Nov  9 12:01:01 dn228/dn228 kernel: disk error",
    )
    assert df["label"].tolist() == [0, 1]
    assert df["group_id"].tolist() == ["tbird-admin1", "dn228"]
    assert df["content"].tolist() == ["warning: unable to look up x", "disk error"]
    assert df["timestamp"].tolist() == [pd.Timestamp("2005-11-09")] * 2


def test_component_is_not_content(tmp_path):
    df = load(
        tmp_path,
        f"- 1 {HEAD} crond(pam_unix)[2915]: session closed for user root",
        f"- 1 {HEAD} kernel: ACPI: LAPIC (acpi_id[0x01])",
        f"- 1 {HEAD} pbs_mom: ",
        f"- 1 {HEAD} syslogd[1]:",
    )
    assert df["content"].tolist() == [
        "session closed for user root", "ACPI: LAPIC (acpi_id[0x01])", "", "",
    ]  # fmt: skip


def test_line_without_component_keeps_text(tmp_path):
    df = load(
        tmp_path,
        f"- 1 {HEAD} Server Administrator: Storage Service EventID: 2095",
        f"- 1 {HEAD} -- MARK --",
        f"- 1 {HEAD}",
    )
    assert df["content"].tolist() == [
        "Server Administrator: Storage Service EventID: 2095", "-- MARK --", "",
    ]  # fmt: skip


def test_file_order_is_kept_within_a_day(tmp_path):
    df = load(tmp_path, *(f"- {9 - i} {HEAD} c: m{i}" for i in range(9)))
    assert df["content"].tolist() == [f"m{i}" for i in range(9)]


def test_both_slices_differ_only_in_where_they_lie():
    folder = Path(__file__).parents[1] / "configs" / "dataset"
    first, papers = (
        OmegaConf.to_container(OmegaConf.load(folder / f"{name}.yaml"))
        for name in ("thunderbird", "thunderbird_160m")
    )
    assert papers["download"].pop("slice_start") == 160_000_000
    for key in ("name", "raw_dir", "log_file"):
        assert first.pop(key) != papers.pop(key)
    assert first == papers
