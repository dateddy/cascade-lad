import hashlib
import json
import os
import zipfile
from pathlib import Path

import pytest

from cascadelad.data.download import backfill_manifest, fetch_dataset


def make_zip(path: Path, members: dict[str, str]) -> str:
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
    return hashlib.md5(path.read_bytes()).hexdigest()


def make_cfg(tmp_path: Path, archive: Path, md5: str) -> dict:
    return {
        "raw_dir": str(tmp_path / "raw"),
        "log_file": "HDFS.log",
        "label_file": "preprocessed/anomaly_label.csv",
        "zenodo": {"filename": "x.zip", "url": archive.as_uri(), "md5": md5},
        "download": {"chunk_bytes": 16, "manifest_file": ".manifest.json", "verify_md5": False},
    }


GOOD = {"HDFS.log": "line\n", "preprocessed/anomaly_label.csv": "BlockId,Label\n"}


def test_correct_md5_extracts_files(tmp_path):
    archive = tmp_path / "src.zip"
    cfg = make_cfg(tmp_path, archive, make_zip(archive, GOOD))
    raw = fetch_dataset(cfg)
    assert (raw / "HDFS.log").read_text() == "line\n"
    assert (raw / "preprocessed" / "anomaly_label.csv").exists()
    assert not list(raw.glob("*.part"))


def test_wrong_md5_raises_and_leaves_nothing(tmp_path):
    archive = tmp_path / "src.zip"
    make_zip(archive, GOOD)
    cfg = make_cfg(tmp_path, archive, "0" * 32)
    with pytest.raises(ValueError, match="md5 mismatch"):
        fetch_dataset(cfg)
    raw = Path(cfg["raw_dir"])
    assert list(raw.iterdir()) == []


def test_second_call_is_noop(tmp_path):
    archive = tmp_path / "src.zip"
    cfg = make_cfg(tmp_path, archive, make_zip(archive, GOOD))
    raw = fetch_dataset(cfg)
    log = raw / "HDFS.log"
    os.utime(log, (1_000_000, 1_000_000))
    archive.unlink()  # a re-download would now fail
    fetch_dataset(cfg)
    assert log.stat().st_mtime == 1_000_000


def test_unsafe_member_raises(tmp_path):
    archive = tmp_path / "src.zip"
    cfg = make_cfg(tmp_path, archive, make_zip(archive, {**GOOD, "../evil": "x"}))
    with pytest.raises(ValueError, match="unsafe path"):
        fetch_dataset(cfg)
    assert not (tmp_path / "evil").exists()


def read_manifest(raw: Path) -> dict:
    return json.loads((raw / ".manifest.json").read_text())


def test_manifest_written_after_extract(tmp_path):
    archive = tmp_path / "src.zip"
    zip_md5 = make_zip(archive, GOOD)
    raw = fetch_dataset(make_cfg(tmp_path, archive, zip_md5))
    manifest = read_manifest(raw)
    assert manifest["source"] == "extract"
    assert manifest["zenodo"]["md5"] == zip_md5
    assert set(manifest["files"]) == set(GOOD)
    for name, text in GOOD.items():
        data = text.encode()
        assert manifest["files"][name] == {"size": len(data), "md5": hashlib.md5(data).hexdigest()}
    assert not list(raw.glob("*.tmp"))


def test_interrupted_extract_leaves_no_manifest(tmp_path, monkeypatch):
    archive = tmp_path / "src.zip"
    cfg = make_cfg(tmp_path, archive, make_zip(archive, GOOD))
    raw = Path(cfg["raw_dir"])

    def broken(self, path=None, members=None, pwd=None):
        (Path(path) / "HDFS.log").write_text("li")  # truncated file
        raise OSError("disk full")

    monkeypatch.setattr(zipfile.ZipFile, "extractall", broken)
    with pytest.raises(OSError, match="disk full"):
        fetch_dataset(cfg)
    assert not (raw / ".manifest.json").exists()
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="no manifest"):
        fetch_dataset(cfg)


def extracted(tmp_path: Path, **download) -> tuple[dict, Path]:
    archive = tmp_path / "src.zip"
    cfg = make_cfg(tmp_path, archive, make_zip(archive, GOOD))
    cfg["download"].update(download)
    raw = fetch_dataset(cfg)
    archive.unlink()  # any re-download would now fail
    return cfg, raw


def test_present_with_manifest_is_noop(tmp_path):
    cfg, raw = extracted(tmp_path)
    before = read_manifest(raw)
    assert fetch_dataset(cfg) == raw
    assert read_manifest(raw) == before


def test_size_mismatch_raises(tmp_path):
    cfg, raw = extracted(tmp_path)
    (raw / "HDFS.log").write_text("li")
    with pytest.raises(ValueError, match=r"size mismatch for HDFS\.log: expected 5, got 2"):
        fetch_dataset(cfg)


def test_missing_file_raises(tmp_path):
    cfg, raw = extracted(tmp_path)
    (raw / "preprocessed" / "anomaly_label.csv").unlink()
    with pytest.raises(FileNotFoundError, match="anomaly_label.csv"):
        fetch_dataset(cfg)


def test_present_without_manifest_raises(tmp_path):
    cfg, raw = extracted(tmp_path)
    (raw / ".manifest.json").unlink()
    with pytest.raises(RuntimeError, match="no manifest"):
        fetch_dataset(cfg)


def test_md5_flag_detects_same_size_change(tmp_path):
    cfg, raw = extracted(tmp_path)
    (raw / "HDFS.log").write_bytes(b"LINE\n")  # same size, different bytes
    fetch_dataset(cfg)  # sizes only: accepted
    cfg["download"]["verify_md5"] = True
    with pytest.raises(ValueError, match=r"md5 mismatch for HDFS\.log"):
        fetch_dataset(cfg)


def backfill_cfg(tmp_path: Path, log_lines: int = 2, label_blocks: int = 2) -> dict:
    raw = tmp_path / "raw"
    (raw / "preprocessed").mkdir(parents=True)
    (raw / "HDFS.log").write_bytes(b"a\nb\n")
    (raw / "preprocessed" / "anomaly_label.csv").write_text(
        "BlockId,Label\nblk_1,Normal\nblk_2,Anomaly\n"
    )
    return {
        "raw_dir": str(raw),
        "log_file": "HDFS.log",
        "label_file": "preprocessed/anomaly_label.csv",
        "block_column": "BlockId",
        "zenodo": {"filename": "x.zip", "md5": "0" * 32},
        "download": {"chunk_bytes": 4, "manifest_file": ".manifest.json", "verify_md5": False},
        "expected": {"log_lines": log_lines, "label_blocks": label_blocks},
    }


def test_backfill_writes_when_counts_match(tmp_path):
    cfg = backfill_cfg(tmp_path)
    raw = Path(cfg["raw_dir"])
    assert backfill_manifest(cfg) == raw / ".manifest.json"
    manifest = read_manifest(raw)
    assert manifest["source"] == "backfill"
    assert set(manifest["files"]) == {"HDFS.log", "preprocessed/anomaly_label.csv"}
    assert manifest["files"]["HDFS.log"]["size"] == 4
    assert fetch_dataset(cfg) == raw  # now accepted as present


def test_backfill_wrong_line_count_raises_no_manifest(tmp_path):
    cfg = backfill_cfg(tmp_path, log_lines=3)
    with pytest.raises(ValueError, match="HDFS.log has 2 lines, expected 3"):
        backfill_manifest(cfg)
    assert not (Path(cfg["raw_dir"]) / ".manifest.json").exists()


def test_backfill_wrong_block_count_raises_no_manifest(tmp_path):
    cfg = backfill_cfg(tmp_path, label_blocks=5)
    with pytest.raises(ValueError, match="2 unique BlockId, expected 5"):
        backfill_manifest(cfg)
    assert not (Path(cfg["raw_dir"]) / ".manifest.json").exists()


def test_backfill_refuses_existing_manifest(tmp_path):
    cfg = backfill_cfg(tmp_path)
    backfill_manifest(cfg)
    with pytest.raises(FileExistsError, match="manifest"):
        backfill_manifest(cfg)


def make_files_cfg(tmp_path: Path, md5s: dict[str, str] | None = None) -> dict:
    src = tmp_path / "src"
    src.mkdir()
    entries = []
    for name, text in {"a.log": "alpha\n", "b.csv": "x,y\n"}.items():
        (src / name).write_bytes(text.encode())
        md5 = hashlib.md5(text.encode()).hexdigest()
        entries.append(
            {"filename": name, "url": (src / name).as_uri(), "md5": (md5s or {}).get(name, md5)}
        )
    return {"raw_dir": str(tmp_path / "raw"), "files": entries, "download": {"chunk_bytes": 4}}


def test_files_download_lands_in_raw_dir(tmp_path):
    raw = fetch_dataset(make_files_cfg(tmp_path))
    assert (raw / "a.log").read_text() == "alpha\n"
    assert (raw / "b.csv").read_text() == "x,y\n"
    assert not list(raw.glob("*.part"))


def test_files_md5_mismatch_raises_and_leaves_no_file(tmp_path):
    cfg = make_files_cfg(tmp_path, {"a.log": "0" * 32})
    with pytest.raises(ValueError, match="md5 mismatch"):
        fetch_dataset(cfg)
    assert list(Path(cfg["raw_dir"]).iterdir()) == []


def test_files_second_call_does_not_touch_url(tmp_path):
    cfg = make_files_cfg(tmp_path)
    fetch_dataset(cfg)
    for entry in cfg["files"]:
        entry["url"] = (tmp_path / "missing").as_uri()
    fetch_dataset(cfg)
