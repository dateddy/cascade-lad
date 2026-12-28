import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from cascadelad.utils.fetch_slice import fetch_slice

LINES = [f"- 113152350{i} line {i}\n".encode() for i in range(5)]


def make_cfg(tmp_path: Path, slice_lines: int = 3, member: str = "T.log", **zenodo) -> dict:
    archive = tmp_path / "t.tar.gz"
    if not archive.exists():
        with tarfile.open(archive, "w:gz") as tar:
            for name, body in (("README", b"text\n"), ("T.log", b"".join(LINES))):
                info = tarfile.TarInfo(name)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
    return {
        "raw_dir": str(tmp_path / "raw"),
        "log_file": "T_slice.log",
        "zenodo": {
            "record": 1,
            "filename": "t.tar.gz",
            "member": member,
            "url": archive.as_uri(),
            "md5": hashlib.md5(archive.read_bytes()).hexdigest(),
            **zenodo,
        },
        "download": {
            "chunk_bytes": 16,
            "manifest_file": ".manifest.json",
            "verify_md5": True,
            "slice_lines": slice_lines,
        },
    }


def test_writes_first_lines_and_manifest(tmp_path):
    raw = fetch_slice(make_cfg(tmp_path))
    body = (raw / "T_slice.log").read_bytes()
    assert body == b"".join(LINES[:3])
    manifest = json.loads((raw / ".manifest.json").read_text())
    assert manifest["slice"]["lines"] == 3
    assert manifest["files"] == {
        "T_slice.log": {"size": len(body), "md5": hashlib.md5(body).hexdigest()}
    }
    assert sorted(p.name for p in raw.iterdir()) == [".manifest.json", "T_slice.log"]


def test_md5_mismatch_leaves_nothing(tmp_path):
    cfg = make_cfg(tmp_path, md5="0" * 32)
    with pytest.raises(ValueError, match="md5 mismatch"):
        fetch_slice(cfg)
    assert list(Path(cfg["raw_dir"]).iterdir()) == []


def test_too_few_lines_raises(tmp_path):
    cfg = make_cfg(tmp_path, slice_lines=6)
    with pytest.raises(ValueError, match="only 5 lines"):
        fetch_slice(cfg)
    assert list(Path(cfg["raw_dir"]).iterdir()) == []


def test_member_missing_raises(tmp_path):
    cfg = make_cfg(tmp_path, member="other.log")
    with pytest.raises(ValueError, match="not found"):
        fetch_slice(cfg)
    assert list(Path(cfg["raw_dir"]).iterdir()) == []


def test_second_run_does_not_download(tmp_path):
    cfg = make_cfg(tmp_path)
    fetch_slice(cfg)
    (tmp_path / "t.tar.gz").unlink()  # a second download would now fail
    fetch_slice(cfg)


def test_another_slice_or_a_changed_file_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    raw = fetch_slice(cfg)
    with pytest.raises(ValueError, match="another slice"):
        fetch_slice({**cfg, "download": {**cfg["download"], "slice_lines": 2}})
    body = bytearray((raw / "T_slice.log").read_bytes())
    body[0:1] = b"X"  # same size, other content
    (raw / "T_slice.log").write_bytes(body)
    with pytest.raises(ValueError, match="md5 mismatch"):
        fetch_slice(cfg)


def test_data_without_manifest_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    raw = Path(cfg["raw_dir"])
    raw.mkdir()
    (raw / "T_slice.log").write_text("mine")
    with pytest.raises(RuntimeError, match="no manifest"):
        fetch_slice(cfg)
    assert (raw / "T_slice.log").read_text() == "mine"


def with_start(cfg: dict, start: int) -> dict:
    return {**cfg, "download": {**cfg["download"], "slice_start": start}}


def test_slice_start_skips_lines(tmp_path):
    raw = fetch_slice(with_start(make_cfg(tmp_path), 2))
    assert (raw / "T_slice.log").read_bytes() == b"".join(LINES[2:5])
    assert json.loads((raw / ".manifest.json").read_text())["slice"]["start"] == 2


def test_slice_past_the_end_raises(tmp_path):
    with pytest.raises(ValueError, match="only 2 lines after line 3"):
        fetch_slice(with_start(make_cfg(tmp_path), 3))


def test_same_length_from_another_start_is_another_slice(tmp_path):
    cfg = make_cfg(tmp_path)
    fetch_slice(cfg)
    with pytest.raises(ValueError, match="another slice"):
        fetch_slice(with_start(cfg, 1))


def test_manifest_without_start_holds_the_first_lines(tmp_path):
    cfg = make_cfg(tmp_path)
    path = fetch_slice(cfg) / ".manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["slice"]["start"]  # as written before slices could start elsewhere
    path.write_text(json.dumps(manifest))
    fetch_slice(cfg)
    with pytest.raises(ValueError, match="another slice"):
        fetch_slice(with_start(cfg, 1))
