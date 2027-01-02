"""Download a .tar.gz archive and keep only a block of lines of one member (spec v0.4, Thunderbird).

The whole log of Thunderbird is about 30 GB; the literature uses a slice of it. This lives
outside `data/`, whose source is part of every processed cache key. The manifest format is the one
of `data.download`, written last: its presence means that the slice is complete.
"""

import json
import logging
import os
import shutil
import tarfile
import urllib.request
from collections.abc import Mapping
from itertools import islice
from pathlib import Path

from cascadelad.data.download import md5sum

logger = logging.getLogger(__name__)


def _write_slice(archive: Path, member: str, start: int, n_lines: int, out: Path) -> None:
    """`n_lines` lines of `member` after its first `start`, bytes unchanged. Reads no further."""
    with tarfile.open(archive, "r|gz") as tar:  # a stream: no index of the 30 GB is built
        for info in tar:
            if info.name != member:
                continue
            source = tar.extractfile(info)
            if source is None:
                raise ValueError(f"{member!r} is not a regular file in {archive.name}")
            written = 0
            with open(out, "wb") as f:
                for line in islice(source, start, start + n_lines):
                    f.write(line)
                    written += 1
            if written != n_lines:
                raise ValueError(
                    f"{member!r} has only {written} lines after line {start}, expected {n_lines}"
                )
            return
    raise ValueError(f"{member!r} not found in {archive.name}")


def _describe_slice(cfg: Mapping) -> dict:
    """Which lines of which archive: `slice_start` lines are skipped, none by default."""
    down = cfg["download"]
    return {
        "archive_md5": cfg["zenodo"]["md5"],
        "start": down.get("slice_start", 0),
        "lines": down["slice_lines"],
    }


def _check_existing(raw_dir: Path, manifest_path: Path, cfg: Mapping) -> None:
    """The slice on disk is the one this config describes."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    want = _describe_slice(cfg)
    got = {"start": 0, **manifest["slice"]}  # a manifest without a start holds the first lines
    if got != want:
        raise ValueError(f"{raw_dir} holds another slice: {got}, expected {want}")
    entry, path = manifest["files"][cfg["log_file"]], raw_dir / cfg["log_file"]
    if not path.is_file() or path.stat().st_size != entry["size"]:
        raise ValueError(f"{path} is missing or has another size than in {manifest_path.name}")
    if cfg["download"]["verify_md5"]:
        md5 = md5sum(path, cfg["download"]["chunk_bytes"])
        if md5 != entry["md5"]:
            raise ValueError(f"md5 mismatch for {path}: expected {entry['md5']}, got {md5}")


def fetch_slice(cfg: Mapping) -> Path:
    """Fill ``raw_dir`` with the slice, or check the one that is there. Never overwrites."""
    raw_dir, zen, down = Path(cfg["raw_dir"]), cfg["zenodo"], cfg["download"]
    manifest_path = raw_dir / down["manifest_file"]
    if manifest_path.exists():
        _check_existing(raw_dir, manifest_path, cfg)
        logger.info("slice already present in %s, nothing to download", raw_dir)
        return raw_dir
    if raw_dir.is_dir() and any(raw_dir.iterdir()):
        raise RuntimeError(f"{raw_dir} has data but no manifest: move it aside and run again")

    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / (zen["filename"] + ".part")
    log_part = raw_dir / (cfg["log_file"] + ".part")
    manifest_part = manifest_path.with_name(manifest_path.name + ".tmp")
    try:
        with urllib.request.urlopen(zen["url"]) as resp, open(archive, "wb") as out:  # noqa: S310
            shutil.copyfileobj(resp, out, down["chunk_bytes"])
        got = md5sum(archive, down["chunk_bytes"])
        if got != zen["md5"]:
            raise ValueError(
                f"md5 mismatch for {zen['filename']}: expected {zen['md5']}, got {got}"
            )
        wanted = _describe_slice(cfg)
        _write_slice(archive, zen["member"], wanted["start"], wanted["lines"], log_part)
        manifest = {
            "source": "slice",
            "zenodo": {key: zen[key] for key in ("record", "filename", "md5", "member")},
            "slice": wanted,
            "files": {
                cfg["log_file"]: {
                    "size": log_part.stat().st_size,
                    "md5": md5sum(log_part, down["chunk_bytes"]),
                }
            },
        }
        manifest_part.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(log_part, raw_dir / cfg["log_file"])
        os.replace(manifest_part, manifest_path)
    finally:
        for part in (archive, log_part, manifest_part):
            part.unlink(missing_ok=True)
    logger.info(
        "kept %d lines of %s after line %d in %s",
        wanted["lines"], zen["member"], wanted["start"], raw_dir,
    )  # fmt: skip
    return raw_dir
