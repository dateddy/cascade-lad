"""Download a dataset archive, verify its md5, and extract it into data/raw/<dataset>/."""

import hashlib
import json
import logging
import os
import shutil
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

import pandas as pd

logger = logging.getLogger(__name__)


def md5sum(path: Path, chunk_bytes: int) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def _safe_members(zf: zipfile.ZipFile, raw_dir: Path) -> list[str]:
    names = []
    for info in zf.infolist():
        p = PurePosixPath(info.filename)
        if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
            raise ValueError(f"unsafe path in archive: {info.filename!r}")
        if not info.is_dir():
            if (raw_dir / info.filename).exists():
                raise FileExistsError(f"refusing to overwrite {raw_dir / info.filename}")
            names.append(info.filename)
    return names


def _write_manifest(raw_dir: Path, names: list[str], cfg: Mapping, source: str) -> Path:
    """Write size and md5 of every file in `names` (relative posix paths), atomically."""
    chunk = cfg["download"]["chunk_bytes"]
    zen = cfg["zenodo"]
    files = {
        n: {"size": (raw_dir / n).stat().st_size, "md5": md5sum(raw_dir / n, chunk)}
        for n in sorted(names)
    }
    manifest = {
        "source": source,
        "zenodo": {"record": zen.get("record"), "filename": zen["filename"], "md5": zen["md5"]},
        "files": files,
    }
    path = raw_dir / cfg["download"]["manifest_file"]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, path)
    return path


def _check_manifest(raw_dir: Path, manifest_path: Path, cfg: Mapping) -> None:
    files = json.loads(manifest_path.read_text())["files"]
    chunk = cfg["download"]["chunk_bytes"]
    for name, want in files.items():
        path = raw_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is listed in {manifest_path.name} but is missing")
        size = path.stat().st_size
        if size != want["size"]:
            raise ValueError(f"size mismatch for {name}: expected {want['size']}, got {size}")
        if cfg["download"]["verify_md5"]:
            got = md5sum(path, chunk)
            if got != want["md5"]:
                raise ValueError(f"md5 mismatch for {name}: expected {want['md5']}, got {got}")


def _count_lines(path: Path, chunk_bytes: int) -> int:
    n, last = 0, b"\n"
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            n += chunk.count(b"\n")
            last = chunk[-1:]
    return n + (last != b"\n")


def backfill_manifest(cfg: Mapping) -> Path:
    """Write a manifest for data extracted before manifests existed, only if it is complete."""
    raw_dir = Path(cfg["raw_dir"])
    manifest_path = raw_dir / cfg["download"]["manifest_file"]
    if manifest_path.exists():
        raise FileExistsError(f"manifest already exists: {manifest_path}")
    want = cfg["expected"]
    lines = _count_lines(raw_dir / cfg["log_file"], cfg["download"]["chunk_bytes"])
    if lines != want["log_lines"]:
        raise ValueError(f"{cfg['log_file']} has {lines} lines, expected {want['log_lines']}")
    col = cfg["block_column"]
    blocks = pd.read_csv(raw_dir / cfg["label_file"], usecols=[col])[col]
    if blocks.nunique() != want["label_blocks"] or len(blocks) != want["label_blocks"]:
        raise ValueError(
            f"{cfg['label_file']} has {len(blocks)} rows and {blocks.nunique()} unique {col}, "
            f"expected {want['label_blocks']}"
        )
    names = [
        p.relative_to(raw_dir).as_posix()
        for p in raw_dir.rglob("*")
        if p.is_file() and p.name not in {manifest_path.name, manifest_path.name + ".tmp"}
    ]
    path = _write_manifest(raw_dir, names, cfg, source="backfill")
    logger.info("backfilled manifest %s (%d files)", path, len(names))
    return path


def fetch_files(cfg: Mapping) -> Path:
    """Download plain files listed in cfg["files"], each checked against its md5."""
    raw_dir = Path(cfg["raw_dir"])
    chunk = cfg["download"]["chunk_bytes"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    for entry in cfg["files"]:
        target = raw_dir / entry["filename"]
        if target.exists():
            logger.info("already present: %s", target)
            continue
        part = target.with_name(target.name + ".part")
        try:
            with urllib.request.urlopen(entry["url"]) as resp, open(part, "wb") as out:
                shutil.copyfileobj(resp, out, chunk)
            got = md5sum(part, chunk)
            if got != entry["md5"]:
                raise ValueError(
                    f"md5 mismatch for {entry['filename']}: expected {entry['md5']}, got {got}"
                )
            part.rename(target)
        finally:
            part.unlink(missing_ok=True)
        logger.info("downloaded %s into %s", entry["filename"], raw_dir)
    return raw_dir


def fetch_dataset(cfg: Mapping) -> Path:
    if "files" in cfg:
        return fetch_files(cfg)
    raw_dir = Path(cfg["raw_dir"])
    manifest_path = raw_dir / cfg["download"]["manifest_file"]
    if manifest_path.exists():
        _check_manifest(raw_dir, manifest_path, cfg)
        logger.info("already present in %s (manifest ok), nothing to download", raw_dir)
        return raw_dir
    if raw_dir.is_dir() and any(raw_dir.iterdir()):
        raise RuntimeError(
            f"{raw_dir} has data but no manifest ({manifest_path.name}): an earlier extraction "
            "may not have finished. If the data is known complete, run "
            f"'python scripts/backfill_manifest.py dataset={cfg.get('name', '<dataset>')}'; "
            "otherwise move the directory aside and download again."
        )

    zen = cfg["zenodo"]
    chunk = cfg["download"]["chunk_bytes"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / zen["filename"]
    part = archive.with_name(archive.name + ".part")
    try:
        with urllib.request.urlopen(zen["url"]) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, chunk)
        got = md5sum(part, chunk)
        if got != zen["md5"]:
            raise ValueError(
                f"md5 mismatch for {zen['filename']}: expected {zen['md5']}, got {got}"
            )
        with zipfile.ZipFile(part) as zf:
            names = _safe_members(zf, raw_dir)
            zf.extractall(raw_dir, members=names)
        _write_manifest(raw_dir, names, cfg, source="extract")  # last: its presence = complete
    finally:
        part.unlink(missing_ok=True)
    logger.info("extracted %s into %s", zen["filename"], raw_dir)
    return raw_dir
