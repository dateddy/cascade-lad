"""Checks that a local llama-server serves the pinned model file (spec v0.4, 6.3)."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path

from cascadelad.verifiers.client import Transport, http_transport

CHUNK_BYTES = 1 << 20


class ModelFileError(RuntimeError):
    """The model file, or the file the server has loaded, is not the pinned one."""


def check_model_file(path: Path, sha256: str) -> None:
    """Raise unless `path` has this SHA-256."""
    path = Path(path)
    if not path.is_file():
        raise ModelFileError(f"model file not found: {path}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            h.update(chunk)
    if h.hexdigest() != sha256:
        raise ModelFileError(f"{path.name}: sha256 {h.hexdigest()}, expected {sha256}")


def _get_props(url: str, timeout_s: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


def check_server(
    llm_cfg: Mapping, get_props: Callable[[str, float], dict] = _get_props
) -> dict[str, str]:
    """Raise unless the server at ``base_url`` has loaded ``model_file``, and that file is pinned.

    Returns what a run logs: the build of the server and the file's hash.
    """
    path = Path(llm_cfg["model_file"])
    check_model_file(path, llm_cfg["sha256"])
    props = get_props(llm_cfg["base_url"].removesuffix("/v1") + "/props", llm_cfg["timeout_s"])
    loaded = Path(props["model_path"])
    if not loaded.is_absolute() or not loaded.exists() or not loaded.samefile(path):
        raise ModelFileError(f"the server has loaded {loaded}, expected {path.resolve()}")
    return {"build": str(props.get("build_info")), "sha256": llm_cfg["sha256"]}


class PinnedServer:
    """HTTP transport that checks the server once, before its first real call.

    A run whose answers are all cached needs no server, so two models that do not fit in memory
    together can be asked one after the other.
    """

    def __init__(
        self,
        llm_cfg: Mapping,
        logger: logging.Logger,
        transport: Transport = http_transport,
        check: Callable[[Mapping], dict[str, str]] = check_server,
    ) -> None:
        self._cfg, self._log = llm_cfg, logger
        self._transport, self._check = transport, check
        self._lock = threading.Lock()
        self.server: dict[str, str] | None = None  # None until a call is made

    def __call__(self, base_url: str, body: dict, api_key: str, timeout_s: float) -> dict:
        with self._lock:
            if self.server is None:
                self.server = self._check(self._cfg)
                self._log.info("%s: server checked, %s", self._cfg["model"], self.server)
        return self._transport(base_url, body, api_key, timeout_s)
