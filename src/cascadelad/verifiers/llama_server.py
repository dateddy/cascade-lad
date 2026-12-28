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
from cascadelad.verifiers.template_judge import build_messages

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


def _post(url: str, body: dict, timeout_s: float) -> dict:
    request = urllib.request.Request(
        url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


class PinnedServer:
    """HTTP transport that checks the server once, before its first real call.

    A run whose answers are all cached needs no server, so two models that do not fit in memory
    together can be asked one after the other.

    llama-server keeps the tokens of the previous request and evaluates only what differs. The
    split into batches then depends on that request, and with it the last digits of the answer
    (up to 0.03 in a probability was seen). Here every request starts from one saved state: the
    prompt up to the log line. The answer depends on the line alone, and the shared part is
    evaluated once. The server needs one slot (`-np 1`) and `--slot-save-path`.
    """

    def __init__(
        self,
        llm_cfg: Mapping,
        prompt_cfg: Mapping,
        logger: logging.Logger,
        transport: Transport = http_transport,
        check: Callable[[Mapping], dict[str, str]] = check_server,
        post: Callable[[str, dict, float], dict] = _post,
    ) -> None:
        self._cfg, self._prompt, self._log = llm_cfg, prompt_cfg, logger
        self._transport, self._check = transport, check
        self._root = llm_cfg["base_url"].removesuffix("/v1")
        self._post = lambda path, body: post(self._root + path, body, llm_cfg["timeout_s"])
        self._state = f"{llm_cfg['model']}-{prompt_cfg['version']}"
        self._n_prefix = 0
        self._lock = threading.Lock()
        self.server: dict | None = None  # None until a call is made

    def __call__(self, base_url: str, body: dict, api_key: str, timeout_s: float) -> dict:
        with self._lock:  # one slot: restore and request belong together
            if self.server is None:
                server = self._check(self._cfg)
                self._save_prefix()
                self.server = {**server, "prefix_tokens": self._n_prefix}
                self._log.info("%s: server checked, %s", self._cfg["model"], self.server)
            restored = self._post("/slots/0?action=restore", {"filename": self._state})
            if restored["n_restored"] != self._n_prefix:
                raise RuntimeError(f"{restored['n_restored']} tokens, saved {self._n_prefix}")
            raw = self._transport(base_url, body, api_key, timeout_s)
            if raw["timings"]["cache_n"] != self._n_prefix:
                # The line merged with the last token of the prefix: evaluate the whole prompt.
                raw = self._transport(base_url, {**body, "cache_prompt": False}, api_key, timeout_s)
            return raw

    def _tokens(self, line: str) -> list[int]:
        body = {"messages": build_messages(line, self._prompt), **self._cfg["extra_body"]}
        text = self._post("/apply-template", body)["prompt"]
        ask = {"content": text, "add_special": True, "parse_special": True}
        return self._post("/tokenize", ask)["tokens"]

    def _save_prefix(self) -> None:
        """Evaluate the tokens that two prompts with unlike lines share, and save the state."""
        one, other = self._tokens("a"), self._tokens("7")
        n = next(i for i, (x, y) in enumerate(zip(one, other, strict=False)) if x != y)
        self._post("/completion", {"prompt": one[:n], "n_predict": 0, "cache_prompt": False})
        saved = self._post("/slots/0?action=save", {"filename": self._state})["n_saved"]
        if saved != n:
            raise RuntimeError(f"the server saved {saved} tokens of a prefix of {n}")
        self._n_prefix = n
