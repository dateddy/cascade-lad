import hashlib
import logging

import pytest

from cascadelad.verifiers.llama_server import (
    ModelFileError,
    PinnedServer,
    check_model_file,
    check_server,
)


def make_cfg(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"weights")
    return {
        "model_file": str(path),
        "sha256": hashlib.sha256(b"weights").hexdigest(),
        "base_url": "http://127.0.0.1:1/v1",
        "timeout_s": 1,
    }


def test_wrong_model_file_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    check_model_file(cfg["model_file"], cfg["sha256"])
    with pytest.raises(ModelFileError, match="expected 000"):
        check_model_file(cfg["model_file"], "0" * 64)
    with pytest.raises(ModelFileError, match="not found"):
        check_model_file(tmp_path / "absent.gguf", cfg["sha256"])


def test_server_with_another_model_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    other = tmp_path / "other.gguf"
    other.write_bytes(b"weights")  # equal bytes, but not the pinned path: stay strict
    with pytest.raises(ModelFileError, match="has loaded"):
        check_server(cfg, lambda url, t: {"model_path": str(other)})
    with pytest.raises(ModelFileError, match="has loaded"):
        check_server(cfg, lambda url, t: {"model_path": "m.gguf"})


def test_server_reports_its_build(tmp_path):
    cfg, seen = make_cfg(tmp_path), []

    def props(url, timeout_s):
        seen.append(url)
        return {"model_path": cfg["model_file"], "build_info": "b1-abc"}

    assert check_server(cfg, props) == {"build": "b1-abc", "sha256": cfg["sha256"]}
    assert seen == ["http://127.0.0.1:1/props"]


PROMPT = {
    "version": "t",
    "system": "s",
    "user": "Message: {line}",
    "max_chars": 9,
    "empty_line": "-",
}


class FakeServer:
    """One character is one token; `cache_n` of the answers comes from `reused`."""

    def __init__(self, reused=(9, 9, 9), restored=9):
        self.log, self.reused, self.restored = [], list(reused), restored

    def post(self, url, body, timeout_s):
        path = url.removeprefix("http://127.0.0.1:1")
        self.log.append(path)
        if path == "/apply-template":
            return {"prompt": body["messages"][1]["content"]}
        if path == "/tokenize":
            return {"tokens": [ord(c) for c in body["content"]]}
        if path == "/completion":
            assert len(body["prompt"]) == 9
            return {}
        return {"n_saved": 9} if path.endswith("save") else {"n_restored": self.restored}

    def transport(self, base_url, body, api_key, timeout_s):
        self.log.append("whole" if body.get("cache_prompt") is False else "chat")
        return {"timings": {"cache_n": self.reused.pop(0)}}

    def pinned(self, cfg, **kwargs):
        log = logging.getLogger("test")
        return PinnedServer(cfg, PROMPT, log, transport=self.transport, post=self.post, **kwargs)


def local_cfg(tmp_path, **kwargs):
    return {**make_cfg(tmp_path), "model": "m", "extra_body": {}, **kwargs}


def test_pinned_server_is_checked_once_before_the_first_call(tmp_path):
    fake, checks = FakeServer(), []
    server = fake.pinned(local_cfg(tmp_path), check=lambda c: checks.append(1) or {"build": "b"})
    assert server.server is None and fake.log == [] and checks == []
    server("u", {}, "k", 1)
    server("u", {}, "k", 1)
    assert checks == [1]
    assert server.server == {"build": "b", "prefix_tokens": 9}
    restore = "/slots/0?action=restore"
    assert fake.log[-5:] == ["/slots/0?action=save", restore, "chat", restore, "chat"]


def test_a_prompt_that_does_not_reuse_the_whole_prefix_is_evaluated_whole(tmp_path):
    fake = FakeServer(reused=(5, 0))
    fake.pinned(local_cfg(tmp_path), check=lambda c: {})("u", {}, "k", 1)
    assert fake.log[-2:] == ["chat", "whole"]


def test_a_prefix_that_is_not_restored_raises(tmp_path):
    fake = FakeServer(restored=4)
    with pytest.raises(RuntimeError, match="4 tokens, saved 9"):
        fake.pinned(local_cfg(tmp_path), check=lambda c: {})("u", {}, "k", 1)
    assert "chat" not in fake.log


def test_failed_check_sends_no_call(tmp_path):
    fake = FakeServer()
    with pytest.raises(ModelFileError):
        fake.pinned(local_cfg(tmp_path, sha256="0" * 64))("u", {}, "k", 1)
    assert fake.log == []
