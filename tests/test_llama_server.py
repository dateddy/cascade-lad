import hashlib

import pytest

from cascadelad.verifiers.llama_server import ModelFileError, check_model_file, check_server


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
