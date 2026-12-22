import logging
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.verifiers.client import (
    LLMClient,
    MissingAPIKeyError,
    ProviderNotConfiguredError,
    cache_key,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CANARY = "canary-not-a-real-key-123"
MSGS = [{"role": "user", "content": "is this window anomalous?"}]


class FakeTransport:
    def __init__(self):
        self.calls = []

    def __call__(self, base_url, body, api_key, timeout_s):
        self.calls.append((base_url, body, api_key, timeout_s))
        return {
            "choices": [{"message": {"content": '{"verdict": "normal"}'}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        }


def make_cfg(tmp_path, **over):
    cfg = {
        "model": "m",
        "provider": "provider-a",
        "base_url": "https://example.invalid/v1",
        "api_key_env": "LLM_API_KEY",
        "params": {"temperature": 0, "max_tokens": 16},
        "extra_body": {},
        "timeout_s": 5,
        "cache_dir": str(tmp_path / "cache"),
    }
    cfg.update(over)
    return cfg


def make_client(tmp_path, transport=None, **over):
    transport = transport or FakeTransport()
    client = LLMClient(make_cfg(tmp_path, **over), transport=transport, env={"LLM_API_KEY": CANARY})
    return client, transport


def test_s8_1_second_call_served_from_cache(tmp_path):
    """S8-1: same prompt, model and params -> second call is served from cache, no API call."""
    client, transport = make_client(tmp_path)
    first = client.complete(MSGS)
    second = client.complete(MSGS)
    assert len(transport.calls) == 1
    assert not first.cached and second.cached
    assert second.text == first.text
    assert (second.prompt_tokens, second.completion_tokens) == (11, 7)

    client.complete([{"role": "user", "content": "other"}])
    assert len(transport.calls) == 2
    other, t2 = make_client(tmp_path, params={"temperature": 0.5, "max_tokens": 16})
    other.complete(MSGS)
    assert len(t2.calls) == 1


def test_s8_1_cache_key_has_no_secret(tmp_path):
    """S8-1: the cache key and cache files hold no secret."""
    client, transport = make_client(tmp_path)
    resp = client.complete(MSGS)
    assert CANARY not in resp.key
    files = [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]
    assert files
    for p in files:
        assert CANARY not in p.name
        assert CANARY not in p.read_text(encoding="utf-8")
        assert "example.invalid" not in p.read_text(encoding="utf-8")
    other = LLMClient(
        make_cfg(tmp_path, base_url="https://other.invalid"),
        transport=FakeTransport(),
        env={"LLM_API_KEY": "different-key"},
    )
    assert other.complete(MSGS).key == resp.key
    same = {"provider": "provider-a"}
    assert cache_key(MSGS, "m", {"temperature": 0}, **same) == cache_key(
        MSGS, "m", {"temperature": 0}, **same
    )


def test_s8_1_cache_key_includes_provider(tmp_path):
    """S8-1: a second provider serving the same model id gets its own cache entry and a call."""
    params = {"temperature": 0}
    assert cache_key(MSGS, "m", params, provider="provider-a") != cache_key(
        MSGS, "m", params, provider="provider-b"
    )
    assert cache_key(MSGS, "m", params, provider=None) != cache_key(
        MSGS, "m", params, provider="provider-a"
    )
    client_a, transport_a = make_client(tmp_path)
    client_b, transport_b = make_client(tmp_path, provider="provider-b")
    first = client_a.complete(MSGS)
    second = client_b.complete(MSGS)
    assert len(transport_a.calls) == 1 and len(transport_b.calls) == 1
    assert not second.cached and second.key != first.key
    assert client_a.complete(MSGS).cached  # provider A still hits its own entry


def test_s8_1_tokens_and_latency_logged(tmp_path, caplog):
    """S8-1: tokens and latency are logged per call; the secret is never logged."""
    client, _ = make_client(tmp_path)
    with caplog.at_level(logging.INFO, logger="cascadelad"):
        client.complete(MSGS)
        client.complete(MSGS)
    lines = [r.getMessage() for r in caplog.records if "llm call" in r.getMessage()]
    assert len(lines) == 2
    for line in lines:
        assert "prompt_tokens=11" in line
        assert "completion_tokens=7" in line
        assert "latency_ms=" in line
    assert "cached=False" in lines[0] and "cached=True" in lines[1]
    assert CANARY not in caplog.text
    assert client.stats == {
        "calls": 2,
        "cache_hits": 1,
        "prompt_tokens": 22,
        "completion_tokens": 14,
    }


@pytest.mark.parametrize("env", [{}, {"LLM_API_KEY": ""}])
def test_s8_1_missing_api_key_fails_before_call(tmp_path, env):
    """S8-1: a missing API key fails with a clear error before any call."""
    transport = FakeTransport()
    with pytest.raises(MissingAPIKeyError, match="LLM_API_KEY"):
        LLMClient(make_cfg(tmp_path), transport=transport, env=env)
    assert transport.calls == []


def test_s8_1_unconfigured_provider_fails_before_call(tmp_path):
    """S8-1: base_url null and a cache miss -> clear error, no transport call."""
    client, transport = make_client(tmp_path, base_url=None)
    with pytest.raises(ProviderNotConfiguredError):
        client.complete(MSGS)
    assert transport.calls == []


@pytest.mark.parametrize("name", ["qwen3_5_9b", "llama3_1_8b"])
def test_s8_1_llm_configs_compose(name):
    """S8-1: both llm configs compose, temperature 0, env-var name only, no key value."""
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"llm={name}", "run_name=t"])
        root = compose(config_name="config", overrides=["run_name=t"])
    assert "llm" not in root
    llm = OmegaConf.to_container(cfg.llm, resolve=True)
    assert llm["params"]["temperature"] == 0
    assert llm["api_key_env"] == "LLM_API_KEY"
    text = str(llm).lower()
    assert "sk-" not in text and "bearer" not in text
