import http.client
import json
import logging
import urllib.error
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.verifiers.client import (
    EmptyContentError,
    LLMClient,
    LLMHTTPError,
    LLMTransportError,
    MalformedResponseError,
    MissingAPIKeyError,
    ProviderNotConfiguredError,
    ReasoningInResponseError,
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
        "retry": {
            "max_retries": 2,
            "backoff_initial_s": 1,
            "backoff_multiplier": 10,
            "backoff_max_s": 5,
        },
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
        "api": {"calls": 1, "retries": 0, "prompt_tokens": 11, "completion_tokens": 7},
        "cache": {"hits": 1, "prompt_tokens": 11, "completion_tokens": 7},
    }


@pytest.mark.parametrize("env", [{}, {"LLM_API_KEY": ""}])
def test_s8_1_missing_api_key_fails_before_call(tmp_path, env):
    """S8-1: on a cache miss a missing API key fails with a clear error before any call."""
    transport = FakeTransport()
    client = LLMClient(make_cfg(tmp_path), transport=transport, env=env)
    with pytest.raises(MissingAPIKeyError, match="LLM_API_KEY"):
        client.complete(MSGS)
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


def http_error(code):
    return urllib.error.HTTPError("https://example.invalid", code, "status", {}, None)


def completion(content="{}", finish_reason="stop", **message):
    return {
        "id": "raw-id",
        "choices": [
            {"message": {"content": content, **message}, "finish_reason": finish_reason, "index": 0}
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "extra": {"n": 1}},
    }


class ScriptedTransport:
    """Raises or returns each scripted outcome in turn; the last one repeats."""

    def __init__(self, *outcomes):
        self.outcomes = outcomes
        self.n_calls = 0

    def __call__(self, base_url, body, api_key, timeout_s):
        outcome = self.outcomes[min(self.n_calls, len(self.outcomes) - 1)]
        self.n_calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def scripted_client(tmp_path, *outcomes, **over):
    transport, waits = ScriptedTransport(*outcomes), []
    client = LLMClient(
        make_cfg(tmp_path, **over),
        transport=transport,
        env={"LLM_API_KEY": CANARY},
        sleep=waits.append,
    )
    return client, transport, waits


def cache_files(tmp_path):
    return [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]


RETRYABLE = [
    http_error(429),
    http_error(500),
    http_error(503),
    urllib.error.URLError("no route"),
    TimeoutError("timed out"),
    ConnectionResetError("reset"),
    http.client.RemoteDisconnected("closed"),
]


@pytest.mark.parametrize("error", RETRYABLE, ids=lambda e: f"{type(e).__name__}-{e}")
def test_s8_1_retryable_error_then_success(tmp_path, error, caplog):
    """S8-1, D-f18d: network errors, timeouts, 429 and 5xx are retried, then cached."""
    client, transport, waits = scripted_client(tmp_path, error, completion())
    with caplog.at_level(logging.INFO, logger="cascadelad"):
        assert client.complete(MSGS).text == "{}"
    assert transport.n_calls == 2 and len(waits) == 1
    assert client.stats["api"]["calls"] == 1 and client.stats["api"]["retries"] == 1
    assert len(cache_files(tmp_path)) == 1
    assert CANARY not in caplog.text


@pytest.mark.parametrize("error", RETRYABLE, ids=lambda e: f"{type(e).__name__}-{e}")
def test_s8_1_retries_exhausted_raises_not_cached(tmp_path, error):
    """S8-1, D-f18d: after max_retries the error is raised and nothing is cached."""
    client, transport, _ = scripted_client(tmp_path, error)
    with pytest.raises(LLMTransportError, match="after 3 attempts"):
        client.complete(MSGS)
    assert transport.n_calls == 1 + 2
    assert cache_files(tmp_path) == []


def test_s8_1_backoff_from_config(tmp_path):
    """S8-1: number of retries and waits come from llm.retry; the wait is capped."""
    retry = {"max_retries": 3, "backoff_initial_s": 1, "backoff_multiplier": 3, "backoff_max_s": 5}
    client, transport, waits = scripted_client(tmp_path, http_error(503), retry=retry)
    with pytest.raises(LLMTransportError):
        client.complete(MSGS)
    assert transport.n_calls == 4
    assert waits == [1, 3, 5]


@pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
def test_s8_1_other_4xx_raises_at_once(tmp_path, code):
    """S8-1: any other 4xx raises on the first attempt and is not cached."""
    client, transport, waits = scripted_client(tmp_path, http_error(code))
    with pytest.raises(LLMHTTPError, match=str(code)):
        client.complete(MSGS)
    assert transport.n_calls == 1 and waits == []
    assert cache_files(tmp_path) == []


@pytest.mark.parametrize(
    "raw",
    [
        completion(reasoning_content="step 1"),
        completion(reasoning="step 1"),
        completion(content=None, reasoning_content="step 1", finish_reason="length"),
        completion(content="<think>step 1</think>{}"),
        completion(content="step 1</think>{}"),
    ],
)
def test_s8_1_reasoning_raises_not_cached(tmp_path, raw):
    """S8-1, D-1e64: a response that holds reasoning raises; its tokens are still counted."""
    client, transport, _ = scripted_client(tmp_path, raw)
    with pytest.raises(ReasoningInResponseError):
        client.complete(MSGS)
    assert transport.n_calls == 1
    assert cache_files(tmp_path) == []
    assert client.stats["api"]["completion_tokens"] == 7


@pytest.mark.parametrize("value", [None, ""])
def test_s8_1_empty_reasoning_field_accepted(tmp_path, value):
    """S8-1: a null or empty reasoning field is not reasoning."""
    client, _, _ = scripted_client(tmp_path, completion(reasoning_content=value, reasoning=value))
    assert client.complete(MSGS).text == "{}"


@pytest.mark.parametrize("content", [None, "", " \n"])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_s8_1_empty_content_raises_not_cached(tmp_path, content, finish_reason):
    """S8-1: null or blank content raises a clear error, whatever the finish_reason."""
    client, transport, _ = scripted_client(tmp_path, completion(content, finish_reason))
    with pytest.raises(EmptyContentError, match=finish_reason):
        client.complete(MSGS)
    assert transport.n_calls == 1
    assert cache_files(tmp_path) == []


@pytest.mark.parametrize(
    "outcome",
    [{}, {"choices": []}, {"error": "x"}, [], completion(content=["{}"]), json.loads],
)
def test_s8_1_malformed_response_raises_not_cached(tmp_path, outcome):
    """S8-1: a 200 response that is not a chat completion raises and is not cached."""
    if outcome is json.loads:
        outcome = json.JSONDecodeError("Expecting value", "<html>", 0)
    client, transport, _ = scripted_client(tmp_path, outcome)
    with pytest.raises(MalformedResponseError):
        client.complete(MSGS)
    assert transport.n_calls == 1
    assert cache_files(tmp_path) == []


def test_s8_1_length_cached_with_finish_reason(tmp_path):
    """S8-1: a cut answer is cached and finish_reason reaches the caller, also on a hit."""
    client, transport, _ = scripted_client(tmp_path, completion('{"reason": "cu', "length"))
    first, second = client.complete(MSGS), client.complete(MSGS)
    assert transport.n_calls == 1 and second.cached
    assert first.finish_reason == second.finish_reason == "length"


def test_s8_1_record_holds_raw_response(tmp_path):
    """S8-1, D-21ca: the record holds the raw response, finish_reason, tokens, latency, time."""
    raw = completion()
    client, _, _ = scripted_client(tmp_path, raw)
    resp = client.complete(MSGS)
    (path,) = cache_files(tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["response"] == raw
    assert record["finish_reason"] == "stop"
    assert (record["prompt_tokens"], record["completion_tokens"]) == (11, 7)
    assert record["latency_ms"] == resp.latency_ms
    assert record["created"]


def test_s8_1_cache_hit_keeps_original_latency(tmp_path):
    """S8-1: a hit returns the latency of the original call; the cache read is separate."""
    client, _, _ = scripted_client(tmp_path, completion())
    first = client.complete(MSGS)
    (path,) = cache_files(tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["latency_ms"] = 98765.5  # no real read takes this long
    path.write_text(json.dumps(record), encoding="utf-8")
    second = client.complete(MSGS)
    assert first.cache_read_ms is None
    assert second.latency_ms == 98765.5
    assert 0 <= second.cache_read_ms < 98765.5


def test_s8_1_cache_hit_needs_no_api_key(tmp_path):
    """S8-1: replay from the cache works offline, without a key or a transport."""
    client, _ = make_client(tmp_path)
    text = client.complete(MSGS).text
    transport = FakeTransport()
    offline = LLMClient(make_cfg(tmp_path, base_url=None), transport=transport, env={})
    resp = offline.complete(MSGS)
    assert resp.cached and resp.text == text
    assert transport.calls == []


def test_s8_1_provider_configs():
    """D-1e64: DeepInfra and Together configs differ only in provider, endpoint and key variable."""
    llm = CONFIGS / "llm"
    main = OmegaConf.to_container(OmegaConf.load(llm / "qwen3_5_9b.yaml"))
    fallback = OmegaConf.to_container(OmegaConf.load(llm / "qwen3_5_9b_together.yaml"))
    assert main["provider"] == "deepinfra"
    assert main["base_url"] == "https://api.deepinfra.com/v1/openai"
    assert fallback["provider"] == "together"
    assert fallback["api_key_env"] != main["api_key_env"]
    assert main["extra_body"] == {"reasoning": {"enabled": False}}
    changed = {k for k in main if main[k] != fallback[k]}
    assert main.keys() == fallback.keys()
    assert changed == {"name", "provider", "base_url", "api_key_env"}


def test_top_logprobs_survive_the_cache(tmp_path):
    raw = {"choices": [{"message": {"content": "A"}}]}
    plain, _ = make_client(tmp_path / "plain", lambda *args: raw)
    assert plain.complete(MSGS).top_logprobs is None
    first_token = {"token": "A", "top_logprobs": [{"token": "A", "logprob": -0.5}]}
    raw["choices"][0]["logprobs"] = {"content": [first_token]}
    client, _ = make_client(tmp_path / "asked", lambda *args: raw)
    first, second = client.complete(MSGS), client.complete(MSGS)
    assert second.cached and not first.cached
    assert first.top_logprobs == second.top_logprobs == (("A", -0.5),)
