"""S8-4: the client behind OpenRouter: pinned upstream, errors inside a 200 body, metadata."""

import io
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
    ReasoningInResponseError,
    UpstreamMismatchError,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CANARY = "canary-not-a-real-key-123"
MSGS = [{"role": "user", "content": "window"}]
MODEL_ID = "qwen/qwen3.5-9b-20260301"


def completion(content="{}", provider="DeepInfra", **message):
    raw = {
        "model": MODEL_ID,
        "choices": [{"message": {"content": content, **message}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "cost": 0.0002,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }
    return raw if provider is None else {**raw, "provider": provider}


def body_error(code, message="upstream says no"):
    return {"error": {"code": code, "message": message}}


class Client:
    """An LLMClient on scripted outcomes (the last one repeats), with its calls and waits."""

    def __init__(self, tmp_path, *outcomes, **over):
        self.cache_dir, self.n_calls, self.waits = tmp_path / "cache", 0, []

        def transport(base_url, body, api_key, timeout_s):
            outcome = outcomes[min(self.n_calls, len(outcomes) - 1)]
            self.n_calls += 1
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        cfg = {
            "model": "m",
            "provider": "gateway",
            "base_url": "https://example.invalid/v1",
            "api_key_env": "K",
            "expected_upstream": "DeepInfra",
            "params": {"temperature": 0},
            "timeout_s": 5,
            "retry": {
                "max_retries": 2,
                "backoff_initial_s": 1,
                "backoff_multiplier": 2,
                "backoff_max_s": 5,
            },
            "cache_dir": str(self.cache_dir),
            **over,
        }
        self.llm = LLMClient(cfg, transport, env={"K": CANARY}, sleep=self.waits.append)

    def complete(self):
        return self.llm.complete(MSGS)

    def cached(self):
        return [p for p in self.cache_dir.rglob("*") if p.is_file()]


@pytest.mark.parametrize("name", ["DeepInfra", "deepinfra", "DEEPINFRA"])
def test_s8_4_upstream_match_any_case(tmp_path, name):
    client = Client(tmp_path, completion(provider=name))
    assert client.complete().upstream == name
    assert len(client.cached()) == 1


@pytest.mark.parametrize("name", ["Together", "", None, 3])
def test_s8_4_upstream_wrong_or_missing_raises_not_cached(tmp_path, name):
    client = Client(tmp_path, completion(provider=name))
    with pytest.raises(UpstreamMismatchError, match="DeepInfra"):
        client.complete()
    assert client.n_calls == 1 and client.cached() == []
    assert client.llm.stats["api"]["completion_tokens"] == 7  # the answer was still paid for


@pytest.mark.parametrize("name", ["Together", None])
def test_s8_4_no_expected_upstream_unchanged(tmp_path, name):
    """Direct providers: without the key (or with null) the provider field is not checked."""
    client = Client(tmp_path, completion(provider=name), expected_upstream=None)
    del client.llm._cfg["expected_upstream"]
    assert client.complete().text == "{}"
    assert len(client.cached()) == 1


@pytest.mark.parametrize("code", [429, 500, 502, 503, "429"])
def test_s8_4_body_error_429_then_success(tmp_path, code):
    client = Client(tmp_path, body_error(code), completion())
    assert client.complete().text == "{}"
    assert client.n_calls == 2 and client.waits == [1]
    assert client.llm.stats["api"]["retries"] == 1
    assert len(client.cached()) == 1


def test_s8_4_body_error_429_exhausted_raises_not_cached(tmp_path):
    client = Client(tmp_path, body_error(429, "rate limited"))
    with pytest.raises(LLMTransportError, match="429.*after 3 attempts: rate limited"):
        client.complete()
    assert client.n_calls == 3 and client.cached() == []


@pytest.mark.parametrize("code", [400, 402, 404])
def test_s8_4_body_error_400_raises_not_cached(tmp_path, code):
    client = Client(tmp_path, body_error(code))
    with pytest.raises(LLMHTTPError, match=f"error {code} in an HTTP 200 body.*says no"):
        client.complete()
    assert client.n_calls == 1 and client.waits == [] and client.cached() == []


def test_s8_4_choice_error_not_cached(tmp_path):
    """Generation that failed half way is retried; its partial text is never an answer."""
    partial = completion('{"reason": "cu')
    partial["choices"][0].update(finish_reason="error", **body_error(502))
    client = Client(tmp_path, partial, completion())
    assert client.complete().text == "{}"
    assert client.n_calls == 2 and len(client.cached()) == 1

    partial["choices"][0]["error"]["code"] = 400
    failing = Client(tmp_path / "b", partial)
    with pytest.raises(LLMHTTPError, match="400"):
        failing.complete()
    assert failing.cached() == []


def test_s8_4_reasoning_details_raises(tmp_path):
    """OpenRouter can send reasoning as a list of typed parts; an empty list is no reasoning."""
    details = [{"type": "reasoning.text", "text": "step 1"}]
    client = Client(tmp_path, completion(reasoning_details=details))
    with pytest.raises(ReasoningInResponseError, match="reasoning_details"):
        client.complete()
    assert client.cached() == []
    assert Client(tmp_path, completion(reasoning_details=[])).complete().text == "{}"


@pytest.mark.parametrize("code", [404, 503])
def test_s8_4_error_message_redacts_key(tmp_path, code, caplog):
    """The provider's message reaches the exception (why no endpoint matched), the key never."""
    text = f"No endpoints found for\n{CANARY} " + "x" * 1000
    body = json.dumps({"error": {"code": code, "message": text}}).encode()
    http = [
        urllib.error.HTTPError("https://example.invalid", code, "s", {}, io.BytesIO(body))
        for _ in range(3)
    ]
    for outcomes in (http, [body_error(code, text)]):
        client = Client(tmp_path, *outcomes)
        with caplog.at_level(logging.INFO, logger="cascadelad"):
            with pytest.raises((LLMHTTPError, LLMTransportError)) as info:
                client.complete()
        assert "No endpoints found for [API key]" in str(info.value)
        assert len(str(info.value)) < 400
        assert CANARY not in str(info.value) and CANARY not in caplog.text


def test_s8_4_metadata_on_call_and_hit(tmp_path, caplog):
    client = Client(tmp_path, completion())
    with caplog.at_level(logging.INFO, logger="cascadelad"):
        first, second = client.complete(), client.complete()
    assert not first.cached and second.cached
    for resp in (first, second):
        assert (resp.upstream, resp.model) == ("DeepInfra", MODEL_ID)
        assert (resp.reasoning_tokens, resp.cost) == (0, 0.0002)
    (line,) = [r.getMessage() for r in caplog.records if "llm response" in r.getMessage()]
    assert f"upstream=DeepInfra model={MODEL_ID} reasoning_tokens=0" in line


def test_s8_4_empty_content_error_keeps_response(tmp_path):
    client = Client(tmp_path, completion(content=None))
    with pytest.raises(EmptyContentError) as info:
        client.complete()
    resp = info.value.response
    assert (resp.text, resp.finish_reason, resp.cached) == ("", "stop", False)
    assert (resp.prompt_tokens, resp.completion_tokens, resp.cost) == (11, 7, 0.0002)
    assert client.cached() == []


def test_s8_4_openrouter_config():
    """D-b744: pinned to DeepInfra; params, timeout, retry and cache as in the direct one."""
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name="config", overrides=["llm=qwen3_5_9b_openrouter", "run_name=t"])
    llm = OmegaConf.to_container(cfg.llm, resolve=True)
    direct = OmegaConf.to_container(OmegaConf.load(CONFIGS / "llm" / "qwen3_5_9b.yaml"))
    for key in ("params", "timeout_s", "retry", "cache_dir"):
        assert llm[key] == direct[key]
    assert llm["provider"] == "openrouter-deepinfra"
    assert llm["base_url"] == "https://openrouter.ai/api/v1"
    assert llm["model"] == "qwen/qwen3.5-9b"
    assert llm["api_key_env"] == "OPENROUTER_API_KEY"
    assert llm["expected_upstream"] == "DeepInfra"
    assert llm["extra_body"] == {
        "provider": {
            "only": ["deepinfra"],
            "allow_fallbacks": False,
            "require_parameters": True,
            "quantizations": ["bf16"],
        },
        "reasoning": {"enabled": False},
    }
