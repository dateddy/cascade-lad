"""Cached chat-completions client for the LLM verifier (S8-1).

The API key is read from an environment variable only. It never enters the cache key, the cache
file, the logs or any config.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

Transport = Callable[[str, dict, str, float], dict]


class MissingAPIKeyError(RuntimeError):
    """The API key env variable is unset or empty."""


class ProviderNotConfiguredError(RuntimeError):
    """A cache miss needs a provider but base_url is null."""


def http_transport(base_url: str, body: dict, api_key: str, timeout_s: float) -> dict:
    """POST to ``<base_url>/chat/completions`` and return the parsed JSON. Not used in tests."""
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cached: bool
    key: str


def cache_key(
    messages: Sequence[Mapping[str, str]], model: str, params: Mapping, *, provider: str | None
) -> str:
    """sha256 of messages, model, request params and provider. Holds no API key, no base_url.

    The provider is part of the key so two providers (or a local server) serving the same model
    id never share cached answers: precision and serving stack can change the output.
    """
    payload = {
        "messages": [dict(m) for m in messages],
        "model": model,
        "params": dict(params),
        "provider": provider,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class LLMClient:
    def __init__(
        self,
        cfg: Mapping,
        transport: Transport = http_transport,
        env: Mapping[str, str] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._cfg = cfg
        self._transport = transport
        self._log = logger or logging.getLogger("cascadelad")
        source = os.environ if env is None else env
        var = cfg["api_key_env"]
        key = source.get(var)
        if not key:
            raise MissingAPIKeyError(
                f"API key missing: set the environment variable {var}. "
                "The key is read from the environment only, never from configs."
            )
        self._api_key = key
        self.stats = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def _request_params(self) -> dict:
        return {**dict(self._cfg.get("params") or {}), **dict(self._cfg.get("extra_body") or {})}

    def complete(self, messages: Sequence[Mapping[str, str]]) -> LLMResponse:
        model = self._cfg["model"]
        params = self._request_params()
        key = cache_key(messages, model, params, provider=self._cfg["provider"])
        path = Path(self._cfg["cache_dir"]) / key[:2] / f"{key}.json"

        start = time.perf_counter()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            latency_ms = (time.perf_counter() - start) * 1000.0
            resp = LLMResponse(
                text=data["text"],
                prompt_tokens=int(data["prompt_tokens"]),
                completion_tokens=int(data["completion_tokens"]),
                latency_ms=latency_ms,
                cached=True,
                key=key,
            )
        else:
            if self._cfg.get("base_url") is None:
                raise ProviderNotConfiguredError(
                    "llm.base_url is null: a hosted provider is chosen at S8-4; "
                    "no call is made without one."
                )
            body = {"model": model, "messages": [dict(m) for m in messages], **params}
            start = time.perf_counter()
            raw = self._transport(
                self._cfg["base_url"], body, self._api_key, float(self._cfg["timeout_s"])
            )
            latency_ms = (time.perf_counter() - start) * 1000.0
            usage = raw.get("usage") or {}
            resp = LLMResponse(
                text=raw["choices"][0]["message"]["content"],
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=latency_ms,
                cached=False,
                key=key,
            )
            self._write_cache(path, resp, messages, model, params, self._cfg["provider"])

        self.stats["calls"] += 1
        self.stats["cache_hits"] += int(resp.cached)
        self.stats["prompt_tokens"] += resp.prompt_tokens
        self.stats["completion_tokens"] += resp.completion_tokens
        self._log.info(
            "llm call key=%s cached=%s prompt_tokens=%d completion_tokens=%d latency_ms=%.1f",
            key[:12],
            resp.cached,
            resp.prompt_tokens,
            resp.completion_tokens,
            resp.latency_ms,
        )
        return resp

    @staticmethod
    def _write_cache(
        path: Path,
        resp: LLMResponse,
        messages: Sequence[Mapping[str, str]],
        model: str,
        params: Mapping,
        provider: str | None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "key": resp.key,
            "provider": provider,
            "model": model,
            "params": dict(params),
            "messages": [dict(m) for m in messages],
            "text": resp.text,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "latency_ms": resp.latency_ms,
            "created": datetime.now(timezone.utc).isoformat(),
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
