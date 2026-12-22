"""Cached chat-completions client for the LLM verifier (S8-1).

The API key is read from an environment variable, and only when a call is really made, so cached
runs replay offline without one. It never enters the cache key, the cache file, the logs or any
config.

Only a usable response is cached. Network errors, timeouts, HTTP 429 and 5xx are retried with
backoff (D-f18d); a response with reasoning (D-1e64), without content or without choices raises.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

Transport = Callable[[str, dict, str, float], dict]

HTTP_TOO_MANY_REQUESTS = 429
HTTP_SERVER_ERROR_MIN = 500
REASONING_FIELDS = ("reasoning_content", "reasoning")
THINK_TAGS = ("<think>", "</think>")


class MissingAPIKeyError(RuntimeError):
    """A cache miss needs a call but the API key env variable is unset or empty."""


class ProviderNotConfiguredError(RuntimeError):
    """A cache miss needs a provider but base_url is null."""


class LLMTransportError(RuntimeError):
    """A retryable failure (network, timeout, HTTP 429 or 5xx) outlasted every retry."""


class LLMHTTPError(RuntimeError):
    """The provider refused the request with an HTTP status that is not retried."""


class MalformedResponseError(RuntimeError):
    """The response is not a chat completion with one text message."""


class EmptyContentError(RuntimeError):
    """The message content is null or blank."""


class ReasoningInResponseError(RuntimeError):
    """The response holds reasoning although thinking must be off (D-1e64)."""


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
    latency_ms: float  # of the provider call that produced the text, also on a cache hit
    cached: bool
    key: str
    finish_reason: str | None
    cache_read_ms: float | None = None  # None when the call was real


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


def _is_retryable_status(status: int) -> bool:
    return status == HTTP_TOO_MANY_REQUESTS or status >= HTTP_SERVER_ERROR_MIN


def _usage(raw: object) -> tuple[int, int]:
    """(prompt, completion) tokens; 0 for a count the provider did not report."""
    usage = raw.get("usage") if isinstance(raw, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def _usable_text(raw: object) -> tuple[str, str | None]:
    """(content, finish_reason) of the first choice; raises when it must not be used."""
    try:
        choice = raw["choices"][0]
        message = choice["message"]
        content = message["content"]
        finish_reason = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise MalformedResponseError(
            "response has no choices[0].message.content; not cached"
        ) from None
    for field in REASONING_FIELDS:
        if message.get(field):
            raise ReasoningInResponseError(
                f"message.{field} is not empty: thinking is still on; not cached"
            )
    if content is not None and not isinstance(content, str):
        raise MalformedResponseError(
            f"message.content is {type(content).__name__}, expected a string; not cached"
        )
    if content is None or not content.strip():
        raise EmptyContentError(
            f"message.content is null or blank (finish_reason={finish_reason}); not cached"
        )
    if any(tag in content for tag in THINK_TAGS):
        raise ReasoningInResponseError(
            "message.content holds a <think> tag: thinking is still on; not cached"
        )
    return content, finish_reason


class LLMClient:
    def __init__(
        self,
        cfg: Mapping,
        transport: Transport = http_transport,
        env: Mapping[str, str] | None = None,
        logger: logging.Logger | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._cfg = cfg
        self._transport = transport
        self._log = logger or logging.getLogger("cascadelad")
        self._env = os.environ if env is None else env
        self._sleep = sleep
        # api: responses really received (rejected ones too, they cost tokens) and retries;
        # cache: calls answered from disk.
        self.stats = {
            "api": {"calls": 0, "retries": 0, "prompt_tokens": 0, "completion_tokens": 0},
            "cache": {"hits": 0, "prompt_tokens": 0, "completion_tokens": 0},
        }

    def _api_key(self) -> str:
        var = self._cfg["api_key_env"]
        key = (self._env.get(var) or "").strip()
        if not key:
            raise MissingAPIKeyError(
                f"API key missing: set the environment variable {var}. "
                "The key is read from the environment only, never from configs."
            )
        return key

    def _request_params(self) -> dict:
        return {**dict(self._cfg.get("params") or {}), **dict(self._cfg.get("extra_body") or {})}

    def _call_with_retry(self, body: dict) -> tuple[dict, float]:
        """(raw response, latency in ms of the successful attempt), retrying with backoff."""
        if self._cfg.get("base_url") is None:
            raise ProviderNotConfiguredError(
                "llm.base_url is null: this llm config has no provider, so no call is made."
            )
        api_key = self._api_key()
        retry = self._cfg["retry"]
        max_retries = int(retry["max_retries"])
        delay = float(retry["backoff_initial_s"])
        for attempt in range(max_retries + 1):
            start = time.perf_counter()
            try:
                raw = self._transport(
                    self._cfg["base_url"], body, api_key, float(self._cfg["timeout_s"])
                )
                return raw, (time.perf_counter() - start) * 1000.0
            except urllib.error.HTTPError as err:  # a URLError subclass, so it comes first
                if not _is_retryable_status(err.code):
                    raise LLMHTTPError(f"provider returned HTTP {err.code}; not retried") from err
                cause: Exception = err
                what = f"HTTP {err.code}"
            except (OSError, http.client.HTTPException) as err:  # URLError, timeout, reset
                cause = err
                what = type(err).__name__
            except ValueError:  # the body of a 200 response is not JSON
                raise MalformedResponseError(
                    "response body is not valid JSON; not cached"
                ) from None
            if attempt == max_retries:
                raise LLMTransportError(f"{what} after {max_retries + 1} attempts") from cause
            wait = min(delay, float(retry["backoff_max_s"]))
            self._log.warning(
                "llm retry %d/%d after %s, waiting %.1fs", attempt + 1, max_retries, what, wait
            )
            self.stats["api"]["retries"] += 1
            self._sleep(wait)
            delay *= float(retry["backoff_multiplier"])
        raise AssertionError("unreachable")

    def complete(self, messages: Sequence[Mapping[str, str]]) -> LLMResponse:
        """Answer from the cache, or call the provider and cache a usable response."""
        model = self._cfg["model"]
        params = self._request_params()
        key = cache_key(messages, model, params, provider=self._cfg["provider"])
        path = Path(self._cfg["cache_dir"]) / key[:2] / f"{key}.json"

        start = time.perf_counter()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            resp = LLMResponse(
                text=data["text"],
                prompt_tokens=int(data["prompt_tokens"]),
                completion_tokens=int(data["completion_tokens"]),
                latency_ms=float(data["latency_ms"]),
                cached=True,
                key=key,
                finish_reason=data["finish_reason"],
                cache_read_ms=(time.perf_counter() - start) * 1000.0,
            )
            self.stats["cache"]["hits"] += 1
            self._count_tokens("cache", resp.prompt_tokens, resp.completion_tokens)
        else:
            body = {"model": model, "messages": [dict(m) for m in messages], **params}
            raw, latency_ms = self._call_with_retry(body)
            prompt_tokens, completion_tokens = _usage(raw)
            self.stats["api"]["calls"] += 1
            self._count_tokens("api", prompt_tokens, completion_tokens)
            text, finish_reason = _usable_text(raw)
            resp = LLMResponse(
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                cached=False,
                key=key,
                finish_reason=finish_reason,
            )
            self._write_cache(path, resp, raw, messages, model, params, self._cfg["provider"])

        self._log.info(
            "llm call key=%s cached=%s prompt_tokens=%d completion_tokens=%d latency_ms=%.1f "
            "cache_read_ms=%s finish_reason=%s",
            key[:12],
            resp.cached,
            resp.prompt_tokens,
            resp.completion_tokens,
            resp.latency_ms,
            "-" if resp.cache_read_ms is None else f"{resp.cache_read_ms:.1f}",
            resp.finish_reason,
        )
        return resp

    def _count_tokens(self, source: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.stats[source]["prompt_tokens"] += prompt_tokens
        self.stats[source]["completion_tokens"] += completion_tokens

    @staticmethod
    def _write_cache(
        path: Path,
        resp: LLMResponse,
        raw: dict,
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
            "response": raw,
            "text": resp.text,
            "finish_reason": resp.finish_reason,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "latency_ms": resp.latency_ms,
            "created": datetime.now(timezone.utc).isoformat(),
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
