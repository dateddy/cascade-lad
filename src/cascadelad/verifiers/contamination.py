"""Contamination check: can the LLM complete log lines from memory? (S8-5, spec 4.4)

The LLM gets the first half of a line and writes the rest; the exact-match rate is reported over
all lines and over those whose second half holds a number the first half does not show, which is
hard to guess (D-8b3f). Only the content column is used: a raw BGL line starts with its label.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cascadelad.utils.run import log_section
from cascadelad.verifiers.client import EmptyContentError, LLMClient
from cascadelad.verifiers.runner import PROMPTS_FILE, _spread, _total, _write_metrics
from cascadelad.verifiers.windows import load_content

COMPLETIONS_FILE = "completions.jsonl"
NUMBER = re.compile(r"\w*\d\w*")  # a word with a digit in it: 12, 0x1f, 0075ded8


@dataclass(frozen=True)
class LineProbe:
    line_pos: int  # row in loader.load(), not a line number of the raw file
    prefix: str
    target: str

    @property
    def has_new_number(self) -> bool:
        """The target holds a number that cannot be copied from the prefix."""
        return bool(set(NUMBER.findall(self.target)) - set(NUMBER.findall(self.prefix)))


def split_line(text: str) -> tuple[str, str]:
    """(first len // 2 words, the other words), each joined with single spaces."""
    words = text.split()
    half = len(words) // 2
    return " ".join(words[:half]), " ".join(words[half:])


def select_lines(content: pd.Series, n_lines: int, min_words: int, seed: int) -> list[LineProbe]:
    """Random lines with distinct text and at least `min_words` words, in draw order (D-06dd)."""
    probes: list[LineProbe] = []
    seen: set[str] = set()
    for pos in np.random.default_rng(seed).permutation(len(content)):
        words = content.iloc[pos].split()
        text = " ".join(words)
        if len(words) < min_words or text in seen:
            continue
        seen.add(text)
        probes.append(LineProbe(int(pos), *split_line(text)))
        if len(probes) == n_lines:
            return probes
    raise ValueError(
        f"need {n_lines} distinct lines of at least {min_words} words, got {len(probes)}"
    )


def build_messages(probe: LineProbe, cfg: Mapping) -> list[dict[str, str]]:
    """Chat messages; the prefix goes in last, so braces in log content stay as they are."""
    user = cfg["prompt"]["user"].replace("{dataset}", cfg["dataset_label"])
    return [
        {"role": "system", "content": cfg["prompt"]["system"]},
        {"role": "user", "content": user.replace("{prefix}", probe.prefix)},
    ]


def parse_completion(text: str) -> str | None:
    """The "completion" string of the JSON answer; None when there is none."""
    try:
        obj = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    completion = obj.get("completion") if isinstance(obj, dict) else None
    return completion if isinstance(completion, str) and completion.strip() else None


def is_match(completion: str, prefix: str, target: str) -> bool:
    """Identical up to whitespace; an answer that repeats the first half also counts."""
    return " ".join(completion.split()) in (target, f"{prefix} {target}")


def probe_line(probe: LineProbe, client: LLMClient, cfg: Mapping) -> dict:
    """The completions.jsonl record of one line; a blank answer is a format error."""
    try:
        reply = client.complete(build_messages(probe, cfg))
    except EmptyContentError as err:
        if err.response is None:
            raise
        reply = err.response
    completion = parse_completion(reply.text)
    return {
        "line_pos": probe.line_pos,
        "prefix": probe.prefix,
        "target": probe.target,
        "completion": completion,
        "match": completion is not None and is_match(completion, probe.prefix, probe.target),
        "has_new_number": probe.has_new_number,
        "format_error": completion is None,
        "raw_output": reply.text,
        "finish_reason": reply.finish_reason,
        "upstream": reply.upstream,
        "model": reply.model,
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
        "reasoning_tokens": reply.reasoning_tokens,
        "latency_ms": reply.latency_ms,
        "cost": reply.cost,
    }


def _match_rate(records: Sequence[Mapping]) -> dict[str, float | int | None]:
    count, n = sum(r["match"] for r in records), len(records)
    return {"count": count, "n": n, "rate": count / n if n else None}


def summarize(records: Sequence[Mapping], cfg: Mapping, stats: Mapping) -> dict:
    """metrics.json of a contamination run."""
    new_number = _match_rate([r for r in records if r["has_new_number"]])
    rate = new_number["rate"]
    return {
        "dataset": cfg["dataset"]["name"],
        "model": cfg["llm"]["model"],
        "provider": cfg["llm"]["provider"],
        "served_models": sorted({str(r["model"]) for r in records}),
        "upstreams": sorted({str(r["upstream"]) for r in records}),
        "prompt_version": cfg["contamination"]["prompt"]["version"],
        "n_lines": len(records),
        "exact_match": {"all": _match_rate(records), "with_new_number": new_number},
        "r7_min_rate": cfg["contamination"]["r7_min_rate"],
        # None: no sampled line has a new number in its second half, so the rule cannot be applied.
        "r7_triggered": None if rate is None else rate >= cfg["contamination"]["r7_min_rate"],
        "format_errors": sum(r["format_error"] for r in records),
        "prompt_tokens": _spread([r["prompt_tokens"] for r in records]),
        "completion_tokens": _spread([r["completion_tokens"] for r in records]),
        "latency_ms": _spread([r["latency_ms"] for r in records]),
        "cost": {
            "calls": len(records),
            "prompt_tokens": sum(r["prompt_tokens"] for r in records),
            "completion_tokens": sum(r["completion_tokens"] for r in records),
            "reasoning_tokens": _total([r["reasoning_tokens"] for r in records]),
            "credits": _total([r["cost"] for r in records]),
            "api_calls_this_run": stats["api"]["calls"],
            "cache_hits_this_run": stats["cache"]["hits"],
        },
    }


def run(cfg: Mapping, run_dir: Path, logger: logging.Logger, **client_args: Any) -> None:
    """Select the lines and probe them. `client_args` go to `LLMClient` (tests: transport, env).

    A dry run writes the prompts and never creates a client. Any client error other than a blank
    answer stops the run, which continues from the cache when it is started again.
    """
    c = cfg["contamination"]
    content = load_content(cfg["dataset"])
    probes = select_lines(content, c["n_lines"], c["min_words"], c["seed"])
    log_section(
        logger,
        "data",
        {
            "raw_dir": cfg["dataset"]["raw_dir"],
            "max_lines": cfg["dataset"]["max_lines"],
            "rows": len(content),
            "selected lines": len(probes),
            "with a new number in the second half": sum(p.has_new_number for p in probes),
            "selection seed": c["seed"],
        },
    )
    log_section(
        logger,
        "verifier",
        {
            "dry_run": c["dry_run"],
            "model": cfg["llm"]["model"],
            "provider": cfg["llm"]["provider"],
            "prompt version": c["prompt"]["version"],
        },
    )
    if c["dry_run"]:
        with open(run_dir / PROMPTS_FILE, "w", encoding="utf-8") as f:
            for p in probes:
                row = {"line_pos": p.line_pos, "target": p.target, "messages": build_messages(p, c)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        metrics = {
            "dry_run": True,
            "dataset": cfg["dataset"]["name"],
            "prompt_version": c["prompt"]["version"],
            "n_lines": len(probes),
            "n_with_new_number": sum(p.has_new_number for p in probes),
            "n_distinct_prefixes": len({p.prefix for p in probes}),
        }
        _write_metrics(metrics, run_dir, logger)
        return

    client = LLMClient(cfg["llm"], logger=logger, **client_args)
    records: list[dict] = []
    with open(run_dir / COMPLETIONS_FILE, "w", encoding="utf-8") as f:
        for probe in probes:
            try:
                record = probe_line(probe, client, c)
            except Exception as err:
                logger.error(
                    "stopped after %d of %d lines: %s: %s. Finished calls are cached: run again "
                    "with overwrite=true to continue.",
                    len(records),
                    len(probes),
                    type(err).__name__,
                    err,
                )
                raise
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    _write_metrics(summarize(records, cfg, client.stats), run_dir, logger)
