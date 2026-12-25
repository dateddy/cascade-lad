"""Run the verifier on a list of windows and write the verdicts (S8-4).

`run_windows` takes any list of prompts, so the smoke test, the pilot and LLM-only share it. An
answer without content is a format error of its window; every other client error stops the run,
which continues from the cache when it is started again. The pilot (S8-10) takes every window of
the validation period that has a new template. LLM-only takes every window of a split, or only its
new-template windows for the repeat runs of D-205e.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cascadelad.data.prepare import processed_key
from cascadelad.data.vocab import Vocab
from cascadelad.utils.run import log_section
from cascadelad.verifiers.client import (
    EmptyContentError,
    LLMClient,
    LLMResponse,
    ReasoningInResponseError,
)
from cascadelad.verifiers.new_templates import (
    TemplateKey,
    check_join,
    count_keys,
    read_parsed,
    train_templates,
    window_keys,
)
from cascadelad.verifiers.verdict import decide
from cascadelad.verifiers.windows import (
    WINDOW_COLUMNS,
    WindowPrompt,
    build_prompts,
    fixed_windows,
    load_content,
    processed_windows,
    select_smoke,
)

MODES = ("probe", "smoke", "prompt_stats", "pilot", "llm_only")
SELECTIONS = ("all", "new_templates")  # of llm_only
VERDICTS_FILE = "verdicts.jsonl"
PROMPTS_FILE = "prompts.jsonl"
METRICS_FILE = "metrics.json"
WINDOWS_FILE = "windows.jsonl"
NO_VERDICT = "none"  # share of windows whose verdict is null (format errors)
EVIDENCE_FLAGS = ("evidence_missing", "evidence_over_limit")


def _total(values: Sequence[float | None]) -> float | None:
    """Sum of the reported values; None when no call reported one."""
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def verify_window(
    prompt: WindowPrompt,
    complete: Callable[[Sequence[Mapping[str, str]]], LLMResponse],
    verdict_cfg: Mapping[str, Any],
) -> dict:
    """The verdicts.jsonl record of one window; tokens, latency and cost add up over its calls."""
    replies: list[LLMResponse] = []

    def call(messages: Sequence[Mapping[str, str]]) -> LLMResponse:
        try:
            reply = complete(messages)
        except EmptyContentError as err:  # a format error: it uses the one reminder
            if err.response is None:
                raise
            reply = err.response
        replies.append(reply)
        return reply

    v = decide(call, prompt.messages, verdict_cfg, prompt.n_lines)
    return {
        "id": prompt.window_id,
        "prompt_chars": prompt.chars,
        "prompt_tokens": sum(r.prompt_tokens for r in replies),
        "completion_tokens": sum(r.completion_tokens for r in replies),
        "reasoning_tokens": _total([r.reasoning_tokens for r in replies]),
        "latency_ms": sum(r.latency_ms for r in replies),
        "cost": _total([r.cost for r in replies]),
        "calls": len(replies),
        "finish_reason": replies[-1].finish_reason,
        "upstream": replies[-1].upstream,
        "model": replies[-1].model,
        "verdict": v.verdict,
        "format_error": v.format_error,
        "reason": v.reason,
        "evidence_lines": v.evidence_lines,
        "evidence_dropped": v.evidence_dropped,
        "evidence_missing": v.evidence_missing,
        "evidence_over_limit": v.evidence_over_limit,
        "raw_outputs": v.raw_outputs,
    }


@contextmanager
def _in_parallel(
    prompts: Sequence[WindowPrompt],
    verify: Callable[[WindowPrompt], dict],
    max_workers: int,
) -> Iterator[list[Future]]:
    """One future per window, filled by `max_workers` threads that take the windows in order.

    Taking a window and looking at the stop flag happen under one lock: the windows ever started
    are a prefix, so every window before a failed one gets a result. After the first failure no
    window is started; leaving the block waits for the calls in flight.
    """
    futures: list[Future] = [Future() for _ in prompts]
    waiting = iter(zip(prompts, futures, strict=True))
    lock, stop = threading.Lock(), threading.Event()

    def work() -> None:
        while True:
            with lock:
                item = None if stop.is_set() else next(waiting, None)
            if item is None:
                return
            prompt, future = item
            try:
                future.set_result(verify(prompt))
            except BaseException as err:  # handed to the main thread, which re-raises it
                stop.set()
                future.set_exception(err)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        try:
            for _ in range(max_workers):
                pool.submit(work)
            yield futures
        finally:
            stop.set()


@contextmanager
def _results(
    prompts: Sequence[WindowPrompt],
    verify: Callable[[WindowPrompt], dict],
    max_workers: int,
) -> Iterator[Iterable[Callable[[], dict]]]:
    """Per window, in order, a function that returns its record or raises its error."""
    if max_workers == 1:  # one window at a time, started only when the one before is on disk
        yield (lambda p=p: verify(p) for p in prompts)
        return
    with _in_parallel(prompts, verify, max_workers) as futures:
        yield [future.result for future in futures]


def run_windows(
    prompts: Sequence[WindowPrompt],
    client: LLMClient,
    verdict_cfg: Mapping[str, Any],
    run_dir: Path,
    logger: logging.Logger,
    max_workers: int = 1,
) -> list[dict]:
    """Verify the windows; verdicts.jsonl is in window order and grows as the next one is ready.

    With `max_workers` 1 each record is on disk before the next window starts. On a failure the
    records before the earliest failed window stay, and its error is raised.
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be 1 or larger, got {max_workers}")

    def verify(prompt: WindowPrompt) -> dict:
        return verify_window(prompt, client.complete, verdict_cfg)

    records: list[dict] = []
    failed: tuple[WindowPrompt, Exception] | None = None
    with open(run_dir / VERDICTS_FILE, "w", encoding="utf-8") as f:
        with _results(prompts, verify, max_workers) as results:
            for prompt, result in zip(prompts, results, strict=True):
                try:
                    record = result()
                except Exception as err:
                    failed = (prompt, err)
                    break
                records.append(record)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
    if failed:  # raised here, after the calls in flight have finished
        prompt, error = failed
        logger.error(
            "stopped at window %s after %d of %d: %s: %s. Finished calls are cached: "
            "run again with overwrite=true to continue.",
            prompt.window_id,
            len(records),
            len(prompts),
            type(error).__name__,
            error,
        )
        raise error
    return records


def _spread(values: Sequence[float]) -> dict[str, float]:
    p50, p95 = np.percentile(values, [50, 95])
    return {"median": float(p50), "p95": float(p95), "max": float(max(values))}


def summarize(records: Sequence[Mapping], cfg: Mapping, stats: Mapping) -> dict:
    """metrics.json of a verifier run; tokens and latency are per window, retries included."""
    n = len(records)
    verdicts = [r["verdict"] or NO_VERDICT for r in records]
    names = [*cfg["llm"]["verdict"]["labels"], NO_VERDICT]
    return {
        "mode": cfg["verify"]["mode"],
        "model": cfg["llm"]["model"],
        "provider": cfg["llm"]["provider"],
        "served_models": sorted({str(r["model"]) for r in records}),
        "upstreams": sorted({str(r["upstream"]) for r in records}),
        "prompt_version": cfg["llm"]["prompt"]["version"],
        "n_windows": n,
        "format_errors": sum(r["format_error"] for r in records),
        "reminded_windows": sum(r["calls"] > 1 for r in records),
        "verdict_count": {name: verdicts.count(name) for name in names},
        "verdict_share": {name: verdicts.count(name) / n for name in names},
        **{flag: sum(r[flag] for r in records) for flag in EVIDENCE_FLAGS},
        "evidence_dropped": sum(r["evidence_dropped"] for r in records),
        "prompt_tokens": _spread([r["prompt_tokens"] for r in records]),
        "completion_tokens": _spread([r["completion_tokens"] for r in records]),
        "latency_ms": _spread([r["latency_ms"] for r in records]),
        "cost": {
            "calls": sum(r["calls"] for r in records),
            "prompt_tokens": sum(r["prompt_tokens"] for r in records),
            "completion_tokens": sum(r["completion_tokens"] for r in records),
            "reasoning_tokens": _total([r["reasoning_tokens"] for r in records]),
            "credits": _total([r["cost"] for r in records]),
            "api_calls_this_run": stats["api"]["calls"],
            "cache_hits_this_run": stats["cache"]["hits"],
        },
    }


def _n_distinct(prompts: Sequence[WindowPrompt]) -> int:
    """Windows with the same text share one cached answer."""
    return len({json.dumps(p.messages) for p in prompts})


def _length_summary(prompts: Sequence[WindowPrompt]) -> dict:
    chars = [p.chars for p in prompts]
    return {
        "n_windows": len(prompts),
        "n_distinct_prompts": _n_distinct(prompts),
        **_spread(chars),
        "p99": float(np.percentile(chars, 99)),
        "total": sum(chars),
    }


def _write_prompts(prompts: Sequence[WindowPrompt], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for p in prompts:
            row = {"id": p.window_id, "prompt_chars": p.chars, "messages": p.messages}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_metrics(metrics: Mapping, run_dir: Path, logger: logging.Logger) -> None:
    path = run_dir / METRICS_FILE
    path.write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")
    log_section(logger, "metrics", metrics)
    log_section(logger, "outputs", {"metrics": path})


def _split_prompts(cfg: Mapping) -> list[WindowPrompt]:
    """Prompts of a whole processed split, on the content its positions point into."""
    v = cfg["verify"]["split_windows"]
    content = load_content({**cfg["dataset"], "max_lines": v["max_lines"]})
    windows = processed_windows(
        Path(cfg["paths"]["processed_dir"]) / v["processed_key"], v["split"]
    )
    return build_prompts(windows, content, cfg["llm"]["prompt"])


def _log_verifier(cfg: Mapping, logger: logging.Logger) -> None:
    v, prompt_cfg = cfg["verify"], cfg["llm"]["prompt"]
    log_section(
        logger,
        "verifier",
        {
            "mode": v["mode"],
            "dry_run": v["dry_run"],
            "model": cfg["llm"]["model"],
            "provider": cfg["llm"]["provider"],
            "prompt version": f"{prompt_cfg['version']} (frozen: {prompt_cfg['frozen']})",
        },
    )


def _verify(
    cfg: Mapping,
    selected: Sequence[WindowPrompt],
    run_dir: Path,
    logger: logging.Logger,
    client_args: Mapping[str, Any],
    extra: Mapping[str, Any],
) -> list[dict]:
    """Call the model on the selected windows and write verdicts.jsonl and metrics.json."""
    client = LLMClient(cfg["llm"], logger=logger, **client_args)
    max_workers = cfg["verify"].get("max_workers", 1)
    records = run_windows(selected, client, cfg["llm"]["verdict"], run_dir, logger, max_workers)
    metrics = {
        **summarize(records, cfg, client.stats),
        "n_distinct_prompts": _n_distinct(selected),
        "max_workers": max_workers,
        "run_index": cfg["llm"].get("run_index", 1),
        **extra,
    }
    _write_metrics(metrics, run_dir, logger)
    return records


def _new_template_windows(
    processed_dir: Path,
    parsed_dir: Path,
    split: str,
    *,
    keep_all: bool = False,
    what: str = "pilot",
    prepare_run: str = "prepare_bgl_pilot",
) -> tuple[pd.DataFrame, list[set[TemplateKey]], dict[str, int], int]:
    """(windows, their N(S), counts of new-template windows, windows of the split).

    The windows are those of `split` with a non-empty N(S), or all of them with `keep_all`, in file
    (chronological) order. `what` and `prepare_run` only word the missing-dataset error.
    Reads ids and positions only, never a label column. The parsed frame is freed on return,
    before the log content is loaded.
    """
    paths = [processed_dir / name for name in ("vocab.json", "train.parquet", f"{split}.parquet")]
    if not all(p.exists() for p in paths):
        raise FileNotFoundError(
            f"{what} dataset not found: {processed_dir}. Run experiment={prepare_run} first."
        )
    vocab = Vocab.from_json(paths[0])
    columns = [*WINDOW_COLUMNS, "event_ids"]
    train, windows = (pd.read_parquet(p, columns=columns) for p in paths[1:])
    parsed = read_parsed(parsed_dir)
    check_join(train, parsed, vocab)
    check_join(windows, parsed, vocab)
    keys = window_keys(windows, parsed, train_templates(vocab, train["line_pos"], parsed))
    new = [{k for k in window if k is not None} for window in keys]
    keep = [keep_all or bool(n) for n in new]
    selected_new = [n for n, kept in zip(new, keep, strict=True) if kept]
    return windows[keep], selected_new, count_keys(keys), len(windows)


def _write_windows(ids: Sequence[str], new: Sequence[set[TemplateKey]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for window_id, keys in zip(ids, new, strict=True):
            # (id, None) sorts before (id, text).
            ordered = sorted(keys, key=lambda k: (k[0], k[1] is not None, k[1] or ""))
            row = {"id": window_id, "new_templates": ordered}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_pilot(
    cfg: Mapping, run_dir: Path, logger: logging.Logger, client_args: Mapping[str, Any]
) -> None:
    """Every new-template window of the pilot split (S8-10, D-55cc)."""
    v, pilot = cfg["verify"], cfg["verify"]["pilot"]
    processed_dir = Path(cfg["paths"]["processed_dir"]) / processed_key(cfg)
    parsed_dir = Path(cfg["parser"]["parsed_dir"]) / pilot["parsed_key"]
    windows, new, counts, _ = _new_template_windows(processed_dir, parsed_dir, pilot["split"])
    log_section(
        logger,
        "data",
        {
            "raw_dir": cfg["dataset"]["raw_dir"],
            "processed dir": processed_dir,
            "parsed dir": parsed_dir,
            "split": pilot["split"],
            **counts,
        },
    )
    _log_verifier(cfg, logger)
    expected = dict(pilot["expected"])
    if counts != expected:
        raise ValueError(f"new-template window counts differ: got {counts}, expected {expected}")

    content = load_content(cfg["dataset"])
    selected = build_prompts(windows, content, cfg["llm"]["prompt"])
    _write_windows([p.window_id for p in selected], new, run_dir / WINDOWS_FILE)
    if v["dry_run"]:
        _write_prompts(selected, run_dir / PROMPTS_FILE)
        metrics = {
            "mode": v["mode"],
            "dry_run": True,
            "prompt_version": cfg["llm"]["prompt"]["version"],
            "selection": counts,
            "pilot_chars": _length_summary(selected),
        }
        _write_metrics(metrics, run_dir, logger)
        return
    _verify(cfg, selected, run_dir, logger, client_args, {"selection": counts})


def _run_llm_only(
    cfg: Mapping, run_dir: Path, logger: logging.Logger, client_args: Mapping[str, Any]
) -> None:
    """Every window of a split, or its new-template windows (S9-6, D-205e)."""
    v, llm_only = cfg["verify"], cfg["verify"]["llm_only"]
    selection = llm_only["selection"]
    if selection not in SELECTIONS:
        raise ValueError(f"unknown llm_only.selection {selection!r}, expected one of {SELECTIONS}")
    processed_dir = Path(cfg["paths"]["processed_dir"]) / processed_key(cfg)
    parsed_dir = Path(cfg["parser"]["parsed_dir"]) / llm_only["parsed_key"]
    windows, new, counts, n_total = _new_template_windows(
        processed_dir,
        parsed_dir,
        llm_only["split"],
        keep_all=selection == "all",
        what="llm_only",
        prepare_run="prepare_bgl",
    )
    log_section(
        logger,
        "data",
        {
            "raw_dir": cfg["dataset"]["raw_dir"],
            "processed dir": processed_dir,
            "parsed dir": parsed_dir,
            "split": llm_only["split"],
            "selection": selection,
            "split windows": n_total,
            "selected windows": len(windows),
            **counts,
        },
    )
    _log_verifier(cfg, logger)
    expected = dict(llm_only["expected"])
    if counts != expected:
        raise ValueError(f"new-template window counts differ: got {counts}, expected {expected}")
    if n_total != llm_only["expected_total"]:
        raise ValueError(
            f"window count of the split differs: got {n_total}, "
            f"expected {llm_only['expected_total']}"
        )

    content = load_content(cfg["dataset"])
    selected = build_prompts(windows, content, cfg["llm"]["prompt"])
    _write_windows([p.window_id for p in selected], new, run_dir / WINDOWS_FILE)
    extra = {"selection": counts, "selection_mode": selection, "n_split_windows": n_total}
    if v["dry_run"]:
        _write_prompts(selected, run_dir / PROMPTS_FILE)
        metrics = {
            "mode": v["mode"],
            "dry_run": True,
            "prompt_version": cfg["llm"]["prompt"]["version"],
            **extra,
            "llm_only_chars": _length_summary(selected),
        }
        _write_metrics(metrics, run_dir, logger)
        return
    _verify(cfg, selected, run_dir, logger, client_args, extra)


def run(cfg: Mapping, run_dir: Path, logger: logging.Logger, **client_args: Any) -> None:
    """Run the mode in ``cfg["verify"]``. `client_args` go to `LLMClient` (tests: transport, env).

    A dry run and `prompt_stats` build the prompts, write them and never create a client.
    """
    v, prompt_cfg = cfg["verify"], cfg["llm"]["prompt"]
    if v["mode"] not in MODES:
        raise ValueError(f"unknown verify.mode {v['mode']!r}, expected one of {MODES}")
    if v["mode"] == "pilot":
        _run_pilot(cfg, run_dir, logger, client_args)
        return
    if v["mode"] == "llm_only":
        _run_llm_only(cfg, run_dir, logger, client_args)
        return
    content = load_content(cfg["dataset"])
    slice_prompts = build_prompts(
        fixed_windows(content, cfg["dataset"]["grouping"]), content, prompt_cfg
    )
    selected = select_smoke(slice_prompts, v["n_longest"], v["n_random"], v["seed"])
    if v["mode"] == "probe":
        selected = [selected[v["probe_index"]]]
    log_section(
        logger,
        "data",
        {
            "raw_dir": cfg["dataset"]["raw_dir"],
            "max_lines": cfg["dataset"]["max_lines"],
            "slice windows": len(slice_prompts),
            "selected windows": len(selected),
            "selection seed": v["seed"],
        },
    )
    _log_verifier(cfg, logger)

    if v["mode"] == "prompt_stats":
        split = _split_prompts(cfg)
        _write_prompts(split, run_dir / PROMPTS_FILE)
        longest = max(p.chars for p in selected)
        metrics = {
            "mode": v["mode"],
            "prompt_version": prompt_cfg["version"],
            "smoke_chars": _length_summary(selected),
            "split_chars": _length_summary(split),
            "split_longer_than_smoke_max": sum(p.chars > longest for p in split),
        }
        _write_metrics(metrics, run_dir, logger)
        return
    if v["dry_run"]:
        _write_prompts(selected, run_dir / PROMPTS_FILE)
        metrics = {
            "mode": v["mode"],
            "dry_run": True,
            "prompt_version": prompt_cfg["version"],
            "smoke_chars": _length_summary(selected),
        }
        _write_metrics(metrics, run_dir, logger)
        return

    records = _verify(cfg, selected, run_dir, logger, client_args, {})
    if v["mode"] == "probe":
        keys = ("upstream", "model", "reasoning_tokens", "finish_reason", "prompt_tokens")
        keys += ("completion_tokens", "latency_ms", "cost", "verdict", "format_error")
        log_section(logger, "probe", {k: records[0][k] for k in keys})
        if records[0]["reasoning_tokens"]:
            raise ReasoningInResponseError(
                f"the probe used {records[0]['reasoning_tokens']} reasoning tokens: "
                "thinking is still on (D-c479)"
            )
