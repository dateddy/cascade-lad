"""One run of the template-level gate 2 on past data (spec v0.4, 3.5.1 and 4.1).

Order: contents and the labels of the first `limit` windows are loaded, every later label is
dropped at once; then N(S), the LLM answers and all predictions, fold by fold, where a fold sees
only labels of windows before it; then the metrics, through `evaluation/`.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from cascadelad.data.loaders import get_loader
from cascadelad.data.parsing import parse_lines
from cascadelad.data.vocab import Vocab
from cascadelad.evaluation.metrics import (
    calendar_days,
    classification_metrics,
    paired_bootstrap_diff,
)
from cascadelad.evaluation.report import evaluate, format_ci_table, format_table
from cascadelad.evaluation.rolling import Span, folds, known_windows
from cascadelad.methods.gate_baselines import keyword_flags
from cascadelad.methods.template_gate import RULES, rule_flags
from cascadelad.utils.run import log_section
from cascadelad.verifiers.client import LLMClient
from cascadelad.verifiers.llama_server import PinnedServer
from cascadelad.verifiers.new_templates import TemplateKey, line_keys, train_templates
from cascadelad.verifiers.severity import read_severity, severe_lines
from cascadelad.verifiers.template_judge import Judgement, TemplateJudge, first_lines, judge_lines

KEYWORD = "keyword"
SAME_MODEL = "same_model"


@dataclass(frozen=True)
class Period:
    """The first `limit` windows. No label from window `label_limit` on is kept."""

    content: list[str]  # of the same lines once `run` has parsed the whole stream
    line_labels: np.ndarray  # (label_limit * size,)
    window_labels: np.ndarray  # (label_limit,)
    days: np.ndarray  # (limit,) calendar day of the first line
    size: int

    def lines(self, window: int) -> range:
        return range(window * self.size, (window + 1) * self.size)


@dataclass(frozen=True)
class Fold:
    """N(S) of the windows of one span and the lines that are asked about."""

    span: Span
    keys: list[list[TemplateKey | None]]
    line_pos: list[range]
    asked: dict[TemplateKey, list[int]]


def load_period(dataset_cfg: Mapping, limit: int | None, label_limit: int | None = None) -> Period:
    """Contents of the whole log, labels of the first `label_limit` windows (None = `limit`)."""
    grouping = dataset_cfg["grouping"]
    if grouping["mode"] != "fixed" or grouping["step"] != grouping["size"]:
        raise ValueError("the template gate runs on non-overlapping fixed windows only")
    size = grouping["size"]
    frame = get_loader(dataset_cfg["loader"], dataset_cfg).load()
    n_windows = len(frame) // size
    if limit is None:
        limit = n_windows
    if not 1 <= limit <= n_windows:
        raise ValueError(f"limit must be in 1..{n_windows}, got {limit}")
    if label_limit is None:
        label_limit = limit
    if not 1 <= label_limit <= limit:
        raise ValueError(f"label_limit must be in 1..{limit}, got {label_limit}")
    content = frame["content"].tolist()
    frame = frame.iloc[: limit * size]
    labels = frame["label"].iloc[: label_limit * size].to_numpy(copy=True)
    return Period(
        content=content,
        line_labels=labels,
        window_labels=labels.reshape(label_limit, size).max(axis=1),
        days=calendar_days(frame["timestamp"].iloc[::size].to_numpy()),
        size=size,
    )


def make_spans(tg: Mapping, n_windows: int) -> list[Span]:
    """Rolling folds, or the single span from `start` to the limit."""
    if (tg["start"] is None) == (tg["folds"] is None):
        raise ValueError("set exactly one of template_gate.start and template_gate.folds")
    if tg["folds"] is not None:
        return folds(n_windows, tg["folds"]["n_parts"], tg["folds"]["n_history"])
    if not 1 <= tg["start"] < n_windows:
        raise ValueError(f"start must be in 1..{n_windows - 1}, got {tg['start']}")
    return [(tg["start"], n_windows)]


def make_fold(
    period: Period,
    parsed: pd.DataFrame,
    vocab_cfg: Mapping,
    span: Span,
    n_lines: int,
    known_until: int | None = None,
    drop_known_anomalies: bool = True,
) -> Fold:
    """Known templates from the normal windows before the span (or before `known_until`, if that
    is earlier), then N(S) inside the span. Without the drop, every window before it counts."""
    until = span[0] if known_until is None else known_until
    history = known_windows(period.window_labels, until, drop_known_anomalies)
    known = [period.lines(w) for w in history]
    ids, texts = parsed["template_id"].to_numpy(), parsed["template"].to_numpy()
    vocab = Vocab.build((ids[r.start : r.stop] for r in known), vocab_cfg)
    train = train_templates(vocab, known, parsed)
    line_pos = [period.lines(w) for w in range(*span)]
    keys = [line_keys(ids[r.start : r.stop], texts[r.start : r.stop], train) for r in line_pos]
    return Fold(span, keys, line_pos, first_lines(keys, line_pos, period.content, n_lines))


def _answer_rows(
    model: str, fold: int, asked: Mapping, answers: Mapping[TemplateKey, Sequence[Judgement]]
) -> list[dict]:
    return [
        {"fold": fold, "template_id": key[0], "text": key[1], "model": model, "nth_line": n,
         "line_pos": pos, "a": j.a, "b": j.b, "c": j.c, "format_error": j.format_error}
        for key, judged in answers.items()
        for n, (pos, j) in enumerate(zip(asked[key], judged, strict=False))
    ]  # fmt: skip


def template_view(
    fold: Fold,
    flagged: frozenset[TemplateKey],
    pred: np.ndarray,
    period: Period,
) -> tuple[dict[str, int], list[dict]]:
    """Templates counted once per fold, and the windows each wrong one mislabels.

    A template is a fault if any of its lines in the span is anomalous (evaluation only).
    """
    fault: set[TemplateKey] = set()
    windows: dict[TemplateKey, list[int]] = {}
    for i, (keys, positions) in enumerate(zip(fold.keys, fold.line_pos, strict=True)):
        for key, pos in zip(keys, positions, strict=True):
            if key is not None and period.line_labels[pos]:
                fault.add(key)
        for key in {k for k in keys if k is not None}:
            windows.setdefault(key, []).append(i)
    y = period.window_labels[slice(*fold.span)]
    counts = {
        "tp": len(flagged & fault),
        "fp": len(flagged - fault),
        "fn": len(fault - flagged),
        "tn": len(windows.keys() - flagged - fault),
    }
    wrong = []
    for key, where in windows.items():
        if (key in flagged) == (key in fault):
            continue
        at = np.asarray(where)
        n = int((pred[at] != y[at]).sum())
        kind = "false alarm" if key in flagged else "miss"
        line = period.content[fold.asked[key][0]]
        wrong.append({"template_id": key[0], "text": key[1], "kind": kind, "windows": n,
                      "line": line})  # fmt: skip
    return counts, wrong


def evidence_table(made: Sequence[Fold], period: Period, severe: np.ndarray | None) -> pd.DataFrame:
    """Every line of the spans that belongs to a new template or is anomalous (evaluation only).

    Error analysis and demo read this file, so the labels need not be opened again. The template
    of a line is null if it is known; `severe` is null if the dataset has no severity.
    """
    rows = [
        (i, window, pos, *(key or (None, None)), bool(period.line_labels[pos]),
         None if severe is None else bool(severe[pos]))
        for i, fold in enumerate(made)
        for window, keys, positions in zip(range(*fold.span), fold.keys, fold.line_pos, strict=True)
        for key, pos in zip(keys, positions, strict=True)
        if key is not None or period.line_labels[pos]
    ]  # fmt: skip
    columns = ["fold", "window", "line_pos", "template_id", "text", "anomalous", "severe"]
    return pd.DataFrame(rows, columns=columns)


def run(
    cfg: Mapping, run_dir: Path, logger: logging.Logger, transports: Mapping | None = None
) -> dict:
    """All rules of `template_gate.rules` on one period; tests pass `transports` for the servers."""
    tg, run_dir = cfg["template_gate"], Path(run_dir)
    rules = list(tg["rules"])
    unknown = sorted(set(rules) - set(RULES) - {KEYWORD})
    if unknown:
        raise ValueError(f"unknown rules {unknown}, expected some of {[KEYWORD, *RULES]}")
    needs = frozenset().union(*(RULES[r] for r in rules if r != KEYWORD))
    models = {name: tg["models"][name] for name in ("main", "second") if name in needs}
    if any(m is None for m in models.values()):
        raise ValueError("a rule needs a model that template_gate.models does not name")

    known_until, answers_only = tg["known_until"], tg["answers_only"]
    if answers_only and known_until is None:
        raise ValueError("answers_only needs known_until: no later label is kept")
    if answers_only and tg["store_evidence"]:
        raise ValueError("store_evidence needs labels, which answers_only does not keep")
    period = load_period(cfg["dataset"], tg["limit"], known_until if answers_only else None)
    n_windows = len(period.days)
    spans = make_spans(tg, n_windows)
    if known_until is not None and not 1 <= known_until <= spans[0][0]:
        raise ValueError(f"known_until must be in 1..{spans[0][0]}, got {known_until}")
    parsed, parse_hit = parse_lines(period.content, cfg["parser"], None)
    severe = None
    if "severity" in needs:
        content = pd.Series(period.content, dtype="str")
        severity = read_severity(cfg["dataset"], cfg["severity"], content)
        severe = severe_lines(severity, cfg["severity"])
        del content, severity

    # The rest of the log was needed for the parse and the join only; BGL holds 4.7M lines.
    n_read, n_kept = len(period.content), n_windows * period.size
    period = replace(period, content=period.content[:n_kept])
    parsed = parsed.iloc[:n_kept]
    severe = None if severe is None else severe[:n_kept]

    n_lines = tg["same_model_lines"] if SAME_MODEL in rules else 1
    drop = tg["drop_known_anomalies"]
    made = [
        make_fold(period, parsed, cfg["vocab"], span, n_lines, known_until, drop) for span in spans
    ]
    log_section(
        logger,
        "data",
        {
            "raw_dir": cfg["dataset"]["raw_dir"],
            "parse cache": "hit" if parse_hit else "miss",
            "lines read": n_read,
            "windows with a label read": len(period.window_labels),
            "scored windows": sum(e - b for b, e in spans),
            "spans": spans,
            "known templates from": "normal windows (A2)" if drop else "every window (A2')",
            "windows with a new template": sum(
                any(k is not None for k in w) for f in made for w in f.keys
            ),
            "new templates per span": [len(f.asked) for f in made],
            "lines to ask about": sum(len(p) for f in made for p in f.asked.values()),
        },
    )

    # Every answer, then every prediction. The spans' own labels are not used here.
    answers: dict[str, list[dict]] = {}
    rows: list[dict] = []
    cost: dict[str, dict] = {}
    servers: dict[str, dict | None] = {}
    for name, judge_cfg in models.items():
        if transports is None:
            transport = PinnedServer(judge_cfg, cfg["llm"]["prompt"], logger)
        else:
            transport = transports[name]
        client = LLMClient(judge_cfg, transport, logger=logging.getLogger("cascadelad.llm"))
        judge = TemplateJudge(client, cfg["llm"]["prompt"])
        answers[name] = []
        for i, fold in enumerate(made):
            asked = fold.asked if name == "main" else {k: p[:1] for k, p in fold.asked.items()}
            got = judge_lines(judge, asked, period.content)
            answers[name].append(got)
            rows.extend(_answer_rows(name, i, asked, got))
            logger.info("%s: span %d/%d answered, %d templates", name, i + 1, len(made), len(got))
        cost[name] = client.stats
        # None: every answer came from the cache, so no server was asked.
        servers[name] = getattr(transport, "server", None)
    log_section(logger, "model", {
        "prompt": cfg["llm"]["prompt"]["version"],
        **{name: f"{m['model']} ({m['provider']}, {servers[name]})" for name, m in models.items()},
    })  # fmt: skip
    if rows:
        pd.DataFrame(rows).to_parquet(run_dir / "answers.parquet", index=False)
    source = {"spans": spans, "cost": cost, "servers": servers,
              "prompt": cfg["llm"]["prompt"]["version"]}  # fmt: skip
    keyword_re = re.compile("|".join(map(re.escape, tg["keywords"])), re.IGNORECASE)
    preds: dict[str, list[np.ndarray]] = {rule: [] for rule in rules}
    flagged: dict[str, list] = {rule: [] for rule in rules}
    for i, fold in enumerate(made):
        for rule in rules:
            if rule == KEYWORD:
                has_keyword = {
                    p: keyword_re.search(period.content[p]) is not None
                    for keys, pos in zip(fold.keys, fold.line_pos, strict=True)
                    for k, p in zip(keys, pos, strict=True)
                    if k is not None
                }
                flags, which = keyword_flags(fold.keys, fold.line_pos, has_keyword), None
            else:
                flags, which = rule_flags(
                    rule,
                    fold.keys,
                    fold.line_pos,
                    fold.asked,
                    severe,
                    answers["main"][i] if "main" in answers else {},
                    answers["second"][i] if "second" in answers else None,
                    tg["min_confidence"],
                )
            preds[rule].append(flags)
            flagged[rule].append(which)
    numbers = np.concatenate([np.arange(*span) for span in spans])
    pooled = {rule: np.concatenate(parts) for rule, parts in preds.items()}
    pd.DataFrame(
        {
            "window": numbers,
            "fold": np.concatenate([np.full(e - b, i) for i, (b, e) in enumerate(spans)]),
            **pooled,
        }
    ).to_parquet(run_dir / "predictions.parquet", index=False)

    if answers_only:
        # Fixed before a later run opens the labels; its calls all come from the cache.
        stored = {"answers": len(rows), "templates": sum(len(f.asked) for f in made)}
        return _write_metrics({**stored, **source}, run_dir, logger)

    if tg["store_evidence"]:
        # Before the metrics: if they fail, the labels were still read only once.
        evidence_table(made, period, severe).to_parquet(run_dir / "evidence.parquet", index=False)
    metrics = _evaluate(cfg, period, made, preds, pooled, flagged, numbers, logger)
    return _write_metrics({**metrics, **source}, run_dir, logger)


def _write_metrics(metrics: dict, run_dir: Path, logger: logging.Logger) -> dict:
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(metrics, indent=1, default=float), encoding="utf-8")
    log_section(logger, "outputs", {"run_dir": run_dir, "metrics": path})
    return metrics


def _evaluate(cfg, period, made, preds, pooled, flagged, numbers, logger) -> dict:
    """Pooled rows with intervals by day, F1 per span, paired differences and templates."""
    tg, boot, ev = cfg["template_gate"], cfg["evaluation"]["bootstrap"], cfg["evaluation"]
    y, days = period.window_labels[numbers], period.days[numbers]
    draw = (boot["n_resamples"], boot["seed"], boot["ci_level"], None)
    out: dict = {"rows": {}, "per_span": {}, "paired_f1": {}, "templates": {}, "damage": {}}
    for rule, pred in pooled.items():
        out["rows"][rule] = evaluate(
            y,
            pred,
            None,
            ev["flag_rates"],
            ci_metrics=boot["metrics"],
            n_resamples=boot["n_resamples"],
            seed=boot["seed"],
            ci_level=boot["ci_level"],
            block_length=None,
            clusters=days,
        )
        out["per_span"][rule] = [
            {k: row[k] for k in ("f1", "tp", "fp", "fn")}
            for row in (
                classification_metrics(period.window_labels[slice(*f.span)], p)
                for f, p in zip(made, preds[rule], strict=True)
            )
        ]
        if flagged[rule][0] is not None:
            total: Counter = Counter()
            wrong: list[dict] = []
            for fold, which, p in zip(made, flagged[rule], preds[rule], strict=True):
                counts, bad = template_view(fold, which, p, period)
                total.update(counts)
                wrong.extend(bad)
            out["templates"][rule] = dict(total)
            wrong.sort(key=lambda r: -r["windows"])
            out["damage"][rule] = wrong[: tg["damage_top"]]
    for a, b in tg["pairs"]:
        if a in pooled and b in pooled:
            point, low, high = paired_bootstrap_diff(y, pooled[a], pooled[b], "f1", *draw, days)
            out["paired_f1"][f"{a} - {b}"] = {"diff": point, "low": low, "high": high}

    table = {rule: [row] for rule, row in out["rows"].items()}
    common = {
        "dataset": cfg["dataset"]["name"],
        "split": tg["name"],
        "seeds": ["-"],
        "decimals": ev["decimals"],
    }
    log_section(logger, "eval", {"anomalous windows": f"{int(y.sum())} of {len(y)}"})
    logger.info(
        "\n%s", format_table(table, threshold="rule (no score)", ddof=ev["std_ddof"], **common)
    )
    logger.info("\n%s", format_ci_table(table, ci_level=boot["ci_level"], **common))
    log_section(logger, "paired F1", out["paired_f1"])
    log_section(logger, "templates", out["templates"])
    return out
