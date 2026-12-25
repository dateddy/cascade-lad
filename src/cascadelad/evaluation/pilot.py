"""Join the pilot's verdicts with the validation labels and apply the K3 rule (S8-10, D-55cc).

The verdicts are written first, by a run that reads no label. Here every id check happens before
the label file is opened. All systems are scored on the same new-template windows of the
validation period, where Spec_flag = specificity, Rec_flag = recall and J = their sum - 1.
Every metric comes from `evaluation.metrics` / `evaluation.report`; CIs resample calendar days
(D-76fa). The rule's outcome is printed; the decision is the user's to record.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from cascadelad.data.prepare import processed_key
from cascadelad.evaluation.metrics import (
    calendar_days,
    paired_bootstrap_diff,
    undefined_j_resamples,
)
from cascadelad.evaluation.report import NA, evaluate, format_ci_table, format_table
from cascadelad.utils.run import log_section

VERDICTS_FILE = "verdicts.jsonl"
WINDOWS_FILE = "windows.jsonl"
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.parquet"
VERDICT_NAMES = ("normal", "anomalous", "uncertain", "none")  # none: null verdict (format error)
CI_METRICS = ("f1", "j")
ROUTING_PREFIX = "routing_only_seed"
USAGE_KEYS = (
    "prompt_version",
    "provider",
    "served_models",
    "upstreams",
    "prompt_tokens",
    "completion_tokens",
    "latency_ms",
    "cost",
)
_N_EXAMPLES = 3  # ids quoted per kind of error, message length only


def check_ids(verdict_ids: Sequence[str], expected_ids: Sequence[str]) -> None:
    """Raise ValueError unless there is exactly one verdict id per expected id."""
    seen, expected = Counter(verdict_ids), set(expected_ids)
    problems = {
        "missing": [i for i in expected_ids if i not in seen],
        "extra": [i for i in seen if i not in expected],
        "duplicated": [i for i, n in seen.items() if n > 1],
    }
    found = [
        f"{len(ids)} {kind} (e.g. {', '.join(map(str, ids[:_N_EXAMPLES]))})"
        for kind, ids in problems.items()
        if ids
    ]
    if found:
        raise ValueError("verdict ids do not match the expected windows: " + "; ".join(found))


def join_labels(
    verdict_ids: Sequence[str], expected_ids: Sequence[str], labels: pd.DataFrame
) -> np.ndarray:
    """Labels of the verdict windows, aligned with `verdict_ids`; `labels` has group_id, label."""
    check_ids(verdict_ids, expected_ids)
    rows = labels[labels["group_id"].isin(set(verdict_ids))]
    repeated = rows["group_id"][rows["group_id"].duplicated()].unique()
    if repeated.size:
        raise ValueError(
            f"{repeated.size} ids have more than one label "
            f"(e.g. {', '.join(map(str, repeated[:_N_EXAMPLES]))})"
        )
    aligned = rows.set_index("group_id")["label"].reindex(list(verdict_ids))
    unlabeled = aligned.index[aligned.isna()]
    if len(unlabeled):
        raise ValueError(
            f"{len(unlabeled)} ids have no label "
            f"(e.g. {', '.join(map(str, unlabeled[:_N_EXAMPLES]))})"
        )
    return aligned.to_numpy().astype(np.int64)


def flagged(record: Mapping) -> int:
    """0 only for a well-formed "normal" verdict; uncertain and format errors stay (D-f18d)."""
    return 0 if record["verdict"] == "normal" and not record["format_error"] else 1


def k3_outcome(j: float, ci_low: float) -> str:
    """K3 (D-55cc): "go" if the lower CI bound of J > 0, "no-go" if J <= 0, else "unclear"."""
    if math.isnan(j) or math.isnan(ci_low):
        raise ValueError(f"K3 needs a defined J and lower bound, got J={j}, ci_low={ci_low}")
    if ci_low > 0:
        return "go"
    if j <= 0:
        return "no-go"
    return "unclear"


def largest_groups(
    new_templates: Sequence[frozenset], k: int
) -> list[tuple[frozenset, np.ndarray]]:
    """The k largest groups of windows with equal N(S), as (N(S), window positions).

    Chosen by size only, without labels; equal sizes: the earlier first window first (D-8981).
    """
    groups: dict[frozenset, list[int]] = {}
    for position, key in enumerate(new_templates):
        groups.setdefault(key, []).append(position)
    # dict order is first-window order and sorted() is stable, which settles the ties
    ordered = sorted(groups.items(), key=lambda item: -len(item[1]))
    return [(key, np.asarray(positions)) for key, positions in ordered[:k]]


def _null_if_nan(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def _evaluate(y_true, y_pred, days, boot: Mapping) -> dict:
    return evaluate(
        y_true,
        y_pred,
        None,
        (),
        ci_metrics=CI_METRICS,
        n_resamples=boot["n_resamples"],
        seed=boot["seed"],
        ci_level=boot["ci_level"],
        block_length=None,
        clusters=days,
    )


def _system_block(m: Mapping, n_undefined: int) -> dict:
    """One system against routing-only: on these windows every normal one is a false positive
    of routing-only and every anomalous one a true positive."""
    return {
        "counts": {k: m[k] for k in ("tp", "fp", "fn", "tn")},
        **{k: m[k] for k in ("precision", "recall", "f1", "specificity", "mcc")},
        "f1_ci_low": m["f1_ci_low"],
        "f1_ci_high": m["f1_ci_high"],
        "fp_cleared": m["tn"],
        "fp_cleared_share": m["specificity"],
        "tp_lost": m["fn"],
        "tp_lost_share": m["fn"] / (m["tp"] + m["fn"]) if m["tp"] + m["fn"] else None,
        "j": _null_if_nan(m["j"]),
        "j_ci_low": _null_if_nan(m["j_ci_low"]),
        "j_ci_high": _null_if_nan(m["j_ci_high"]),
        "j_undefined_resamples": n_undefined,
    }


def _template_list(key: frozenset) -> list[list]:
    """N(S) as [[drain_id, text or None], ...], (id, None) before (id, text)."""
    ordered = sorted(key, key=lambda k: (k[0], k[1] is not None, k[1] or ""))
    return [list(k) for k in ordered]


def _leave_one_group_out(y_true, y_pred, days, new, k: int, boot: Mapping) -> list[dict]:
    """J and F1 of the LLM with one of the k largest groups left out at a time (D-76fa)."""
    rows = []
    for key, positions in largest_groups(new, k):
        keep = np.ones(y_true.size, dtype=bool)
        keep[positions] = False
        row = {
            "new_templates": _template_list(key),
            "n_removed": int(positions.size),
            "n_anomalous_removed": int(y_true[positions].sum()),
            "n_normal_removed": int(positions.size - y_true[positions].sum()),
        }
        names = ("j", "j_ci_low", "j_ci_high", "f1", "f1_ci_low", "f1_ci_high")
        if keep.any():
            m = _evaluate(y_true[keep], y_pred[keep], days[keep], boot)
            row.update({name: _null_if_nan(m[name]) for name in names})
        else:
            row.update(dict.fromkeys(names))
        rows.append(row)
    return rows


def _verdict_shares(records: Sequence[Mapping], y_true: np.ndarray) -> dict:
    names = np.asarray([r["verdict"] or "none" for r in records])
    unknown = sorted(set(names.tolist()) - set(VERDICT_NAMES))
    if unknown:
        raise ValueError(f"unknown verdicts {unknown}, expected {VERDICT_NAMES}")
    out = {}
    for name in VERDICT_NAMES:
        mask = names == name
        count = int(mask.sum())
        out[name] = {
            "count": count,
            "share": count / len(records),
            "anomaly_rate": float(y_true[mask].mean()) if count else None,
        }
    return out


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _cell(value: float | None, decimals: int) -> str:
    return NA if value is None else f"{value:.{decimals}f}"


def _interval(row: Mapping, name: str, decimals: int) -> str:
    low, high = row[f"{name}_ci_low"], row[f"{name}_ci_high"]
    return f"[{_cell(low, decimals)}, {_cell(high, decimals)}]"


def _table(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = (str(c).replace("|", "\\|").replace("\n", " ") for c in row)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _log_tables(logger: logging.Logger, runs: Mapping, metrics: Mapping, cfg: Mapping) -> None:
    ev = cfg["evaluation"]
    decimals = ev["decimals"]
    split = f"{cfg['pilot_eval']['split']}, new-template windows"
    rows = {name: [m] for name, m in runs.items()}
    common = {"dataset": cfg["dataset"]["name"], "split": split, "seeds": ("-",)}
    systems = format_table(
        rows,
        **common,
        threshold="none (verdicts and rules)",
        decimals=decimals,
        ddof=ev["std_ddof"],
    )
    cis = format_ci_table(rows, **common, ci_level=ev["bootstrap"]["ci_level"], decimals=decimals)
    stage2 = _table(
        ["method", "FP cleared", "share", "TP lost", "share", "J undefined resamples"],
        [
            [
                name,
                metrics[name]["fp_cleared"],
                _cell(metrics[name]["fp_cleared_share"], decimals),
                metrics[name]["tp_lost"],
                _cell(metrics[name]["tp_lost_share"], decimals),
                metrics[name]["j_undefined_resamples"],
            ]
            for name in runs
        ],
    )
    paired = _table(
        ["llm F1 minus", "diff", "CI"],
        [
            [
                name,
                _cell(d["diff"], decimals),
                f"[{_cell(d['ci_low'], decimals)}, {_cell(d['ci_high'], decimals)}]",
            ]
            for name, d in metrics["paired_f1"].items()
        ],  # fmt: skip
    )
    loo = _table(
        ["N(S) left out", "removed", "anomalous", "normal", "J", "J CI", "F1", "F1 CI"],
        [
            [
                json.dumps(row["new_templates"], ensure_ascii=False),
                row["n_removed"],
                row["n_anomalous_removed"],
                row["n_normal_removed"],
                _cell(row["j"], decimals),
                _interval(row, "j", decimals),
                _cell(row["f1"], decimals),
                _interval(row, "f1", decimals),
            ]
            for row in metrics["leave_one_group_out"]
        ],
    )
    verdicts = _table(
        ["verdict", "count", "share", "anomaly rate"],
        [
            [name, v["count"], _cell(v["share"], decimals), _cell(v["anomaly_rate"], decimals)]
            for name, v in metrics["verdicts"].items()
        ],
    )
    logger.info("[eval]")
    for title, table in (
        ("systems", systems),
        ("confidence intervals", cis),
        ("against routing-only", stage2),
        ("paired F1", paired),
        ("leave one group out (llm)", loo),
        (f"verdicts (format errors: {metrics['format_errors']})", verdicts),
    ):
        logger.info("%s:\n%s", title, table)


def run(cfg: Mapping, run_dir: Path, logger: logging.Logger) -> None:
    """Evaluate the pilot run `pilot_eval.verify_run` on the windows of `pilot_eval.baseline_run`.

    Writes metrics.json to `run_dir`. The label file is read only after all id checks passed.
    """
    pe = cfg["pilot_eval"]
    drop_val = cfg["split"]["drop_val_anomalies"]
    if pe["split"] != "val" or drop_val is not False:
        raise ValueError(
            "the pilot may read only the labels of the validation period (invariant 5(c), "
            "D-dd63): need pilot_eval.split=val and split.drop_val_anomalies=false, got "
            f"pilot_eval.split={pe['split']!r}, split.drop_val_anomalies={drop_val!r}"
        )
    for key in ("verify_run", "baseline_run"):
        if pe[key] == "???":
            raise ValueError(f"set pilot_eval.{key} on the command line")
    runs_dir = Path(cfg["paths"]["runs_dir"])
    verify_dir, baseline_dir = runs_dir / pe["verify_run"], runs_dir / pe["baseline_run"]

    # 1. the runs are of the right kind
    verify = _read_json(verify_dir / METRICS_FILE)
    if verify.get("mode") != "pilot" or verify.get("dry_run"):
        raise ValueError(
            f"{verify_dir} is not a real pilot run: mode={verify.get('mode')!r}, "
            f"dry_run={verify.get('dry_run', False)}"
        )
    period = _read_json(baseline_dir / METRICS_FILE).get("period")
    if period != "validation":
        raise ValueError(f"{baseline_dir} has period={period!r}, expected 'validation'")

    # 2. verdicts, windows and predictions agree; no label is read so far
    records = _read_jsonl(verify_dir / VERDICTS_FILE)
    window_rows = _read_jsonl(verify_dir / WINDOWS_FILE)
    predictions = pd.read_parquet(baseline_dir / PREDICTIONS_FILE)
    predictions = predictions[predictions["n_new"] > 0].sort_values("timestamp", kind="stable")
    expected_ids = predictions["group_id"].tolist()
    if len(expected_ids) != pe["expected_windows"] or len(set(expected_ids)) != len(expected_ids):
        raise ValueError(
            f"{baseline_dir} has {len(expected_ids)} new-template windows "
            f"({len(set(expected_ids))} distinct ids), expected {pe['expected_windows']}"
        )
    verdict_ids = [r["id"] for r in records]
    check_ids(verdict_ids, expected_ids)
    if [w["id"] for w in window_rows] != verdict_ids:
        raise ValueError(f"{WINDOWS_FILE} and {VERDICTS_FILE} do not list the same ids in order")
    routing = [c for c in predictions.columns if c.startswith(ROUTING_PREFIX)]
    if not routing or not (predictions[routing] == 1).all().all():
        raise ValueError(f"{ROUTING_PREFIX}* must exist and be 1 on every new-template window")

    # 3. labels
    processed_dir = Path(cfg["paths"]["processed_dir"]) / processed_key(cfg)
    label_path = processed_dir / f"{pe['split']}.parquet"
    labels = pd.read_parquet(label_path, columns=["group_id", "label"])
    joined = join_labels(verdict_ids, expected_ids, labels)

    # 4. compute, every array in the chronological order of expected_ids
    y_true = pd.Series(joined, index=verdict_ids).loc[expected_ids].to_numpy()
    record_of = {r["id"]: r for r in records}
    window_of = {w["id"]: w for w in window_rows}
    records = [record_of[i] for i in expected_ids]
    new = [frozenset(map(tuple, window_of[i]["new_templates"])) for i in expected_ids]
    preds = {
        "llm": np.asarray([flagged(r) for r in records]),
        "routing_only": np.ones(len(expected_ids), dtype=np.int64),
        "keyword": predictions["keyword"].to_numpy(),
    }
    days = calendar_days(predictions["timestamp"].to_numpy())
    boot = cfg["evaluation"]["bootstrap"]
    draw = (boot["n_resamples"], boot["seed"])
    n_undefined = undefined_j_resamples(y_true, *draw, None, days)
    runs = {name: _evaluate(y_true, p, days, boot) for name, p in preds.items()}

    paired = {}
    for other in ("routing_only", "keyword"):
        diff, low, high = paired_bootstrap_diff(
            y_true, preds["llm"], preds[other], "f1", *draw, boot["ci_level"], None, days
        )
        paired[f"vs_{other}"] = {"diff": diff, "ci_low": low, "ci_high": high}

    llm = runs["llm"]
    outcome = k3_outcome(llm["j"], llm["j_ci_low"])
    metrics = {
        "n_windows": len(expected_ids),
        "n_days": int(np.unique(days).size),
        "n_anomalous": int(y_true.sum()),
        "n_normal": int(y_true.size - y_true.sum()),
        **{name: _system_block(m, n_undefined) for name, m in runs.items()},
        "paired_f1": paired,
        "leave_one_group_out": _leave_one_group_out(
            y_true, preds["llm"], days, new, pe["top_groups"], boot
        ),
        "verdicts": _verdict_shares(records, y_true),
        "format_errors": int(sum(r["format_error"] for r in records)),
        "usage": {key: verify[key] for key in USAGE_KEYS},
        "k3": {
            "rule_outcome": outcome,
            "j": llm["j"],
            "ci_low": llm["j_ci_low"],
            "ci_high": llm["j_ci_high"],
        },
        "inputs": {"verify_run": pe["verify_run"], "baseline_run": pe["baseline_run"]},
    }

    # 5. write
    path = run_dir / METRICS_FILE
    text = json.dumps(metrics, indent=1, ensure_ascii=False, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    log_section(
        logger,
        "data",
        {
            "verify run": verify_dir,
            "baseline run": baseline_dir,
            "labels": label_path,
            **{k: metrics[k] for k in ("n_windows", "n_days", "n_anomalous", "n_normal")},
        },
    )
    _log_tables(logger, runs, metrics, cfg)
    log_section(logger, "outputs", {"metrics": path})
    logger.info(
        "K3 rule outcome: %s (J = %.4f, %.0f%% CI [%.4f, %.4f]); the user records the decision",
        outcome,
        llm["j"],
        100 * boot["ci_level"],
        llm["j_ci_low"],
        llm["j_ci_high"],
    )
