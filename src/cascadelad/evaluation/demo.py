"""Demo page (spec 11): replays the stored BGL test results of v0.4 in one offline HTML file.

Computes no new result. Labels come only from the run's evidence.parquet; the raw log gives the
text and time of the lines, and its label column is dropped as soon as the loader returns.
"""

from __future__ import annotations

import base64
import gzip
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from cascadelad.data.loaders import get_loader
from cascadelad.evaluation.gate_tables import check_index, read_run
from cascadelad.methods.template_gate import flagged_templates
from cascadelad.verifiers.template_judge import Judgement

KEY = ["template_id", "text"]
CHECKED = ("tp", "fp", "fn", "tn", "f1", "f1_ci_low", "f1_ci_high")
SLOT = "__PAYLOAD__"  # in demo.html


def _systems(cfg: Mapping, table: Mapping, stored: Mapping, record: Mapping) -> list[dict]:
    """Rows of table G for the page, checked against the index and against the replayed run."""
    rows = []
    for name, label in cfg["systems"].items():
        seeds = table["rows"][name]
        # The index keeps only the start of a list: counts, precision, recall, F1 of the first seed.
        if not json.dumps(seeds).startswith(record["metrics"][f"rows.{name}"]):
            raise ValueError(f"table G, {name}: differs from {record['id']}")
        if name in stored and any(seeds[0].get(k) != stored[name].get(k) for k in CHECKED):
            raise ValueError(f"table G, {name}: differs from the replayed run")
        row = {k: float(np.mean([s[k] for s in seeds])) for k in ("precision", "recall", "f1",
                                                                  "fp", "fn")}  # fmt: skip
        one = seeds[0] if len(seeds) == 1 else {}  # no interval over seeds is stored
        calls = [table["llm_calls"][c] for c in cfg["calls"].get(name, [])]
        rows.append({"name": label, **row, "low": one.get("f1_ci_low"),
                     "high": one.get("f1_ci_high"), "calls": calls})  # fmt: skip
    return rows


def draw_cases(kinds: Mapping[str, np.ndarray], seed: int, per_kind: int) -> dict[str, dict]:
    """Up to `per_kind` windows of each kind, drawn at random with the same seed (spec 11.3)."""
    cases = {}
    for kind, where in kinds.items():
        pool = np.flatnonzero(where)
        chosen = np.random.default_rng(seed).choice(pool, min(per_kind, len(pool)), replace=False)
        cases[kind] = {"of": len(pool), "windows": sorted(chosen.tolist())}
    return cases


def payload(cfg: Mapping) -> dict:
    """Everything the page shows; raises if the stored files do not agree with each other."""
    run_dir, rule = Path(cfg["run_dir"]), cfg["rule"]
    index = map(json.loads, Path(cfg["index_file"]).read_text(encoding="utf-8").splitlines())
    index = {r["id"]: r for r in index}
    run = read_run(run_dir)
    check_index(run, index[cfg["index_id"]])
    run_cfg = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml"))
    lines, answers, pred = (
        pd.read_parquet(run_dir / f"{f}.parquet") for f in ("evidence", "answers", "predictions")
    )
    size, start, n = run_cfg["dataset"]["grouping"]["size"], int(pred["window"].iloc[0]), len(pred)
    if pred["window"].tolist() != list(range(start, start + n)):
        raise ValueError(f"{run_dir.name}: the windows are not consecutive")
    log = get_loader(run_cfg["dataset"]["loader"], run_cfg["dataset"]).load()
    if len(log) != run_cfg["dataset"]["expected"]["log_lines"]:
        raise ValueError(f"the raw log has {len(log)} lines")
    log = log[["timestamp", "content"]].iloc[start * size : (start + n) * size]

    # The templates in the order in which the LLM was asked, one answer each.
    for frame in (lines, answers):
        frame["text"] = frame["text"].fillna("")  # a template that was never widened has no text
    lines["at"] = lines["line_pos"] - start * size
    first = answers[(answers["model"] == "main") & (answers["nth_line"] == 0)]
    first = first.sort_values("line_pos").reset_index(drop=True)
    number = {(t.template_id, t.text): t.Index for t in first.itertuples()}
    severe_line = lines.set_index("line_pos")["severe"]
    judged = {k: [Judgement(t.a, t.b, t.c, t.format_error)]
              for k, t in zip(number, first.itertuples(), strict=True)}  # fmt: skip
    severe = {k: bool(severe_line[p]) for k, p in zip(number, first["line_pos"], strict=True)}
    flagged = flagged_templates(rule, list(number), main=judged, severe=severe)
    new = lines[lines["template_id"].notna()]
    of_line = np.full(n * size, -1)
    of_line[new["at"]] = [number[k] for k in zip(new["template_id"], new["text"], strict=True)]
    faulty = set(of_line[new.loc[new["anomalous"], "at"]])

    # Rebuilt from the answers and from the text: both must give the stored predictions back.
    hit = np.isin(of_line, [number[k] for k in flagged]).reshape(n, size).any(axis=1)
    word = re.compile("|".join(map(re.escape, run_cfg["template_gate"]["keywords"])), re.I)
    said = np.zeros(n * size, dtype=bool)
    said[new["at"]] = [bool(word.search(log["content"].iat[i])) for i in new["at"]]
    for name, flags in ((rule, hit), ("keyword", said.reshape(n, size).any(axis=1))):
        if not np.array_equal(flags, pred[name].to_numpy(dtype=bool)):
            raise ValueError(f"{name}: the stored files do not give the stored predictions back")
    true_lines = np.sort(lines.loc[lines["anomalous"], "at"].to_numpy())
    truth = np.isin(np.arange(n), true_lines // size)
    routed = pred["routing"].to_numpy(dtype=bool)
    kinds = {"tp": hit & truth, "cleared": routed & ~hit & ~truth, "fn": ~hit & truth,
             "fp": hit & ~truth}  # fmt: skip
    if any(kinds[k].sum() != run.metrics["rows"][rule][k] for k in ("tp", "fp", "fn")):
        raise ValueError("the labelled lines do not give the counts of metrics.json back")

    text_of, texts = pd.factorize(log["content"])
    table = json.loads(Path(cfg["table_file"]).read_text(encoding="utf-8"))
    return {
        "source": f"{cfg['index_id']} ({run.name}, commit {run.sha[:7]}); table G: "
                  f"{cfg['table_id']}; model: {run.models['main'][0]}",
        "start": start, "size": size,
        "time": log["timestamp"].iloc[::size].dt.strftime("%Y-%m-%d %H:%M:%S").tolist(),
        "texts": texts.tolist(), "line_text": text_of.tolist(), "line_template": of_line.tolist(),
        "true_lines": true_lines.tolist(),
        "alerts": {r: pred[r].tolist() for r in (rule, *cfg["counters"])}, "rule": rule,
        "templates": [
            {"id": t.template_id, "at": t.line_pos - start * size, "abc": [t.a, t.b, t.c],
             "severe": severe[k], "flagged": k in flagged, "faulty": t.Index in faulty}
            for k, t in zip(number, first.itertuples(), strict=True)
        ],
        "cases": draw_cases(kinds, **cfg["cases"]),
        "systems": _systems(cfg, table, run.metrics["rows"], index[cfg["table_id"]]),
    }  # fmt: skip


def build(cfg: Mapping) -> Path:
    """The page with its data inside, compressed; equal inputs give an equal file."""
    data = json.dumps(payload(cfg), separators=(",", ":"), ensure_ascii=False).encode()
    page = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    packed = base64.b64encode(gzip.compress(data, mtime=0)).decode()
    path = Path(cfg["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace(SLOT, packed), encoding="utf-8", newline="\n")
    return path
