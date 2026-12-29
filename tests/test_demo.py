"""Demo page: it repeats the stored run, refuses files that disagree, and needs no network."""

import base64
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from cascadelad.evaluation.demo import KEY, build, draw_cases, payload

ROOT = Path(__file__).resolve().parents[1]
TEXTS = ["ok", "ok", "ok", "it failed", "ok", "<b>fine</b>", "odd", "ok", "dump", "dump"]
NEW = {3: "E1", 5: "E2", 6: "E3", 8: "E4", 9: "E4"}  # line -> new template; windows of 2 lines
TRUE = {3, 6}
PRED = {"llm_severity": [1, 0, 0, 1], "keyword": [1, 0, 0, 0], "routing": [1, 1, 1, 1]}


@pytest.fixture
def cfg(tmp_path):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    stamp = "2005-06-03-15.42.50.{:06d}"
    log = [f"- 1 2005.06.03 N {stamp.format(i)} N RAS K FATAL {t}\n" for i, t in enumerate(TEXTS)]
    (tmp_path / "BGL.log").write_text("".join(log))  # no line is labelled: see the last test
    data = OmegaConf.to_container(OmegaConf.load(ROOT / "configs/dataset/bgl.yaml"))
    data |= {"raw_dir": str(tmp_path), "grouping": {"mode": "fixed", "size": 2, "step": 2},
             "expected": {"log_lines": 10}}  # fmt: skip
    gate = {"keywords": ["fail"], "models": {"main": {"model": "m", "provider": "p"}}}
    (run / "config.yaml").write_text(json.dumps({"dataset": data, "template_gate": gate}))
    (run / "git_commit.txt").write_text("a" * 40 + " clean\n")
    row = {"tp": 1, "fp": 1, "fn": 1, "tn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    metrics = {"rows": {"llm_severity": row}, "templates": {}, "paired_f1": {}, "prompt": "v"}
    (run / "metrics.json").write_text(json.dumps(metrics))
    pd.DataFrame([(0, i // 2, i, t, None, i in TRUE, True) for i, t in NEW.items()],
                 columns=["fold", "window", "line_pos", *KEY, "anomalous", "severe"],
                 ).to_parquet(run / "evidence.parquet")  # fmt: skip
    pd.DataFrame([(0, t, None, "main", 0, i, a, 0.1, 0.9 - a, False)
                  for t, i, a in (("E4", 8, 0.8), ("E1", 3, 0.8), ("E2", 5, 0.1), ("E3", 6, 0.1))],
                 columns=["fold", *KEY, "model", "nth_line", "line_pos", *"abc", "format_error"],
                 ).to_parquet(run / "answers.parquet")  # fmt: skip
    pd.DataFrame({"window": range(1, 5), **PRED}).to_parquet(run / "predictions.parquet")
    (tmp_path / "g.json").write_text(
        json.dumps({"rows": {"llm_severity": [row]}, "llm_calls": {"x": 4}})
    )
    flat = {f"rows.llm_severity.{k}": v for k, v in row.items()}
    index = [
        {"id": "E-1", "status": "ok", "dirty": 0, "sha": "a" * 7, "metrics": flat,
         "params": {"run_dir": "runs/r"}},
        {"id": "E-2", "metrics": {"rows.llm_severity": json.dumps([row])[:-9]}},
    ]  # fmt: skip
    (tmp_path / "runs.jsonl").write_text("\n".join(map(json.dumps, index)))
    return {"run_dir": str(run), "index_file": str(tmp_path / "runs.jsonl"), "index_id": "E-1",
            "table_file": str(tmp_path / "g.json"), "table_id": "E-2", "rule": "llm_severity",
            "output": str(tmp_path / "out" / "page.html"), "counters": ["keyword", "routing"],
            "cases": {"seed": 0, "per_kind": 3}, "systems": {"llm_severity": "v0.4"},
            "calls": {"llm_severity": ["x"]}}  # fmt: skip


def test_payload_matches_run(cfg):
    page = payload(cfg)
    assert page["alerts"] == PRED and page["start"] == 1
    assert [(t["id"], t["at"], t["flagged"], t["faulty"]) for t in page["templates"]] == [
        ("E1", 1, True, True), ("E2", 3, False, False),
        ("E3", 4, False, True), ("E4", 6, True, False),
    ]  # fmt: skip
    assert [page["texts"][i] for i in page["line_text"]] == TEXTS[2:]
    assert page["line_template"] == [-1, 0, -1, 1, 2, -1, 3, 3]
    assert page["systems"][0]["calls"] == [4]


@pytest.mark.parametrize("rule", ["llm_severity", "keyword"])
def test_payload_rejects_other_predictions(cfg, rule):
    path = Path(cfg["run_dir"]) / "predictions.parquet"
    pd.read_parquet(path).assign(**{rule: [0, 0, 0, 1]}).to_parquet(path)
    with pytest.raises(ValueError, match=f"{rule}: the stored files"):
        payload(cfg)


@pytest.mark.parametrize("key", ["tp", "f1"])
def test_payload_rejects_another_table(cfg, key):
    table = json.loads(Path(cfg["table_file"]).read_text())
    table["rows"]["llm_severity"][0][key] = 7
    Path(cfg["table_file"]).write_text(json.dumps(table))
    with pytest.raises(ValueError, match="table G"):
        payload(cfg)


def test_cases_follow_seed(cfg):
    want = {"tp": [0], "cleared": [1], "fn": [2], "fp": [3]}
    assert {k: c["windows"] for k, c in payload(cfg)["cases"].items()} == want
    kinds = {"tp": np.arange(100) >= 50}
    first, again, other = (draw_cases(kinds, seed, 3)["tp"] for seed in (0, 0, 1))
    assert first == again != other and first["of"] == 50
    assert len(first["windows"]) == 3 and min(first["windows"]) >= 50


def test_labels_come_from_evidence(cfg):
    assert payload(cfg)["true_lines"] == [1, 4]  # the raw log above marks no line


def test_page_is_self_contained(cfg):
    page = build(cfg).read_text(encoding="utf-8")
    assert not re.search(r"https?://|<link|\bsrc=|@import|url\(|innerHTML", page)


def test_page_embeds_payload(cfg):
    page = build(cfg).read_text(encoding="utf-8")
    packed = re.search(r'id="data">([^<]*)<', page)[1]
    assert json.loads(gzip.decompress(base64.b64decode(packed))) == payload(cfg)
