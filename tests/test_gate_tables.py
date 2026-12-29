"""Ablation tables from stored gate runs: numbers are copied, and doubtful runs are refused."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cascadelad.evaluation.gate_tables import build, read_run

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"none": "LLM alone", "two_models": "Two models", "llm_severity": "Severity"}
SHA = "a" * 40


def _write_run(root, name, state="clean", prompt="template_v1", main="qwen", severity=False):
    run = root / name
    run.mkdir(parents=True)
    (run / "git_commit.txt").write_text(f"{SHA} {state}\n")
    models = {k: {"model": v, "provider": f"p-{v}"} for k, v in (("main", main), ("second", "b"))}
    (run / "config.yaml").write_text(json.dumps({"template_gate": {"models": models}}))
    rules = ["none", "two_models"] + ["llm_severity"] * severity
    row = {"tp": 10, "fp": 7, "fn": 3, "n": 100, "ci_n_clusters": 5, "au_pr": float("nan"),
           "f1": 0.4321, "f1_ci_low": 0.125, "f1_ci_high": 0.875}  # fmt: skip
    metrics = {
        "rows": {r: row for r in rules},
        "templates": {"none": {"tp": 4, "fp": 5, "fn": 1, "tn": 9}},
        "paired_f1": {"two_models - none": {"diff": 0.111, "low": -0.222, "high": 0.333}},
        "prompt": prompt,
    }
    (run / "metrics.json").write_text(json.dumps(metrics))
    return run


def _record(i, run):
    metrics = json.loads((run / "metrics.json").read_text())
    flat = {f"{b}.{n}.{k}": v for b in ("rows", "templates", "paired_f1")
            for n, values in metrics[b].items() for k, v in values.items() if v == v}  # fmt: skip
    return {"id": f"E-{i}", "status": "ok", "dirty": 0, "sha": SHA[:7],
            "params": {"run_dir": f"runs/{run.name}"}, "metrics": flat}  # fmt: skip


def _cfg(tmp_path, **second):
    runs = [_write_run(tmp_path / "runs", "p0", severity=True),
            _write_run(tmp_path / "runs", "p1", **second)]  # fmt: skip
    index = tmp_path / "runs.jsonl"
    index.write_text("".join(json.dumps(_record(i, r)) + "\n" for i, r in enumerate(runs)))
    return {
        "title": "T", "notes": ["Note."], "runs_dir": str(tmp_path / "runs"),
        "index_file": str(index), "table_file": str(tmp_path / "out" / "t.md"),
        "periods": [{"title": f"P{i}", "evidence": "test", "id": f"E-{i}", "run": r.name}
                    for i, r in enumerate(runs)],
        "confirmation": LABELS, "pairs": [["two_models", "none"]],
    }  # fmt: skip


def test_tables_hold_the_stored_numbers(tmp_path):
    text = build(_cfg(tmp_path)).read_text(encoding="utf-8")
    f1 = "0.432 [0.125, 0.875]"
    assert f"| LLM alone | {f1} | {f1} |" in text
    assert "| LLM alone | 7 / 3 | 7 / 3 |" in text
    assert "| LLM alone | 4 of 5 / 5 of 14 | 4 of 5 / 5 of 14 |" in text
    assert "| Two models − LLM alone | +0.111 [-0.222, +0.333] | +0.111 [-0.222, +0.333] |" in text
    assert "| P1 | test | E-1 | p1 | aaaaaaa | 13 of 100 | 5 |" in text


def test_missing_rule_is_a_dash_not_a_zero(tmp_path):
    text = build(_cfg(tmp_path)).read_text(encoding="utf-8")  # only P0 stored severity
    assert "| Severity | 0.432 [0.125, 0.875] | – |" in text
    assert "| Severity | 7 / 3 | – |" in text
    assert "| Two models | – | – |" in text  # no count per template stored


@pytest.mark.parametrize("state", ["dirty", ""])
def test_dirty_run_is_refused(tmp_path, state):
    with pytest.raises(ValueError, match="not clean"):
        read_run(_write_run(tmp_path, "r", state=state))


def test_incomplete_run_is_refused(tmp_path):
    run = _write_run(tmp_path, "r")
    (run / "metrics.json").write_text('{"rows": {}}')
    with pytest.raises(ValueError, match="no templates, paired_f1, prompt"):
        read_run(run)
    (run / "config.yaml").unlink()
    with pytest.raises(ValueError, match=r"missing config\.yaml"):
        read_run(run)


@pytest.mark.parametrize("second", [{"prompt": "template_v2"}, {"main": "other"}])
def test_runs_with_other_frozen_parts_are_refused(tmp_path, second):
    with pytest.raises(ValueError, match="frozen"):
        build(_cfg(tmp_path, **second))


def _change(metrics):
    metrics["rows"]["none"]["fp"] = 8


def _cut(metrics):
    del metrics["rows"]["llm_severity"]


@pytest.mark.parametrize("edit", [_change, _cut])
def test_run_that_disagrees_with_the_index_is_refused(tmp_path, edit):
    cfg = _cfg(tmp_path)
    path = tmp_path / "runs" / "p0" / "metrics.json"
    metrics = json.loads(path.read_text())
    edit(metrics)
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="p0, E-0: rows"):
        build(cfg)


def test_index_entry_of_another_run_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["periods"][1]["id"] = "E-0"
    with pytest.raises(ValueError, match="the index names runs/p0"):
        build(cfg)


def test_name_that_no_run_stored_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["confirmation"] = {**LABELS, "two_model": "Typo"}
    with pytest.raises(ValueError, match="no run stored"):
        build(cfg)


def test_output_is_the_same_twice(tmp_path):
    cfg = _cfg(tmp_path)
    first = build(cfg).read_bytes()
    assert first == build(cfg).read_bytes()


def test_script_writes_the_table(tmp_path):
    cfg = _cfg(tmp_path)
    keys = ("runs_dir", "index_file", "table_file")
    periods = ",".join("{" + ",".join(f"{k}:{v}" for k, v in p.items()) + "}"
                       for p in cfg["periods"])  # fmt: skip
    dropped = ("own_confidence", "same_model", "two_models_severity")
    result = subprocess.run(
        [sys.executable, "scripts/gate_tables.py", f"periods=[{periods}]",
         *(f"{k}={Path(cfg[k]).as_posix()}" for k in keys),
         *(f"~confirmation.{rule}" for rule in dropped), "pairs=[[two_models,none]]"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert "| Second model | 0.432" in Path(cfg["table_file"]).read_text(encoding="utf-8")
