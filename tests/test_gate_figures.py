"""Figures from stored gate runs: numbers are copied, and doubtful inputs are refused."""

import json

import pytest
from test_gate_tables import _cfg as _tables_cfg

from cascadelad.evaluation.figures import Mark
from cascadelad.evaluation.gate_figures import build, v03_mark
from cascadelad.evaluation.gate_tables import read_run

RULES = {"none": "LLM alone", "llm_severity": "Severity", "cascade_v03": "v0.3"}


def _cfg(tmp_path):
    """Two stored runs, the second without severity, and a table G for the first."""
    base = _tables_cfg(tmp_path)
    seeds = [{"f1": f, "f1_ci_low": f - 0.1, "f1_ci_high": f + 0.1} for f in (0.2, 0.4)]
    rows = json.loads((tmp_path / "runs/p0/metrics.json").read_text())["rows"]
    table = {"rows": {**{k: [r] for k, r in rows.items()}, "cascade_v03": seeds}}
    (tmp_path / "g.json").write_text(json.dumps(table))
    diffs = {f"paired_f1.llm_severity - cascade_v03.seed{i}.diff": 0.4321 - s["f1"]
             for i, s in enumerate(seeds)}  # fmt: skip
    with open(base["index_file"], "a") as f:
        f.write(json.dumps({"id": "E-g", "metrics": diffs}) + "\n")
    absent = {"llm_severity": "no field", "cascade_v03": "not run"}
    f1 = {"periods": ["p0", "p1"], "rows": list(RULES), "xlabel": "x", "ticks": [0, 0.5, 1]}
    pair = {"periods": ["p1"], "rows": ["none"], "xlabel": "x", "ticks": [-1, 0, 1]}
    return {
        "runs_dir": base["runs_dir"], "index_file": base["index_file"],
        "figures_dir": str(tmp_path / "fig"), "labels": RULES,
        "table_g": {"file": str(tmp_path / "g.json"), "id": "E-g", "period": "p0"},
        "periods": {"p0": {"title": "P0", "main": "llm_severity", "id": "E-0", "run": "p0"},
                    "p1": {"title": "P1", "main": "none", "id": "E-1", "run": "p1",
                           "absent": absent}},
        "figures": {"f1": f1, "pair": {**pair, "minus_row": "two_models"}},
    }  # fmt: skip


def test_figures_hold_the_stored_numbers(tmp_path):
    cfg = _cfg(tmp_path)
    f1, pair = (p.read_text(encoding="utf-8") for p in build(cfg))
    assert "M189.4 41.0H299.6M" in f1  # none in p0: 0.125 to 0.875 of 147 px from 171
    assert f1.count("no field") == f1.count("not run") == 1
    assert 'cx="252.7"' in pair  # 0.111 on an axis from -1 to 1
    table, record = json.loads((tmp_path / "g.json").read_text()), {"id": "E-g"}
    lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    record["metrics"] = json.loads(lines[-1])["metrics"]
    mark = v03_mark(table, read_run(tmp_path / "runs/p0"), record)
    assert (mark.point, mark.low, mark.high) == pytest.approx((0.3, 0.1, 0.5))
    assert isinstance(mark, Mark)


@pytest.mark.parametrize("rule, key", [("none", "fp"), ("cascade_v03", "f1")])
def test_table_g_that_disagrees_is_refused(tmp_path, rule, key):
    cfg = _cfg(tmp_path)
    path = tmp_path / "g.json"
    table = json.loads(path.read_text())
    table["rows"][rule][0][key] += 1
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="disagree"):
        build(cfg)
    assert not (tmp_path / "fig").exists()


def test_dirty_run_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    (tmp_path / "runs/p1/git_commit.txt").write_text("a" * 40 + " dirty\n")
    with pytest.raises(ValueError, match="not clean"):
        build(cfg)


def test_output_is_the_same_twice(tmp_path):
    cfg = _cfg(tmp_path)
    first = [p.read_bytes() for p in build(cfg)]
    assert first == [p.read_bytes() for p in build(cfg)]
