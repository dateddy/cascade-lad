import json

import pandas as pd
import pytest

from cascadelad.evaluation.error_causes import build, wrong_decisions


def write_run(root, name="r", counts=None):
    """E1 is a false alarm, E2 a miss, E3 a hit, E4 a false alarm on an INFO line."""
    out = root / name
    out.mkdir()
    lines = [  # window, line, template, anomalous, severe
        (0, 0, "E1", False, True),
        (0, 1, "E4", False, False),
        (1, 10, "E2", True, True),
        (2, 20, "E3", True, True),
        (2, 21, "E1", False, True),  # window 2 is flagged rightly: no damage by E1
        (3, 30, None, True, True),  # an anomalous line of a known template
    ]
    frame = pd.DataFrame(
        lines, columns=["window", "line_pos", "template_id", "anomalous", "severe"]
    )
    frame.assign(fold=0, text=None).to_parquet(out / "evidence.parquet")
    said = {"E1": (0.8, 0), "E2": (0.1, 10), "E3": (0.9, 20), "E4": (0.7, 1)}
    rows = [
        {"fold": 0, "template_id": t, "text": None, "model": m, "nth_line": 0, "line_pos": pos,
         "a": a if m == "main" else 1 - a, "b": 1 - a if m == "main" else a, "c": 0.0,
         "format_error": False}
        for t, (a, pos) in said.items() for m in ("main", "second")
    ]  # fmt: skip
    pd.DataFrame(rows).to_parquet(out / "answers.parquet")
    pd.DataFrame({"window": range(4), "none": [1, 0, 1, 0]}).to_parquet(out / "predictions.parquet")
    counts = counts or {"tp": 1, "fp": 2, "fn": 1, "tn": 0}
    (out / "metrics.json").write_text(json.dumps({"templates": {"none": counts}}))
    return out


def cfg(root, **templates):
    names = {"dump": "Dump", "other": "Other"}
    return {
        "runs_dir": str(root),
        "output": str(root / "out" / "t.md"),
        "periods": {"Test": "r"},
        "causes": {k: {"label": v, "definition": f"def {k}"} for k, v in names.items()},
        "templates": {"dump": [], "other": [], **templates},
    }


def test_wrong_decisions_are_those_of_the_first_answer_of_the_main_model(tmp_path):
    wrong, windows = wrong_decisions(write_run(tmp_path))
    assert dict(zip(wrong["template_id"], wrong["flagged"], strict=True)) == {
        "E1": True, "E2": False, "E4": True,
    }  # fmt: skip
    hits = sorted(zip(windows["template_id"], windows["window"], strict=True))
    assert hits == [("E1", 0), ("E2", 1), ("E4", 0)]


def test_table_counts_templates_severity_and_windows(tmp_path):
    write_run(tmp_path)
    text = build(cfg(tmp_path, dump=["E1", "E4"], other=["E2"]))
    assert "| Dump | 2 / 0 | 1 | 1 |" in text  # one window, although it holds both templates
    assert "| Other | 0 / 1 | 0 | 1 |" in text
    assert "| **All** | 2 / 1 | 1 | 2 |" in text
    assert (tmp_path / "out" / "t.md").read_text(encoding="utf-8") == text


def test_counts_that_disagree_with_the_run_are_refused(tmp_path):
    run = write_run(tmp_path, counts={"tp": 1, "fp": 1, "fn": 1, "tn": 1})
    with pytest.raises(ValueError, match="metrics"):
        wrong_decisions(run)


@pytest.mark.parametrize(
    ("templates", "message"),
    [
        ({"dump": ["E1"], "other": ["E2"]}, r"without a cause \['E4'\]"),
        ({"dump": ["E1", "E4"], "other": ["E2", "E1"]}, r"listed twice \['E1'\]"),
        ({"dump": ["E1", "E4"], "other": ["E2", "E3"]}, r"not wrong \['E3'\]"),
        ({"dump": ["E1", "E4"], "typo": ["E2"]}, "listed under"),
    ],
)
def test_every_wrong_template_has_exactly_one_cause(tmp_path, templates, message):
    write_run(tmp_path)
    with pytest.raises(ValueError, match=message):
        build(cfg(tmp_path, **templates))
