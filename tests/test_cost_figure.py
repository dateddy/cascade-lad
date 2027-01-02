"""The cost figure of v0.3: numbers are copied, and a run that disagrees is refused."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from test_figures import NS
from test_registry_table import _cfg as _table_cfg
from test_registry_table import _edit

from cascadelad.evaluation.cost_figure import build
from cascadelad.evaluation.figures import CELL, LEFT, RIGHT, TOP, WIDE, ZERO

F1 = {"routing_only": (0.25, 0.25), "k3_a3": (0.4, 0.6), "no_registry": (0.5, 0.5)}


def _cfg(root):
    """The stored run of the table test, with F1 per seed and 9 calls where an LLM was asked."""
    base = _table_cfg(root)
    run = root / "runs/r"
    details, metrics = (json.loads((run / f"{f}.json").read_text()) for f in ("details", "metrics"))
    for name, values in F1.items():
        for seed, f1 in zip(details["systems"][name].values(), values, strict=True):
            seed["detection"] = {"f1": f1, "f1_ci_low": f1 - 0.1, "f1_ci_high": f1 + 0.1}
        metrics["test"]["systems"][name]["detection"] = {"f1": sum(values) / 2}
    per_seed = {
        "seed0": {"calls": 9, "prompt_tokens": 50},
        "seed1": {"calls": 9, "prompt_tokens": 150},
    }
    metrics["cost"] = {"policies": {"k3_a3": per_seed, "no_registry": per_seed}}
    (run / "details.json").write_text(json.dumps(details))
    (run / "metrics.json").write_text(json.dumps(metrics))
    _edit(root / "runs.jsonl", lambda r: r.update(metrics=metrics))
    return {
        "runs_dir": base["runs_dir"], "index_file": base["index_file"], "id": "E-1", "run": "r",
        "figure_file": str(root / "fig/f.svg"),
        "ticks": [-0.5, 0, 1], "values": {"f1": "F1", "j": "J"},
        "costs": {"calls": {"label": "Calls", "ticks": [1, 9]},
                  "prompt_tokens": {"label": "Tokens", "ticks": [10, 1000]}},
        "points": [{"label": "Main", "shape": "circle", "systems": ["k3_a3"]},
                   {"label": "Other", "shape": "ring", "systems": ["no_registry"]},
                   {"label": "Routing", "shape": "up", "systems": ["routing_only"]}],
    }  # fmt: skip


def test_figure_holds_the_stored_numbers(tmp_path):
    root = ET.fromstring(build(_cfg(tmp_path)).read_text(encoding="utf-8"))
    solid = [c for c in root.iter(f"{NS}circle") if c.get("fill") != "none"]
    f1_calls, _, f1_tokens = [(float(c.get("cx")), float(c.get("cy"))) for c in solid[:3]]
    assert f1_calls == (LEFT + WIDE - RIGHT, TOP + CELL / 3)  # 9 calls; 0.5 on -0.5 to 1
    assert f1_tokens[0] - f1_calls[0] == pytest.approx(  # 100 tokens, half way on the log axis
        WIDE + 42 - (WIDE - ZERO - RIGHT) / 2, abs=0.1
    )
    bar = next(root.iter(f"{NS}path")).get("d")  # lowest and highest bound: 0.3 to 0.7
    assert f"{TOP + CELL * 0.7 / 1.5:.1f}V{TOP + CELL * 0.3 / 1.5:.1f}" in bar


@pytest.mark.parametrize("file", ["details", "metrics"])
def test_f1_that_disagrees_is_refused(tmp_path, file):
    cfg = _cfg(tmp_path)

    def change(d):
        system = (d.get("test") or d)["systems"]["k3_a3"]
        system.get("seed0", system)["detection"]["f1"] += 0.01

    _edit(tmp_path / f"runs/r/{file}.json", change)
    with pytest.raises(ValueError, match="f1 is"):
        build(cfg)
    assert not Path(cfg["figure_file"]).exists()


@pytest.mark.parametrize("name", ["k3_a3", "routing_only"])  # the second asks no LLM
def test_calls_that_disagree_are_refused(tmp_path, name):
    cfg = _cfg(tmp_path)
    change = lambda d: d["systems"][name]["seed1"].update(n_calls_answered=7)  # noqa: E731
    _edit(tmp_path / "runs/r/details.json", change)
    with pytest.raises(ValueError, match="calls in details.json"):
        build(cfg)
    assert not Path(cfg["figure_file"]).exists()


def test_output_is_the_same_twice(tmp_path):
    cfg = _cfg(tmp_path)
    assert build(cfg).read_bytes() == build(cfg).read_bytes()
