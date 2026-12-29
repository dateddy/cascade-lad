"""The RQ4 table of v0.3: numbers are copied, and doubtful runs are refused."""

import json

import pytest
from hydra import compose, initialize_config_dir
from test_gate_tables import ROOT, SHA

from cascadelad.evaluation.registry_table import build

STATES = {"NEW": 4, "PENDING": 1, "ALLOWED": 2, "FLAGGED": 3, "ESCALATED": 0}


def _system(j, cleared, alarms=None):
    view = {"n_anomalous": 7, "n_normal": 5, "fp_cleared": cleared, "tp_lost": 1,
            "j": j, "j_ci_low": j - 0.1, "j_ci_high": j + 0.1}  # fmt: skip
    if alarms is None:
        return {"new_template": view}
    damage = {"false_alarms": alarms, "missed": 0}
    return {"new_template": view, "damage": damage, "n_calls_answered": 8, "n_calls_unanswered": 1}


def _registry(states=STATES):
    return {"states": states, "wrong_allowed": {"count": 1, "n_allowed": states["ALLOWED"]},
            "wrong_flagged": {"count": 2, "n_flagged": states["FLAGGED"]}}  # fmt: skip


def _cfg(root, period="test", h4=True):
    systems = {
        "routing_only": {f"seed{s}": _system(0.0, 0) for s in (0, 1)},
        "k3_a3": {"seed0": _system(0.25, 3, 6), "seed1": _system(0.35, 4, 6)},
        "no_registry": {f"seed{s}": _system(0.2, 2, 0) for s in (0, 1)},
    }
    registry = {"k3_a3": _registry(), "no_registry": _registry(dict.fromkeys(STATES, 0))}
    if period == "test":
        registry = {n: {"seed0": r, "seed1": r} for n, r in registry.items()}
    gain = {"diff": 0.06, "seed0": {"ci_low": 0.01}, "seed1": {"ci_low": -0.02}}
    means = {n: sum(s["new_template"]["j"] for s in v.values()) / 2 for n, v in systems.items()}
    block = {"n_new_template": 12, "n_days": 3, "paired_j": {"k3_a3_vs_k3_a1": gain},
             "systems": {n: {"new_template": {"j": j}} for n, j in means.items()}}  # fmt: skip
    if h4:
        part = {"value": 0.06, "threshold": 0.05, "passed": False}
        block["hypotheses"] = {"H4": {"passed": False, "parts": {"j_gain": part}}}
    metrics = {"period": period, "main": "k3_a3", period: block}
    run = root / "runs" / "r"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "details.json").write_text(json.dumps({"systems": systems, "registry": registry}))
    (run / "git_commit.txt").write_text(f"{SHA} dirty\n")
    record = {"id": "E-1", "status": "ok", "dirty": 0, "sha": SHA[:7],
              "params": {"run_dir": "runs/r"}, "metrics": metrics}  # fmt: skip
    (root / "runs.jsonl").write_text(json.dumps(record) + "\n")
    return {
        "title": "T", "notes": ["Note."], "runs_dir": str(root / "runs"),
        "index_file": str(root / "runs.jsonl"), "table_file": str(root / "t.md"),
        "periods": [{"title": "P", "evidence": "test", "id": "E-1", "run": "r"}],
        "controls": {"routing_only": "Routing"},
        "policies": {"k3_a3": "Main", "no_registry": "None"},
    }  # fmt: skip


@pytest.mark.parametrize("period", ["test", "validation"])  # one registry per seed, or one
def test_table_copies_stored_numbers(tmp_path, period):
    text = build(_cfg(tmp_path, period)).read_text(encoding="utf-8")
    assert "| Main | 3 to 4 | 1 | +0.300 [+0.150, +0.450] |" in text
    assert "| Main | 5 | 0 | 1 of 2 | 2 of 3 | 6 | 0 | 9 |" in text
    assert "| None | – | – | – | – | 0 | 0 | 9 |" in text
    assert "| P | test | E-1 | r | aaaaaaa | 7 of 12 | 3 |" in text
    assert "| P | k3_a3 − k3_a1 | +0.0600 | +0.0100, -0.0200 | 0.05 | Fails |" in text
    tables = [t.splitlines() for t in text.split("\n\n") if t.startswith("|")]
    assert all(len({line.count("|") for line in table}) == 1 for table in tables)


def test_period_without_a_judgement_is_not_judged(tmp_path):
    text = build(_cfg(tmp_path, "validation", h4=False)).read_text(encoding="utf-8")
    assert "| – | Not judged: the threshold was fixed on this period |" in text


def _edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    ("file", "change", "message"),
    [
        ("runs.jsonl", lambda r: r.update(dirty=1), "not a clean"),
        ("runs.jsonl", lambda r: r.update(sha="bbbbbbb"), "the index names"),
        ("runs/r/metrics.json", lambda m: m["test"].update(n_days=4), "n_days is 4, index 3"),
        ("runs/r/metrics.json", lambda m: m["test"].pop("n_days"), "n_days is None, index 3"),
        (
            "runs/r/details.json",
            lambda d: d["systems"]["k3_a3"]["seed0"]["new_template"].update(j=0.5),
            "J of k3_a3",
        ),
    ],
)
def test_doubtful_run_is_refused(tmp_path, file, change, message):
    cfg = _cfg(tmp_path)
    _edit(tmp_path / file, change)
    with pytest.raises(ValueError, match=message):
        build(cfg)


def test_policy_that_was_not_stored_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["policies"]["k9_a9"] = "Typo"
    with pytest.raises(ValueError, match="did not store"):
        build(cfg)


def test_config_lists_every_policy_of_the_grid():
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        grid = compose("config", overrides=["+cascade=two_gate"]).cascade.policies
        table = compose("registry_table")
    # the two rows without the cache decide as their twins do (spec 4.5, ablation "Cache")
    assert set(table.policies) == {n for n in grid if not n.endswith("_no_cache")}
