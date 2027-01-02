"""S9-8 (D-205e): one replicate of the cascade, detector seed s with LLM run s + 1.

The small BGL log of the S8-9 tests. Its test split is the windows 80 to 99; 82 and 85 hold a new
template id and 86 a widened template. LLM run 1 answers every test window, run 2 only those three.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import pytest
import test_gate_baselines as tg
from test_cascade_e2e import FakeLLM
from test_cascade_run import (
    POLICY_NAMES,
    TABLES,
    copy,
    forbid,
    read_json,
    read_lines,
    replay_cfg,
    replay_in,
    write_lines,
)
from test_llm_runner import ENV, answer

from cascadelad.utils.run import setup_logging
from cascadelad.verifiers import runner

world = tg.world

TEST_IDS = [f"w{i:09d}" for i in range(80, 100)]
NEW_IDS = ["w000000082", "w000000085", "w000000086"]
WIDENING = "session opened for user"


def first_run(lines: list[str]) -> str:
    """Run 1: the windows with NEW_A or a widened line are normal, the rest anomalous."""
    if any(line == tg.NEW_A or line.startswith(WIDENING) for line in lines):
        return answer("normal")
    return answer("anomalous", [1])


def second_run(lines: list[str]) -> str:
    """Run 2: the opposite verdict on every window."""
    return answer("anomalous", [2]) if "normal" in first_run(lines) else answer("normal")


def llm_run(
    world: dict, run_dir: Path, judge: Callable[[list[str]], str], index: int = 1, **llm
) -> Path:
    """LLM run `index` of the real verifier: run 1 on every test window, later ones on the new."""
    cfg = tg.compose_cfg("verify_bgl_test" if index == 1 else "verify_bgl_test_repeat")
    root = world["root"]
    cfg["dataset"].update(
        raw_dir=str(root / "raw"),
        grouping={"mode": "fixed", "size": tg.WINDOW, "step": tg.WINDOW},
    )
    cfg["parser"]["parsed_dir"] = str(root / "parsed")
    cfg["paths"]["processed_dir"] = str(root / "processed")
    cfg["llm"].update(cache_dir=str(run_dir.parent / "cache"), run_index=index, **llm)
    cfg["verify"].update(dry_run=False, max_workers=1)
    cfg["verify"]["llm_only"].update(
        parsed_key=world["parsed_key"],
        expected=dict(tg.TEST_COUNTS),
        expected_total=len(TEST_IDS),
    )
    run_dir.mkdir(parents=True)
    logger = setup_logging(run_dir)
    try:
        runner.run(cfg, run_dir, logger, transport=FakeLLM(judge), env=ENV)
    finally:
        tg.close_logger(logger)
    return run_dir


def replicate_cfg(
    world: dict, base: Path, first: Path, seeds: Sequence[int], repeat: Path | None
) -> dict:
    cfg = replay_cfg(world, base, first, period="test")
    cfg["gate_baselines"]["seeds"] = list(seeds)
    cfg["cascade_run"].update(
        expected_judgements=len(TEST_IDS),
        repeat_run=None if repeat is None else str(repeat),
        expected_repeat=len(NEW_IDS),
    )
    return cfg


@pytest.fixture(scope="module")
def base(world, tmp_path_factory) -> Path:
    run_dir = tmp_path_factory.mktemp("base_test") / "run"
    tg.run_in(run_dir, tg.gate_cfg(world, "test"))
    return run_dir


@pytest.fixture(scope="module")
def llm(world, tmp_path_factory) -> dict[int, Path]:
    root = tmp_path_factory.mktemp("llm")
    return {
        1: llm_run(world, root / "run1", first_run),
        2: llm_run(world, root / "run2", second_run, index=2),
    }


@pytest.fixture(scope="module")
def replicate(world, base, llm, tmp_path_factory) -> tuple[Path, dict]:
    """Detector seed 1 with LLM run 2."""
    run_dir = tmp_path_factory.mktemp("replicate") / "run"
    return run_dir, replay_in(run_dir, replicate_cfg(world, base, llm[1], [1], llm[2]))


def verdicts(path: Path) -> dict[str, str]:
    return {r["id"]: r["verdict"] for r in read_lines(path)}


# ---- which verdict decides -------------------------------------------------------------------


def test_s9_8_repeat_verdicts_replace_run_one_on_new_template_windows(llm, replicate):
    run_dir, metrics = replicate
    first, second = (verdicts(llm[i] / "verdicts.jsonl") for i in (1, 2))
    assert list(second) == NEW_IDS
    assert all(first[g] != second[g] for g in NEW_IDS)  # the runs disagree on every one

    used = verdicts(run_dir / "judgements.jsonl")
    assert {g: used[g] for g in NEW_IDS} == second
    decisions = pd.read_parquet(run_dir / "decisions.parquet")
    rows = decisions[decisions["policy"] == "no_registry"].set_index("group_id")
    assert rows.loc[NEW_IDS, "verdict"].to_dict() == second
    assert rows.loc[NEW_IDS, "pred"].tolist() == [int(second[g] != "normal") for g in NEW_IDS]
    assert (metrics["llm_run_index"], metrics["repeat_run"]) == (2, str(llm[2]))


def test_s9_8_known_windows_keep_run_one_verdicts(llm, replicate):
    first = verdicts(llm[1] / "verdicts.jsonl")
    used = verdicts(replicate[0] / "judgements.jsonl")
    assert list(used) == TEST_IDS
    known = [g for g in TEST_IDS if g not in NEW_IDS]
    assert {g: used[g] for g in known} == {g: first[g] for g in known}
    assert set(first[g] for g in known) == {"anomalous"}


def test_s9_8_repeat_run_writes_no_llm_only_policy(world, base, llm, replicate, tmp_path):
    """LLM-only is LLM run 1, so only the replicate of run 1 holds it."""
    run_dir, metrics = replicate
    assert list(metrics["policies"]) == POLICY_NAMES
    assert metrics["cost"]["llm_only"] == {
        "calls": len(TEST_IDS), "tokens": None, "available": False
    }  # fmt: skip
    assert "llm_only" not in set(pd.read_parquet(run_dir / "decisions.parquet")["policy"])

    first = replay_in(tmp_path / "run", replicate_cfg(world, base, llm[1], [0], None))
    assert list(first["policies"]) == [*POLICY_NAMES, "llm_only"]
    assert first["cost"]["llm_only"]["available"] is True


def test_s9_8_replay_without_repeat_is_unchanged(world, base, llm, tmp_path):
    """A missing repeat_run and a null one give the same files, with no new metric key."""
    cfgs = [replicate_cfg(world, base, llm[1], [0], None) for _ in range(2)]
    for key in ("repeat_run", "expected_repeat"):
        del cfgs[0]["cascade_run"][key]
    without, null = (replay_in(tmp_path / f"run{i}", cfg) for i, cfg in enumerate(cfgs))
    assert without == null
    assert list(null) == [
        "period", "dataset", "seeds", "main", "selection", "gate1", "max_lines", "policies",
        "cost",
    ]  # fmt: skip
    for name in TABLES:
        pd.testing.assert_frame_equal(
            *(pd.read_parquet(tmp_path / f"run{i}" / f"{name}.parquet") for i in range(2))
        )
    judged = [(tmp_path / f"run{i}" / "judgements.jsonl").read_bytes() for i in range(2)]
    assert judged[0] == judged[1]


# ---- checks ----------------------------------------------------------------------------------


def edited(source: Path, target: Path, **keys) -> Path:
    """A copy of an LLM run with other values in metrics.json."""
    copy(source, target)
    metrics = {**read_json(target / "metrics.json"), **keys}
    (target / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return target


def test_s9_8_seed_must_match_llm_run_index(world, base, llm, tmp_path, monkeypatch):
    """D-205e: seed s pairs with LLM run s + 1; checked before any data is read."""
    forbid(monkeypatch, "read_windows", "load_content")
    third = edited(llm[2], tmp_path / "third", run_index=3)
    one = edited(llm[2], tmp_path / "one", run_index=1)
    not_first = edited(llm[1], tmp_path / "not_first", run_index=2)
    cases = [
        (llm[1], [0], llm[2], "pairs with LLM run 1"),
        (llm[1], [1], third, "pairs with LLM run 2"),
        (llm[1], [0], one, "run 1 needs no repeat run"),
        (llm[1], [0, 1], llm[2], "one detector seed"),
        (not_first, [1], llm[2], "must be LLM run 1"),
    ]
    for i, (first, seeds, repeat, message) in enumerate(cases):
        with pytest.raises(ValueError, match=message):
            replay_in(tmp_path / f"run{i}", replicate_cfg(world, base, first, seeds, repeat))


def test_s9_8_repeat_must_share_model_provider_and_prompt(world, base, llm, tmp_path, monkeypatch):
    forbid(monkeypatch, "read_windows", "load_content")
    changes = {
        "model": "other", "provider": "other", "prompt_version": "v1", "dry_run": True,
        "selection_mode": "all",
    }  # fmt: skip
    for key, value in changes.items():
        repeat = edited(llm[2], tmp_path / key, **{key: value})
        message = "dry run" if key == "dry_run" else key
        with pytest.raises(ValueError, match=message):
            replay_in(tmp_path / f"run_{key}", replicate_cfg(world, base, llm[1], [1], repeat))


def test_s9_8_repeat_ids_must_be_the_new_template_windows(world, base, llm, tmp_path, monkeypatch):
    """Missing verdicts, another count or another N(S) stop before any scoring."""
    forbid(monkeypatch, "get_detector")
    short = copy(llm[2], tmp_path / "short")
    write_lines(short / "verdicts.jsonl", read_lines(short / "verdicts.jsonl")[:-1])
    other = copy(llm[2], tmp_path / "other")
    rows = read_lines(other / "windows.jsonl")
    rows[1]["new_templates"] = rows[0]["new_templates"]
    write_lines(other / "windows.jsonl", rows)
    cases = [
        (short, len(NEW_IDS), "verdict ids"),
        (llm[2], len(NEW_IDS) + 1, "expected_repeat"),
        (other, len(NEW_IDS), "windows.jsonl"),
    ]
    for i, (repeat, expected, message) in enumerate(cases):
        cfg = replicate_cfg(world, base, llm[1], [1], repeat)
        cfg["cascade_run"]["expected_repeat"] = expected
        with pytest.raises(ValueError, match=message):
            replay_in(tmp_path / f"run{i}", cfg)


def test_s9_8_repeat_replay_reads_no_label_column(
    world, base, llm, replicate, tmp_path, monkeypatch
):
    real_read, reads = pd.read_parquet, []

    def spy(path, *args, **kwargs):
        reads.append((Path(path).name, kwargs.get("columns")))
        return real_read(path, *args, **kwargs)

    cfg = replicate_cfg(world, base, llm[1], [1], llm[2])
    monkeypatch.setattr(pd, "read_parquet", spy)
    metrics = replay_in(tmp_path / "run", cfg)
    assert {"test.parquet", "predictions.parquet"} <= {name for name, _ in reads}
    for name, columns in reads:
        assert columns and not {"label", "line_labels"} & set(columns), name
    assert metrics == replicate[1]


# ---- configs ---------------------------------------------------------------------------------


def test_s9_8_test_experiments_compose():
    """The repeat run differs from LLM-only in the run index and the selection alone."""
    first, repeat = (tg.compose_cfg(f"verify_bgl_test{x}") for x in ("", "_repeat"))
    assert (first["llm"].pop("run_index"), repeat["llm"].pop("run_index")) == (1, 2)
    selections = [cfg["verify"]["llm_only"].pop("selection") for cfg in (first, repeat)]
    assert selections == ["all", "new_templates"]
    assert repeat["verify"]["dry_run"] is True
    del first["note"], repeat["note"]
    assert first == repeat

    cfg, val = tg.compose_cfg("replay_bgl_test"), tg.compose_cfg("replay_bgl_val")
    assert cfg["cascade_run"] == {
        "verify_run": "2026-12-25_bgl_verify_test_seed0",
        "baseline_run": "2026-12-25_bgl_gate_baselines_test_seed012",
        "expected_judgements": 9497,
        "repeat_run": None,
        "expected_repeat": 4941,
    }
    assert cfg["cascade"] == val["cascade"] and cfg["model"] == val["model"]
    assert cfg["threshold"] == val["threshold"] and cfg["llm"] == val["llm"]
    baseline = tg.compose_cfg("gate_baselines_bgl_test")["gate_baselines"]
    assert cfg["gate_baselines"] == {**baseline, "seeds": [0]}
    assert cfg["split"]["drop_val_anomalies"] is True
