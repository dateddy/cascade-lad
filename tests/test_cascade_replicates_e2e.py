"""S9-8: the real chain over two replicates on the test split, with fake LLM runs.

LLM-only on every test window (run 1) -> run 2 on the new-template windows -> one replay per
replicate -> one evaluation. Of the new-template windows only 82 is anomalous; 85 and 86 are normal.
"""

from pathlib import Path

import pandas as pd
import pytest
import test_gate_baselines as tg
from test_cascade_replicates import (
    NEW_IDS,
    TEST_IDS,
    first_run,
    llm_run,
    replicate_cfg,
    second_run,
)
from test_cascade_run import read_json, replay_in

from cascadelad.data.prepare import processed_key
from cascadelad.evaluation import cascade_eval
from cascadelad.utils.run import setup_logging

world = tg.world
COUNTS = ("tp", "fp", "fn", "tn")


@pytest.fixture(scope="module")
def base(world, tmp_path_factory) -> tuple[Path, dict]:
    run_dir = tmp_path_factory.mktemp("base_e2e") / "run"
    return run_dir, tg.run_in(run_dir, tg.gate_cfg(world, "test"))


def evaluate(world: dict, run_dir: Path, base: Path, replays: list[Path]) -> tuple[dict, dict]:
    cfg, root = tg.compose_cfg("evaluate_replay_bgl_test"), world["root"]
    cfg["dataset"].update(
        raw_dir=str(root / "raw"),
        grouping={"mode": "fixed", "size": tg.WINDOW, "step": tg.WINDOW},
    )
    cfg["parser"]["parsed_dir"] = str(root / "parsed")
    cfg["paths"]["processed_dir"] = str(root / "processed")
    cfg["gate_baselines"]["seeds"] = list(tg.SEEDS)
    cfg["cascade_eval"].update(
        replay_runs=[str(r) for r in replays],
        baseline_run=str(base),
        source_run=str(root / "runs" / "src_seed{seed}"),
    )
    cfg["evaluation"]["bootstrap"]["n_resamples"] = 40
    assert processed_key(cfg) == world["main"].name
    run_dir.mkdir()
    logger = setup_logging(run_dir)
    try:
        cascade_eval.run(cfg, run_dir, logger)
    finally:
        tg.close_logger(logger)
    return read_json(run_dir / "metrics.json"), read_json(run_dir / "details.json")


def chain(world: dict, base: Path, tmp_path: Path, judges) -> dict:
    """LLM runs 1 and 2, replicates (seed 0, run 1) and (seed 1, run 2), one evaluation."""
    llm = [llm_run(world, tmp_path / f"llm{i}", j, index=i) for i, j in enumerate(judges, start=1)]
    replays = [tmp_path / f"replay{s}" for s in tg.SEEDS]
    for seed, repeat in zip(tg.SEEDS, (None, llm[1]), strict=True):
        replay_in(replays[seed], replicate_cfg(world, base, llm[0], [seed], repeat))
    metrics, details = evaluate(world, tmp_path / "eval", base, replays)
    return {"llm": llm, "replays": replays, "metrics": metrics, "details": details}


def test_s9_8_chain_over_replicates(world, base, tmp_path):
    run = chain(world, base[0], tmp_path, (first_run, second_run))
    test, systems = run["metrics"]["test"], run["details"]["systems"]
    assert (test["n_windows"], test["n_new_template"], test["n_anomalous"]) == (20, 3, 2)

    # run 1 calls 85 anomalous and 82, 86 normal; run 2 the opposite
    views = [systems["no_registry"][f"seed{s}"]["new_template"] for s in tg.SEEDS]
    assert [(v["fp_cleared"], v["tp_lost"]) for v in views] == [(1, 1), (1, 0)]
    assert test["agreement"]["n_windows"] == len(NEW_IDS)
    assert test["agreement"]["same_label"]["count"] == 0

    # the controls score as in the run that made them
    for name in ("routing_only", "detector_only"):
        for seed in tg.SEEDS:
            got = systems[name][f"seed{seed}"]["detection"]
            want = base[1]["rows"][name][f"seed{seed}"]
            assert {k: got[k] for k in COUNTS} == {k: want[k] for k in COUNTS}
    keyword = systems["keyword"]["seed0"]["detection"]
    assert {k: keyword[k] for k in COUNTS} == {
        k: base[1]["rows"]["keyword"]["all"][k] for k in COUNTS
    }
    assert systems["always_anomaly"]["seed0"]["detection"]["fp"] == len(TEST_IDS) - 2

    assert set(test["hypotheses"]) == {"H1", "H2", "H4"}
    cost = run["metrics"]["cost"]
    assert cost["llm_only"]["calls"] == len(TEST_IDS) and cost["llm_only"]["available"] is True
    assert set(cost["registry_cache"]) == {"seed0", "seed1"}


def test_s9_8_equal_llm_runs_give_equal_replicates_and_full_agreement(world, base, tmp_path):
    run = chain(world, base[0], tmp_path, (first_run, first_run))
    assert run["metrics"]["test"]["agreement"]["same_verdict"]["share"] == 1.0
    decisions = [pd.read_parquet(r / "decisions.parquet") for r in run["replays"]]
    columns = ["policy", "group_id", "pred", "verdict", "decided_by"]
    first, second = (
        d[d["group_id"].isin(NEW_IDS) & (d["policy"] != "llm_only")][columns].reset_index(drop=True)
        for d in decisions
    )
    pd.testing.assert_frame_equal(first, second)
    registry = run["details"]["registry"]["k3_a3"]
    assert registry["seed0"] == registry["seed1"]


def test_s9_8_repeat_run_never_reads_run_one_cache(world, tmp_path):
    """Both runs share one cache directory; the run index keeps their answers apart."""
    llm_run(world, tmp_path / "run1", first_run)
    fresh = llm_run(world, tmp_path / "run2", second_run, index=2)
    again = llm_run(world, tmp_path / "run2_again", second_run, index=2)
    calls, cached = (read_json(d / "metrics.json")["cost"] for d in (fresh, again))
    assert calls["api_calls_this_run"] == len(NEW_IDS) and calls["cache_hits_this_run"] == 0
    assert cached["api_calls_this_run"] == 0 and cached["cache_hits_this_run"] == len(NEW_IDS)
