"""S9: the replay run and the policy grid, on the small BGL log of the S8-9 tests.

The baseline run comes from `gate_baselines` and the verdicts from the verifier runner with a
fake transport, so the replay reads the files those two really write.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import test_gate_baselines as tg
from test_llm_runner import ENV, Transport, answer, completion

from cascadelad.data.vocab import Vocab
from cascadelad.detectors import get_detector
from cascadelad.evaluation.thresholds import compute_decision
from cascadelad.methods import cascade_run as cr
from cascadelad.methods.cascade import DECISION_COLUMNS, CascadePolicy
from cascadelad.methods.pipeline import check_score_from, score_from_checkpoint
from cascadelad.utils.run import setup_logging
from cascadelad.verifiers import runner

world = tg.world

SEEDS = tg.SEEDS
VAL_IDS = [f"w{i:09d}" for i in range(70, 80)]  # D_val+
NEW_IDS = ["w000000072", "w000000074", "w000000076"]
GRID_NAMES = [f"k{k}_a{a}" for k in (1, 3, 5) for a in (1, 3, 5)]
POLICY_NAMES = [
    *GRID_NAMES,
    "k3_a3_all_open",
    "no_registry",
    "k3_a3_no_cache",
    "no_registry_no_cache",
]
CELLS = {
    "registry_cache": "k3_a3",
    "registry_no_cache": "k3_a3_no_cache",
    "no_registry_cache": "no_registry",
    "no_registry_no_cache": "no_registry_no_cache",
}
TABLES = ("decisions", "registry", "windows", "template_lines", "calls")


def run_verifier(world: dict, run_dir: Path, experiment: str, outcomes: list, **pilot) -> Path:
    """A real verifier run over the synthetic log; outcome i answers window i."""
    cfg, root = tg.compose_cfg(experiment), world["root"]
    cfg["dataset"].update(
        raw_dir=str(root / "raw"),
        grouping={"mode": "fixed", "size": tg.WINDOW, "step": tg.WINDOW},
    )
    cfg["parser"]["parsed_dir"] = str(root / "parsed")
    cfg["paths"]["processed_dir"] = str(root / "processed")
    cfg["llm"]["cache_dir"] = str(run_dir.parent / f"cache_{run_dir.name}")
    cfg["verify"].update(dry_run=False, max_workers=1)
    mode = cfg["verify"]["mode"]
    cfg["verify"][mode].update(parsed_key=world["parsed_key"], **pilot)
    run_dir.mkdir()
    logger = setup_logging(run_dir)
    try:
        runner.run(cfg, run_dir, logger, transport=Transport(*outcomes), env=ENV)
    finally:
        tg.close_logger(logger)
    return run_dir


@pytest.fixture(scope="module")
def baseline(world, tmp_path_factory) -> Path:
    run_dir = tmp_path_factory.mktemp("base") / "run"
    tg.run_in(run_dir, tg.gate_cfg(world, "validation"))
    return run_dir


@pytest.fixture(scope="module")
def verify(world, tmp_path_factory) -> Path:
    """w72 normal; w74 anomalous citing only its known line; w76 uncertain."""
    outcomes = [
        completion(answer("normal")),
        completion(answer("anomalous", [1])),
        completion(answer("uncertain")),
    ]
    run_dir = tmp_path_factory.mktemp("verify") / "run"
    return run_verifier(world, run_dir, "verify_bgl_pilot", outcomes, expected=dict(tg.VAL_COUNTS))


def replay_cfg(world: dict, baseline: Path, verify: Path, period: str = "validation") -> dict:
    cfg = tg.point_at(tg.compose_cfg("replay_bgl_val"), world["root"])
    cfg["gate_baselines"].update(
        period=period,
        seeds=list(SEEDS),
        source_run=str(world["root"] / "runs" / "src_seed{seed}"),
        parsed_key=world["parsed_key"],
    )
    cfg["cascade_run"].update(
        baseline_run=str(baseline), verify_run=str(verify), expected_judgements=len(NEW_IDS)
    )
    return cfg


def replay_in(run_dir: Path, cfg: dict) -> dict:
    run_dir.mkdir()
    logger = setup_logging(run_dir)
    try:
        cr.run(cfg, run_dir, logger)
    finally:
        tg.close_logger(logger)
    return read_json(run_dir / "metrics.json")


def read_json(path: Path) -> dict:
    def reject(token):
        raise AssertionError(f"{token} is not valid JSON")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_lines(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def copy(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    return target


def edit_parquet(path: Path, column: str, row: int, value) -> None:
    frame = pd.read_parquet(path)
    frame.loc[row, column] = value
    frame.to_parquet(path, index=False)


def forbid(monkeypatch, *names: str) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("reached a step that must not run")

    for name in names:
        monkeypatch.setattr(cr, name, boom)


def copy_sources(world: dict, target: Path) -> str:
    for seed in SEEDS:
        copy(world["root"] / "runs" / f"src_seed{seed}", target / f"src_seed{seed}")
    return str(target / "src_seed{seed}")


@pytest.fixture(scope="module")
def replayed(world, baseline, verify, tmp_path_factory) -> tuple[Path, dict]:
    run_dir = tmp_path_factory.mktemp("replay") / "run"
    return run_dir, replay_in(run_dir, replay_cfg(world, baseline, verify))


# ---- config ----------------------------------------------------------------------------------


def test_s9_7_policy_grid_matches_spec():
    """S9-7 (D-b3bb): K x A in {1,3,5}, all-open, no registry, and the cache-off pair."""
    cascade = tg.compose_cfg("replay_bgl_val")["cascade"]
    assert cascade["rho"] == 0.01 and cascade["main"] == "k3_a3"
    assert cascade["on_missing_gate1"] == "keep_flag"
    policies = cascade["policies"]
    assert list(policies) == POLICY_NAMES
    for name in GRID_NAMES:
        k, a = int(name[1]), int(name[4])
        assert policies[name] == {
            "registry": True, "k": k, "a": a, "u": 3, "cited_only": True, "cache": True
        }  # fmt: skip
    main = policies["k3_a3"]
    assert policies["k3_a3_all_open"] == {**main, "cited_only": False}
    assert policies["k3_a3_no_cache"] == {**main, "cache": False}
    none = {"registry": False, "k": None, "a": None, "u": None, "cited_only": None}
    assert policies["no_registry"] == {**none, "cache": True}
    assert policies["no_registry_no_cache"] == {**none, "cache": False}
    assert cascade["cost_grid"] == CELLS


def test_s9_7_replay_experiment_composes():
    """S9-7: the experiment reads the pilot and baseline runs, with prompt v2 and rho 1%."""
    for seed in (0, 1, 2):
        cfg = tg.compose_cfg("replay_bgl_val", seed)
        source = tg.compose_cfg("deeplog_bgl", seed)
        check_score_from(cfg, source)
        assert cfg["model"] == source["model"] and cfg["threshold"] == source["threshold"]
    assert cfg["cascade_run"] == {
        "verify_run": "2026-12-25_bgl_verify_pilot_seed0",
        "baseline_run": "2026-12-25_bgl_gate_baselines_val_seed012",
        "expected_judgements": 902,
    }
    base = tg.compose_cfg("gate_baselines_bgl_val", 2)
    assert cfg["gate_baselines"] == base["gate_baselines"]
    assert cfg["llm"]["prompt"] == tg.compose_cfg("verify_bgl_pilot")["llm"]["prompt"]


# ---- files -----------------------------------------------------------------------------------


def test_s9_6_run_dir_files_follow_the_format(world, baseline, verify, replayed, tmp_path):
    """S9-6: file names, columns and metric keys of a replay run; a second run is identical."""
    run_dir, metrics = replayed
    tables = {name: pd.read_parquet(run_dir / f"{name}.parquet") for name in TABLES}
    assert list(tables["decisions"].columns) == ["policy", "seed", *DECISION_COLUMNS]
    assert list(tables["registry"].columns) == [
        "policy", "drain_id", "text", "state", "normal", "anomalous", "uncertain",
        "first_seen", "last_seen", "settled_at", "n_verified",
    ]  # fmt: skip
    assert list(tables["windows"].columns) == [
        "group_id", "timestamp", "n_new", "widened_only", "in_train", "keyword",
        "routing_only_seed0", "routing_only_seed1",
    ]  # fmt: skip
    assert list(tables["template_lines"].columns) == ["group_id", "offset", "drain_id", "text"]
    assert list(tables["calls"].columns) == ["policy", "seed", "position", "group_id", "answered"]

    decisions = tables["decisions"]
    order = decisions[["policy", "seed"]].drop_duplicates()
    assert order.values.tolist() == [[p, s] for p in POLICY_NAMES for s in SEEDS]
    assert len(decisions) == len(POLICY_NAMES) * len(SEEDS) * len(VAL_IDS)
    assert tables["windows"]["group_id"].tolist() == VAL_IDS
    lines = tables["template_lines"]
    assert list(zip(lines["group_id"], lines["offset"], strict=True)) == [
        ("w000000072", 1), ("w000000074", 2), ("w000000074", 3), ("w000000076", 0),
    ]  # fmt: skip
    assert lines["text"].isna().tolist() == [True, True, True, False]
    registry = tables["registry"]
    assert not registry["policy"].str.startswith("no_registry").any()
    main = registry[registry["policy"] == "k3_a3"]
    assert main["text"].isna().tolist() == [True, True, False]
    assert main["first_seen"].tolist() == NEW_IDS
    assert main["state"].tolist() == ["PENDING", "NEW", "PENDING"]

    judged = read_lines(run_dir / "judgements.jsonl")
    assert [r["id"] for r in judged] == NEW_IDS
    assert judged[1] == {
        "id": "w000000074", "verdict": "anomalous", "cited": [[0, 1]], "new_lines": [[2], [3]],
        "calls": 1, "prompt_tokens": 100, "completion_tokens": 10,
        "latency_ms": judged[1]["latency_ms"],
    }  # fmt: skip

    assert list(metrics) == [
        "period", "dataset", "seeds", "main", "selection", "gate1", "max_lines", "policies",
        "cost",
    ]  # fmt: skip
    assert (metrics["period"], metrics["dataset"], metrics["main"]) == (
        "validation", "bgl", "k3_a3"
    )  # fmt: skip
    assert metrics["seeds"] == SEEDS and metrics["selection"] == tg.VAL_COUNTS
    assert list(metrics["policies"]) == POLICY_NAMES
    for name in POLICY_NAMES:
        for seed in SEEDS:
            rows = decisions[(decisions["policy"] == name) & (decisions["seed"] == seed)]
            got = metrics["policies"][name][f"seed{seed}"]
            routed = (got["n_registry"], got["n_gate2"], got["n_gate1"])
            assert routed == tuple(
                (rows["route"] == route).sum() for route in ("registry", "gate2", "gate1")
            )
            assert sum(routed) == len(VAL_IDS)
            for key, value in (("cache", "cache"), ("filter", "filter"), ("unverified",) * 2):
                assert got[f"n_{key}"] == (rows["decided_by"] == value).sum()
            assert set(got) == {
                "n_registry", "n_gate2", "n_gate1", "n_cache", "n_filter", "n_unverified",
                "n_shortened", "n_emptied", "n_own_verdict_differs",
            }  # fmt: skip
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    for section in ("[data]", "[gate1]", "[cost]", "[outputs]"):
        assert section in log

    again = tmp_path / "again"
    assert replay_in(again, replay_cfg(world, baseline, verify)) == metrics
    for name, frame in tables.items():
        pd.testing.assert_frame_equal(pd.read_parquet(again / f"{name}.parquet"), frame)


# ---- gate 1 ----------------------------------------------------------------------------------


def test_s9_5_gate1_threshold_reads_only_val_windows_without_new_template(
    world, baseline, verify, replayed, tmp_path
):
    """S9-5 (D-700e): new-template val scores move no threshold; pilot-only windows are unseen."""
    template = copy_sources(world, tmp_path)
    path = tmp_path / "src_seed0" / "scores.parquet"
    scores = pd.read_parquet(path)
    val = scores[scores["split"] == "val"]
    known = val[~val["group_id"].isin(NEW_IDS)]
    assert len(known) == 6 and len(val) == 8  # w74 and w78 are in D_val+ only
    expected = compute_decision(
        known["score_deeplog"], tg.compose_cfg("replay_bgl_val")["threshold"]
    )
    for row in val.index[val["group_id"].isin(NEW_IDS)]:
        scores.loc[row, "score_deeplog"] += 0.5
    scores.to_parquet(path, index=False)

    cfg = replay_cfg(world, baseline, verify)
    cfg["gate_baselines"]["source_run"] = template
    metrics = replay_in(tmp_path / "run", cfg)
    assert metrics["gate1"] == replayed[1]["gate1"]
    got = metrics["gate1"]["seed0"]
    assert (got["threshold"], got["inclusive"]) == (expected.tau, expected.inclusive)

    edit_parquet(path, "score_deeplog", known["score_deeplog"].idxmax(), 2.0)
    with pytest.raises(ValueError, match="gate-1 threshold"):
        replay_in(tmp_path / "run2", cfg)


@pytest.mark.parametrize("key", ["threshold", "inclusive"])
def test_s9_5_threshold_differs_from_baseline_run_raises(
    world, baseline, verify, tmp_path, monkeypatch, key
):
    """S9-5: the last seed's threshold or comparison differing stops before any scoring."""
    changed = copy(baseline, tmp_path / "base")
    metrics = json.loads((changed / "metrics.json").read_text(encoding="utf-8"))  # holds NaN
    entry = metrics["gate1"]["seed1"]
    entry[key] = not entry[key] if key == "inclusive" else float(np.nextafter(entry[key], 2.0))
    (changed / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    forbid(monkeypatch, "get_detector")
    with pytest.raises(ValueError, match="seed 1: gate-1 threshold"):
        replay_in(tmp_path / "run", replay_cfg(world, changed, verify))


def test_s9_5_rho_must_match_threshold_policy(world, baseline, verify, tmp_path, monkeypatch):
    """S9-5: rho is the flag rate of the threshold policy; checked before any data is read."""
    forbid(monkeypatch, "read_windows", "load_content")
    cfg = replay_cfg(world, baseline, verify)
    cfg["cascade"]["rho"] = 0.02
    with pytest.raises(ValueError, match="rho"):
        replay_in(tmp_path / "run", cfg)


def test_s9_5_config_checks_stop_before_data(world, baseline, verify, tmp_path, monkeypatch):
    """S9-5: dirty train, unknown policy names, other period and a dry verify run all stop."""
    forbid(monkeypatch, "read_windows", "load_content")
    dry = copy(verify, tmp_path / "dry")
    metrics = read_json(dry / "metrics.json")
    (dry / "metrics.json").write_text(json.dumps({**metrics, "dry_run": True}), encoding="utf-8")
    cases = [
        (lambda c: c["split"].update(drop_train_anomalies=False), "drop_train_anomalies"),
        (lambda c: c["cascade"].update(main="k9_a9"), "k9_a9"),
        (lambda c: c["cascade"]["cost_grid"].update(registry_cache="k9_a9"), "k9_a9"),
        (lambda c: c["gate_baselines"].update(period="test"), "period"),
        (lambda c: c["cascade_run"].update(verify_run=str(dry)), "dry run"),
    ]
    for i, (change, message) in enumerate(cases):
        cfg = replay_cfg(world, baseline, verify)
        change(cfg)
        with pytest.raises(ValueError, match=message):
            replay_in(tmp_path / f"run{i}", cfg)


@pytest.mark.parametrize("column", ["group_id", "n_new", "routing_only_seed1"])
def test_s9_5_baseline_columns_must_match_recomputed(
    world, baseline, verify, tmp_path, monkeypatch, column
):
    """S9-5: ids, n_new and routing-only of the baseline run are recomputed and compared."""
    changed = copy(baseline, tmp_path / "base")
    path = changed / "predictions.parquet"
    value = pd.read_parquet(path).loc[0, column]
    edit_parquet(path, column, 0, "w999999999" if column == "group_id" else 1 - value)
    forbid(monkeypatch, "get_detector")
    with pytest.raises(ValueError, match=column.removesuffix("_seed1")):
        replay_in(tmp_path / "run", replay_cfg(world, changed, verify))


def test_s9_4_unchanged_windows_keep_baseline_scores(
    world, baseline, verify, tmp_path, monkeypatch
):
    """S9-4: gate 1 reads the baseline's scores; the detector scores changed windows only."""
    changed = copy(baseline, tmp_path / "base")
    path = changed / "predictions.parquet"
    stored = pd.read_parquet(path).set_index("group_id")
    # a last-digit change to one stored score: only a run that reads the file can show it
    marked = float(np.nextafter(stored.loc["w000000070", "score_seed0"], 2.0))
    edit_parquet(path, "score_seed0", 0, marked)

    cfg = replay_cfg(world, changed, verify)
    real_replay, scored, rescored = cr.replay, [], []

    def build(*args, **kwargs):
        detector = get_detector(*args, **kwargs)
        real = detector.score
        detector.score = lambda frame: scored.append(len(frame)) or real(frame)
        return detector

    def probe(windows, judgements, gate1, policy, on_missing):
        result = real_replay(windows, judgements, gate1, policy, on_missing)
        if not rescored:
            before = len(scored)
            deleted = np.zeros(len(windows.keys[0]), dtype=bool)
            deleted[0] = True
            rescored.append((gate1.score(0, deleted), len(scored) - before, windows, deleted))
            del scored[before:]
        return result

    monkeypatch.setattr(cr, "get_detector", build)
    monkeypatch.setattr(cr, "replay", probe)
    replay_in(tmp_path / "run", cfg)
    assert scored == []  # no window of the period lost an event

    decisions = pd.read_parquet(tmp_path / "run" / "decisions.parquet")
    for seed in SEEDS:
        rows = decisions[(decisions["seed"] == seed) & (decisions["route"] == "gate1")]
        assert len(rows)
        expected = stored.loc[rows["group_id"], f"score_seed{seed}"].to_numpy().copy()
        if seed == 0:
            expected[rows["group_id"].to_numpy() == "w000000070"] = marked
        np.testing.assert_array_equal(rows["gate1_score"].to_numpy(), expected)

    # the score function handed to gate 1 is the seed's trained detector
    (score, calls, windows, deleted) = rescored[0]
    source = cfg["gate_baselines"]["source_run"].format(seed=0)
    assert calls == 1
    vocab = Vocab.from_json(world["main"] / "vocab.json")
    detector = get_detector(cfg["model"], vocab.size)
    detector.load_checkpoint(score_from_checkpoint({**cfg, "seed": 0, "score_from": source}))
    frame = pd.DataFrame(
        {
            "group_id": [windows.group_ids[0]],
            "event_ids": [np.asarray(windows.event_ids[0])[~deleted]],
            "timestamp": [windows.timestamps[0]],
        }
    )
    assert score == float(detector.score(frame)[0])


# ---- labels and verdicts ---------------------------------------------------------------------


def test_s9_2_replay_run_reads_no_label_column(
    world, baseline, verify, replayed, tmp_path, monkeypatch
):
    """S9-2: no label column is read, and flipping every processed label changes no output."""
    cfg = replay_cfg(world, baseline, verify)
    processed = copy(world["root"] / "processed", tmp_path / "processed")
    cfg["paths"]["processed_dir"] = str(processed)
    paths = list(processed.glob("*/*.parquet"))
    for path in paths:
        frame = pd.read_parquet(path)
        frame["label"] = 1 - frame["label"]
        frame["line_labels"] = [[1 - int(x) for x in cell] for cell in frame["line_labels"]]
        frame.to_parquet(path, index=False)
    assert paths

    real_read, reads = pd.read_parquet, []

    def spy(path, *args, **kwargs):
        reads.append((Path(path).name, kwargs.get("columns")))
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    metrics = replay_in(tmp_path / "run", cfg)
    monkeypatch.undo()

    assert {"train.parquet", "val.parquet", "predictions.parquet"} <= {n for n, _ in reads}
    for name, columns in reads:
        assert columns and not {"label", "line_labels"} & set(columns), name
    assert metrics == replayed[1]
    for name in TABLES:
        pd.testing.assert_frame_equal(
            pd.read_parquet(tmp_path / "run" / f"{name}.parquet"),
            pd.read_parquet(replayed[0] / f"{name}.parquet"),
        )
    assert (tmp_path / "run" / "judgements.jsonl").read_bytes() == (
        replayed[0] / "judgements.jsonl"
    ).read_bytes()


def test_s9_2_verdict_ids_must_match_new_template_windows(
    world, baseline, verify, tmp_path, monkeypatch
):
    """S9-2: missing verdicts, another count or another N(S) stop before any scoring."""
    forbid(monkeypatch, "get_detector")

    short = copy(verify, tmp_path / "short")
    write_lines(short / "verdicts.jsonl", read_lines(short / "verdicts.jsonl")[:-1])
    other = copy(verify, tmp_path / "other")
    rows = read_lines(other / "windows.jsonl")
    rows[1]["new_templates"] = rows[1]["new_templates"][:1]
    write_lines(other / "windows.jsonl", rows)

    cases = [
        (short, len(NEW_IDS), "verdict ids"),
        (short, len(NEW_IDS) - 1, "verdict ids"),
        (verify, len(NEW_IDS) + 1, "expected_judgements"),
        (other, len(NEW_IDS), "windows.jsonl"),
    ]
    for i, (verify_run, expected, message) in enumerate(cases):
        cfg = replay_cfg(world, baseline, verify_run)
        cfg["cascade_run"]["expected_judgements"] = expected
        with pytest.raises(ValueError, match=message):
            replay_in(tmp_path / f"run{i}", cfg)


# ---- registry and cost -----------------------------------------------------------------------


def test_s9_1_registry_is_equal_across_seeds(world, baseline, verify, tmp_path, monkeypatch):
    """S9-1: one registry per policy is written; seeds that disagree stop the run."""
    real_replay, seen = cr.replay, []

    def drifting(windows, judgements, gate1, policy, on_missing):
        result = real_replay(windows, judgements, gate1, policy, on_missing)
        if policy.registry is not None:
            if gate1 not in seen:
                seen.append(gate1)
            if gate1 is not seen[0]:
                next(iter(result.registry.rows.values())).normal += 1
        return result

    monkeypatch.setattr(cr, "replay", drifting)
    with pytest.raises(ValueError, match="registry differs between seeds"):
        replay_in(tmp_path / "run", replay_cfg(world, baseline, verify))
    assert not (tmp_path / "run" / "registry.parquet").exists()


def test_s9_6_metrics_hold_cost_with_and_without_registry_and_cache(
    world, baseline, verify, tmp_path, monkeypatch
):
    """S9-6: each cell is the cost of its own policy; lines of answered windows only."""
    changed = copy(verify, tmp_path / "verify")
    records = read_lines(changed / "verdicts.jsonl")
    for record in records:
        record["latency_ms"] = float("nan")
    write_lines(changed / "verdicts.jsonl", records)
    real_replay = cr.replay

    def dropping(windows, judgements, gate1, policy, on_missing):
        result = real_replay(windows, judgements, gate1, policy, on_missing)
        if policy == CascadePolicy(None, False):
            result = dataclasses.replace(result, judged=result.judged[:-1])
        return result

    monkeypatch.setattr(cr, "replay", dropping)
    metrics = replay_in(tmp_path / "run", replay_cfg(world, baseline, changed))
    calls = pd.read_parquet(tmp_path / "run" / "calls.parquet")
    n_lines = tg.WINDOW * len(VAL_IDS)
    assert set(metrics["cost"]) == {*CELLS, "llm_only", "no_counter"}
    for cell, policy in CELLS.items():
        assert list(metrics["cost"][cell]) == ["seed0", "seed1"]
        for seed in SEEDS:
            cost = metrics["cost"][cell][f"seed{seed}"]
            rows = calls[(calls["policy"] == policy) & (calls["seed"] == seed)]
            answered = 2 if policy == "no_registry_no_cache" else 3
            assert cost["answered"] == rows["answered"].sum() == answered
            assert cost["calls"] == len(rows) == answered + cost["unanswered"]
            assert cost["prompt_tokens"] == 100 * answered
            assert cost["prompt_tokens_per_verified_line"] == 100 / tg.WINDOW
            assert cost["prompt_tokens_per_period_line"] == 100 * answered / n_lines
            assert cost["calls_per_1000_windows"] == len(rows) * 1000 / len(VAL_IDS)
            assert cost["latency_ms_median"] is None and cost["latency_ms_p95"] is None
    assert calls["position"].tolist() == [VAL_IDS.index(g) for g in calls["group_id"]]


def test_s9_6_llm_only_counts_one_call_per_window(world, verify, replayed, tmp_path):
    """S9-6: without a verdict per window LLM-only is a count; with one it is a policy."""
    assert replayed[1]["cost"]["llm_only"] == {
        "calls": len(VAL_IDS), "tokens": None, "available": False
    }  # fmt: skip
    assert "llm_only" not in replayed[1]["policies"]

    base = tmp_path / "base"
    tg.run_in(base, tg.gate_cfg(world, "test"))
    n = tg.N_WINDOWS // 5  # test windows
    every = run_verifier(
        world,
        tmp_path / "verify",
        "verify_bgl_test",
        [completion(answer("anomalous", [1]))] + [completion(answer("normal"))] * (n - 1),
        expected=dict(tg.TEST_COUNTS),
        expected_total=n,
    )
    cfg = replay_cfg(world, base, every, period="test")
    cfg["cascade_run"]["expected_judgements"] = n
    metrics = replay_in(tmp_path / "run", cfg)
    assert metrics["cost"]["llm_only"] == {
        "calls": n,
        "tokens": {"prompt_tokens": 100 * n, "completion_tokens": 10 * n},
        "available": True,
    }
    records = read_lines(every / "verdicts.jsonl")
    expected_pred = [int(r["verdict"] != "normal") for r in records]
    assert 0 < sum(expected_pred) < n  # both outcomes occur
    decisions = pd.read_parquet(tmp_path / "run" / "decisions.parquet")
    calls = pd.read_parquet(tmp_path / "run" / "calls.parquet")
    for seed in SEEDS:
        rows = decisions[(decisions["policy"] == "llm_only") & (decisions["seed"] == seed)]
        assert rows["pred"].tolist() == expected_pred
        assert (rows["judged_by"] == rows["group_id"]).all()
        assert (rows["decided_by"] == "llm").all()
        called = calls[(calls["policy"] == "llm_only") & (calls["seed"] == seed)]
        assert called["position"].tolist() == list(range(n)) and called["answered"].all()
        assert metrics["policies"]["llm_only"][f"seed{seed}"]["n_gate2"] == n
    # windows with an empty N(S) are verified too, so the ids are not those of the N(S) set
    assert len(read_lines(tmp_path / "run" / "judgements.jsonl")) == n


def test_s9_6_reports_verdicts_that_updated_no_counter(replayed):
    """S9-6: w74 is anomalous but cites a known line only, so no counter rose (D-b2fe)."""
    assert replayed[1]["cost"]["no_counter"] == {"no_cited_open_template": 1}
