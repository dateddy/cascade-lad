"""S9-8: the evaluation of three replicates on the test split, with hand values.

The windows, labels and policies are those of test_cascade_eval (15 windows, 7 anomalous, 8
normal). Replicate s holds detector seed s and LLM run s + 1; only its verdicts may differ. LLM-only
is in the replay of run 1 alone. k3_a3 scores tp 4, fp 6, fn 3, tn 2 in every replicate, unless a
test changes a window.
"""

import json
import logging
import shutil

import numpy as np
import pandas as pd
import pytest
from test_cascade_eval import (
    A1,
    DAYS,
    IDS,
    KEYS,
    LABELS,
    MAIN,
    NO_REGISTRY,
    SEEDS,
    VERDICTS,
    build,
    counts,
    llm,
    lost,
)
from test_llm_pilot import compose_cfg

from cascadelad.data.prepare import processed_key
from cascadelad.evaluation import cascade_eval
from cascadelad.evaluation.metrics import paired_bootstrap_diff
from cascadelad.utils.run import setup_logging

NAMES = [f"replay{s}" for s in SEEDS]
LLM_ONLY_PRED = [int(i in ("w1", "w3", "w9", "w12")) for i in IDS]  # tp 4, fp 0, fn 3, tn 8
LLM_ONLY = {
    i: llm("gate2", "anomalous" if p else "normal") for i, p in zip(IDS, LLM_ONLY_PRED, strict=True)
}
UNSEEN = [int(i in ("w0", "w1")) for i in IDS]  # tp 1, fp 1
DETECTOR = {s: [int(i == f"w{8 + s}") for i in IDS] for s in SEEDS}  # w8, w9, w10
BAD_K = {"delta_c": 0.34, "delta_r": 0.03, "k": 1, "delta_4": 0.05}
COST_KEYS = ("registry_cache", "no_registry_cache")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def edit_json(path, change):
    path.write_text(json.dumps(change(read_json(path))), encoding="utf-8")


def cost(seed, calls):
    cells = {
        name: {
            f"seed{seed}": {"calls": calls, "prompt_tokens": 10 * calls, "tokens_complete": True}
        }
        for name in COST_KEYS
    }
    available = seed == 0
    tokens = {"prompt_tokens": 1500, "completion_tokens": 30} if available else None
    return {
        **cells,
        "llm_only": {"calls": 15, "tokens": tokens, "available": available},
        "no_counter": {"format_error": seed},
    }


def build_replicates(root, changes=None, verdicts=None):
    """One replay dir per seed, the stored baselines and test.parquet.

    `changes` maps seed -> {window: row of k3_a3}; `verdicts` maps seed -> {window: verdict}.
    """
    changes, verdicts = changes or {}, verdicts or {}
    runs = root / "runs"
    for seed in SEEDS:
        policies = {"k3_a3": {**MAIN, **changes.get(seed, {})}, "k3_a1": A1,
                    "no_registry": NO_REGISTRY}  # fmt: skip
        if seed == 0:
            policies["llm_only"] = LLM_ONLY
        build(root, policies=policies)
        target = runs / NAMES[seed]
        shutil.rmtree(target, ignore_errors=True)
        shutil.move(runs / "replay", target)
        for name in ("decisions", "calls"):
            frame = pd.read_parquet(target / f"{name}.parquet")
            frame[frame["seed"] == seed].to_parquet(target / f"{name}.parquet", index=False)
        windows = pd.read_parquet(target / "windows.parquet")
        drop = [f"routing_only_seed{s}" for s in SEEDS if s != seed]
        windows.drop(columns=drop).to_parquet(target / "windows.parquet", index=False)
        registry = pd.read_parquet(target / "registry.parquet")
        registry[registry["policy"] != "llm_only"].to_parquet(
            target / "registry.parquet", index=False
        )
        rows = [json.loads(r) for r in (target / "judgements.jsonl").read_text().splitlines()]
        known = {r["id"] for r in rows}
        rows += [{**rows[0], "id": i, "verdict": "normal"} for i in IDS if i not in known]
        for row in rows:
            row["verdict"] = verdicts.get(seed, {}).get(row["id"], row["verdict"])
        (target / "judgements.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        main_calls = sum(r["decided_by"] == "llm" for r in policies["k3_a3"].values())

        def metrics_of(m, seed=seed, policies=policies, main_calls=main_calls):
            m.update(period="test", seeds=[seed], cost=cost(seed, main_calls))
            m["policies"] = {n: {f"seed{seed}": m["policies"][n][f"seed{seed}"]} for n in policies}
            return m if seed == 0 else {**m, "llm_run_index": seed + 1, "repeat_run": "r"}

        edit_json(target / "metrics.json", metrics_of)
        source = runs / f"source_seed{seed}"
        source.mkdir(exist_ok=True)
        pd.DataFrame(
            {
                "split": ["val"] + ["test"] * len(IDS),
                "group_id": ["v0", *IDS],
                "label": [0, *LABELS],
                "pred_unseen_sequence": [1, *UNSEEN],
            }
        ).to_parquet(source / "scores.parquet", index=False)
    (runs / "baseline").mkdir(exist_ok=True)
    pd.DataFrame(
        {"group_id": IDS, **{f"detector_only_seed{s}": DETECTOR[s] for s in SEEDS}}
    ).to_parquet(runs / "baseline" / "predictions.parquet", index=False)
    processed = root / "processed" / "key"
    (processed / "val.parquet").replace(processed / "test.parquet")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """run(**build kwargs) builds the inputs, evaluates, returns (metrics, details)."""
    monkeypatch.setattr(cascade_eval, "processed_key", lambda cfg: "key")
    cfg = compose_cfg("evaluate_replay_bgl_test")
    runs = tmp_path / "runs"
    cfg["paths"].update(runs_dir=str(runs), processed_dir=str(tmp_path / "processed"))
    cfg["cascade_eval"].update(
        replay_runs=list(NAMES), baseline_run="baseline", source_run=str(runs / "source_seed{seed}")
    )
    cfg["evaluation"]["bootstrap"]["n_resamples"] = 40
    run_dir = tmp_path / "out"
    run_dir.mkdir()
    logger = setup_logging(run_dir)

    def run(prepare=True, **kwargs):
        if prepare:
            build_replicates(tmp_path, **kwargs)
        cascade_eval.run(cfg, run_dir, logger)
        return read_json(run_dir / "metrics.json"), read_json(run_dir / "details.json")

    run.cfg, run.runs = cfg, runs
    run.log = lambda: (run_dir / "run.log").read_text(encoding="utf-8")
    yield run
    for handler in list(logging.getLogger("cascadelad").handlers):
        handler.close()
        logging.getLogger("cascadelad").removeHandler(handler)
    logging.getLogger("cascadelad").propagate = True


# ---- merging ---------------------------------------------------------------------------------


def test_s9_8_three_replays_merge_by_seed(setup):
    # replicate 1 clears w10 (a false positive), replicate 2 loses w1 (a true positive)
    metrics, details = setup(
        changes={1: {"w10": llm("gate1", "normal")}, 2: {"w1": llm("gate2", "normal")}}
    )
    rows = details["systems"]["k3_a3"]
    assert [counts(rows[f"seed{s}"]["detection"]) for s in SEEDS] == [
        {"tp": 4, "fp": 6, "fn": 3, "tn": 2},
        {"tp": 4, "fp": 5, "fn": 3, "tn": 3},
        {"tp": 3, "fp": 6, "fn": 4, "tn": 2},
    ]
    mean = metrics["test"]["systems"]["k3_a3"]["detection"]
    assert (mean["tp"], mean["fp"]) == (pytest.approx(11 / 3), pytest.approx(17 / 3))
    assert list(details["registry"]["k3_a3"]) == ["seed0", "seed1", "seed2"]
    assert metrics["test"]["registry"]["mean_states"]["FLAGGED"] == 3
    assert "llm_only" not in details["registry"]
    assert "| k3_a3 seed 2 |" in setup.log()
    assert metrics["inputs"]["replay_runs"] == NAMES


def test_s9_8_llm_only_is_scored_from_run_one_only(setup):
    metrics, details = setup()
    rows = details["systems"]["llm_only"]
    assert [counts(rows[f"seed{s}"]["detection"]) for s in SEEDS] == [
        {"tp": 4, "fp": 0, "fn": 3, "tn": 8}
    ] * 3
    # seed 1's routing-only also flags w8 (normal): one more false positive cleared
    assert [lost(rows[f"seed{s}"]["flagged"])[1] for s in SEEDS] == [7, 8, 7]
    assert set(metrics["test"]["paired_f1"]["vs_llm_only"]) == {"diff", "seed0", "seed1", "seed2"}


def test_s9_8_extra_baselines_are_scored_and_paired(setup):
    metrics, details = setup()
    systems = details["systems"]
    assert counts(systems["always_anomaly"]["seed0"]["detection"]) == {
        "tp": 7, "fp": 8, "fn": 0, "tn": 0}  # fmt: skip
    assert counts(systems["unseen_sequence"]["seed2"]["detection"]) == {
        "tp": 1, "fp": 1, "fn": 6, "tn": 7}  # fmt: skip
    # only seed 1 of detector-only flags an anomalous window (w9)
    assert [systems["detector_only"][f"seed{s}"]["detection"]["tp"] for s in SEEDS] == [0, 1, 0]
    boot = setup.cfg["evaluation"]["bootstrap"]
    days = np.array([f"2005-06-0{d}" for d in DAYS], dtype="datetime64[D]")
    main = [MAIN[i]["pred"] for i in IDS]
    for name, pred in (("detector_only", DETECTOR[1]), ("unseen_sequence", UNSEEN)):
        expected = paired_bootstrap_diff(
            LABELS,
            main,
            pred,
            "f1",
            boot["n_resamples"],
            boot["seed"],
            boot["ci_level"],
            None,
            days,
        )
        got = metrics["test"]["paired_f1"][f"vs_{name}"]["seed1"]
        assert (got["diff"], got["ci_low"], got["ci_high"]) == pytest.approx(expected)


def test_s9_8_cost_merges_replicates(setup):
    changes = {1: {"w10": {**MAIN["w8"]}}}  # replicate 1 needs one call less
    metrics, _ = setup(changes=changes)
    calls = metrics["cost"]["registry_cache"]
    assert {seed: cell["calls"] for seed, cell in calls.items()} == {
        "seed0": 7, "seed1": 6, "seed2": 7}  # fmt: skip
    assert metrics["cost"]["llm_only"]["tokens"]["prompt_tokens"] == 1500
    assert metrics["cost"]["no_counter"] == {f"seed{s}": {"format_error": s} for s in SEEDS}


# ---- judging ---------------------------------------------------------------------------------


def test_s9_8_hypotheses_use_flagged_and_new_template_views(setup):
    metrics, details = setup()
    result = metrics["test"]
    h1 = result["hypotheses"]["H1"]["parts"]
    rows = [details["systems"]["k3_a3"][f"seed{s}"] for s in SEEDS]
    # routing-only flags 7 normal windows (8 with w8 for seed 1); k3_a3 clears w0 (and w8)
    assert h1["spec_flag"]["value"] == pytest.approx((1 / 7 + 2 / 8 + 1 / 7) / 3)
    # of its 6 anomalous windows k3_a3 loses w5 and w6
    assert h1["recall_lost"]["value"] == pytest.approx(2 / 6)
    assert rows[0]["flagged"]["n_normal"] == 7
    assert h1["f1_vs_keyword"]["value"] == pytest.approx(8 / 17 - 6 / 10)
    assert result["hypotheses"]["H1"]["passed"] is False

    h2 = result["hypotheses"]["H2"]["parts"]
    assert h2["f1_vs_llm_only"]["value"] == pytest.approx(8 / 17)  # tp 4, fp 6, fn 3
    assert h2["f1_vs_llm_only"]["threshold"] == pytest.approx(8 / 11)  # tp 4, fp 0, fn 3
    assert h2["calls_ratio"]["value"] == pytest.approx(15 / 7)
    assert h2["prompt_tokens_ratio"]["value"] == pytest.approx(1500 / 70)
    assert (h2["calls_ratio"]["passed"], h2["prompt_tokens_ratio"]["passed"]) == (False, True)

    # new-template windows only: k3_a1 also clears w7, so A = 3 is 1/6 below A = 1
    h4 = result["hypotheses"]["H4"]
    assert h4["parts"]["j_gain"]["value"] == pytest.approx(-1 / 6)
    assert h4["passed"] is False
    bar = result["minimum_bar"]
    assert list(bar["parts"]) == setup.cfg["cascade_eval"]["minimum_bar"]
    assert bar["parts"]["always_anomaly"]["value"] == pytest.approx(8 / 17 - 14 / 22)
    assert bar["passed"] is False
    for table in ("hypotheses:", "minimum bar (F1 of the main policy minus):"):
        assert table in setup.log()


def test_s9_8_summary_keys_for_the_run_index(setup):
    metrics, _ = setup()
    test = metrics["test"]
    assert (test["fp"], test["fn"]) == (6, 3)
    assert (test["precision"], test["recall"]) == (pytest.approx(4 / 10), pytest.approx(4 / 7))
    assert test["f1"] == pytest.approx(8 / 17)
    assert metrics["period"] == "test" and "validation" not in metrics


def test_s9_8_agreement_covers_new_template_windows(setup):
    """w1 changes its label in run 2, w2 only its verdict in run 3; w9 has no new template."""
    metrics, _ = setup(
        verdicts={1: {"w1": "normal"}, 2: {"w2": "anomalous", "w9": "normal"}},
    )
    agreement = metrics["test"]["agreement"]
    assert agreement["n_windows"] == len(KEYS) == 11
    assert (agreement["same_verdict"]["count"], agreement["same_label"]["count"]) == (9, 10)
    assert VERDICTS["w1"] == "anomalous" and VERDICTS["w2"] == "uncertain"


# ---- checks before labels --------------------------------------------------------------------


@pytest.fixture
def label_reads(monkeypatch):
    real_read, reads = pd.read_parquet, []

    def spy(source, *args, **kwargs):
        reads.append((str(source), kwargs.get("columns")))
        return real_read(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)

    def found():
        return [
            source
            for source, columns in reads
            if source.endswith(("test.parquet", "val.parquet"))
            or {"label", "line_labels"} & set(columns or ())
        ]

    found.clear = reads.clear
    return found


def test_s9_8_replicate_with_wrong_llm_run_raises(setup, tmp_path, label_reads):
    build_replicates(tmp_path)
    path = setup.runs / "replay1" / "metrics.json"
    original = path.read_text()
    for change, message in (
        (lambda m: {**m, "llm_run_index": 3}, "used LLM run 3, not 2"),
        (lambda m: {k: v for k, v in m.items() if k != "llm_run_index"}, "used LLM run 1, not 2"),
        (lambda m: {**m, "seeds": [0]}, "seeds"),
        (lambda m: {**m, "main": "k3_a1"}, "main"),
    ):
        edit_json(path, change)
        with pytest.raises(ValueError, match=message):
            setup(prepare=False)
        path.write_text(original)
    setup.cfg["cascade_eval"]["replay_runs"] = [NAMES[1], NAMES[0], NAMES[2]]
    with pytest.raises(ValueError, match="seeds"):
        setup(prepare=False)
    assert label_reads() == []


def test_s9_8_replays_with_different_windows_raise(setup, tmp_path, label_reads):
    for name, column, value in (
        ("windows", "keyword", 1),
        ("windows", "in_train", True),
        ("template_lines", "drain_id", "99"),
    ):
        build_replicates(tmp_path)
        path = setup.runs / "replay2" / f"{name}.parquet"
        frame = pd.read_parquet(path)
        label_reads.clear()
        frame.loc[0, column] = value
        frame.to_parquet(path, index=False)
        with pytest.raises(ValueError, match="other windows or new templates"):
            setup(prepare=False)
        assert label_reads() == []


def test_s9_8_cost_is_checked_before_labels(setup, tmp_path, label_reads):
    """H2 cannot be judged on a cost that counts other calls or lacks tokens."""
    build_replicates(tmp_path)

    def incomplete(m):
        m["cost"]["registry_cache"][f"seed{m['seeds'][0]}"]["tokens_complete"] = False
        return m

    for name, change, message in (
        ("replay2", lambda m: {**m, "cost": cost(2, 99)}, "does not count the calls"),
        ("replay1", incomplete, "lacks the tokens"),
        (
            "replay0",
            lambda m: {**m, "cost": {**cost(0, 7), "llm_only": cost(1, 7)["llm_only"]}},
            "no tokens",
        ),
    ):
        path = setup.runs / name / "metrics.json"
        original = path.read_text()
        edit_json(path, change)
        label_reads.clear()
        with pytest.raises(ValueError, match=message):
            setup(prepare=False)
        assert label_reads() == []
        path.write_text(original)


def test_s9_8_misaligned_baseline_raises_before_labels(setup, tmp_path, label_reads):
    for file, message in (
        ("baseline/predictions.parquet", "window ids differ"),
        ("source_seed1/scores.parquet", "window ids differ"),
    ):
        build_replicates(tmp_path)
        path = setup.runs / file
        pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
        label_reads.clear()
        with pytest.raises(ValueError, match=message):
            setup(prepare=False)
        assert label_reads() == []


def test_s9_8_test_labels_read_once_after_all_checks(setup, tmp_path, label_reads):
    build_replicates(tmp_path)
    label_reads.clear()
    setup(prepare=False)
    reads = label_reads()
    assert len(reads) == 1 and reads[0].endswith("test.parquet")


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("cascade_eval", "replay_runs", NAMES[:2], "one run for each seed"),
        ("cascade_eval", "replay_runs", [NAMES[0]] * 3, "one run for each seed"),
        ("cascade_eval", "replay_runs", "???", "one run for each seed"),
        ("cascade_eval", "hypotheses", None, "hypotheses"),
        ("cascade_eval", "hypotheses", BAD_K, "k must be"),
        ("cascade_eval", "minimum_bar", ["pca"], "paired_against"),
        ("cascade_eval", "paired_against", ["routing_only"], "keyword"),
        ("split", "drop_val_anomalies", False, r"invariant 5\(b\)"),
        ("gate_baselines", "period", "validation", r"invariant 5\(c\)"),
        ("gate_baselines", "ci_unit", "block", "ci_unit"),
    ],
)  # fmt: skip
def test_s9_8_test_period_needs_one_replay_per_seed_and_thresholds(
    setup, tmp_path, label_reads, section, key, value, message
):
    setup.cfg[section][key] = value
    with pytest.raises(ValueError, match=message):
        setup(prepare=False)
    assert label_reads() == []


# ---- config ----------------------------------------------------------------------------------


def test_s9_8_thresholds_in_config_equal_the_decision():
    """D-7c42, as recorded in notes/decisions.md before any test label met a verdict."""
    assert compose_cfg("evaluate_replay_bgl_test")["cascade_eval"]["hypotheses"] == {
        "delta_c": 0.34, "delta_r": 0.03, "k": 10, "delta_4": 0.05}  # fmt: skip


def test_s9_8_evaluate_test_experiment_composes(tmp_path):
    cfg, val = (compose_cfg(f"evaluate_replay_bgl_{p}") for p in ("test", "val"))
    assert cfg["gate_baselines"] == {**val["gate_baselines"], "period": "test"}
    assert cfg["evaluation"] == val["evaluation"]
    ce = cfg["cascade_eval"]
    assert ce["replay_runs"] == "???"
    assert ce["baseline_run"] == "2026-12-25_bgl_gate_baselines_test_seed012"
    # spec 4.6: routing-only, the keyword rule, the trivial baselines and detector-only
    assert set(ce["minimum_bar"]) == {
        "routing_only", "keyword", "detector_only", "always_anomaly", "unseen_sequence"
    }  # fmt: skip
    assert {*ce["minimum_bar"], "no_registry", "llm_only"} == set(ce["paired_against"])
    for key in ("top_groups", "hit_k", "confirmation_pair"):
        assert ce[key] == val["cascade_eval"][key]
    # the label file is the test split the detectors were run on
    (tmp_path / "BGL.log").write_text("- 1 2005.06.03 n t n RAS KERNEL INFO x\n", encoding="utf-8")

    def key(experiment):
        composed = compose_cfg(experiment)
        composed["dataset"]["raw_dir"] = str(tmp_path)
        return processed_key(composed)

    assert key("evaluate_replay_bgl_test") == key("deeplog_bgl") != key("evaluate_replay_bgl_val")


# ---- one LLM run for every seed (D-2dfb) -----------------------------------------------------


def share_run_one(setup, root):
    """Every replay replays LLM run 1, as E-eb2f, E-8241 and E-177c do."""
    build_replicates(root)
    setup.cfg["cascade_eval"]["one_llm_run"] = True
    first = setup.runs / NAMES[0]
    llm_only = pd.read_parquet(first / "decisions.parquet").query("policy == 'llm_only'")
    calls = pd.read_parquet(first / "calls.parquet").query("policy == 'llm_only'")
    for seed in SEEDS[1:]:
        replay = setup.runs / NAMES[seed]
        shutil.copy(first / "judgements.jsonl", replay / "judgements.jsonl")
        for name, rows in (("decisions", llm_only), ("calls", calls)):
            own = pd.read_parquet(replay / f"{name}.parquet")
            rows = pd.concat([own, rows.assign(seed=seed)], ignore_index=True)
            rows.to_parquet(replay / f"{name}.parquet", index=False)

        def metrics_of(m, seed=seed):
            m["policies"]["llm_only"] = {f"seed{seed}": m["policies"]["k3_a3"][f"seed{seed}"]}
            m["cost"]["llm_only"] = read_json(first / "metrics.json")["cost"]["llm_only"]
            return {k: v for k, v in m.items() if k not in ("llm_run_index", "repeat_run")}

        edit_json(replay / "metrics.json", metrics_of)


def test_one_llm_run_accepts_three_replays_of_run_one(setup, tmp_path):
    expected, _ = setup()
    share_run_one(setup, tmp_path)
    metrics, details = setup(prepare=False)
    test = metrics["test"]
    assert "agreement" not in test and "agreement" not in details
    assert metrics["inputs"]["one_llm_run"] is True
    # the fixture's replicates have equal decisions, so only the agreement may differ
    for key in ("systems", "paired_f1", "paired_j", "hypotheses", "minimum_bar"):
        assert test[key] == expected["test"][key]


def test_one_llm_run_refuses_other_replays_before_labels(setup, tmp_path, label_reads):
    share_run_one(setup, tmp_path)
    replay = setup.runs / NAMES[1]

    def refused(message):
        label_reads.clear()
        with pytest.raises(ValueError, match=message):
            setup(prepare=False)
        assert label_reads() == []

    original = (replay / "metrics.json").read_text()
    edit_json(replay / "metrics.json", lambda m: {**m, "llm_run_index": 2})
    refused("used LLM run 2, not 1")
    (replay / "metrics.json").write_text(original)

    original = (replay / "judgements.jsonl").read_text()
    rows = [json.loads(line) for line in original.splitlines()]
    rows[-1]["verdict"] = "uncertain"
    (replay / "judgements.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    refused("other verdicts")
    (replay / "judgements.jsonl").write_text(original)

    frame = pd.read_parquet(replay / "decisions.parquet")
    last = frame.index[frame["policy"] == "llm_only"][-1]
    frame.loc[last, "pred"] = 1 - frame.loc[last, "pred"]
    frame.to_parquet(replay / "decisions.parquet", index=False)
    refused("another llm_only")


def test_cost_of_every_policy_and_seed(setup, tmp_path):
    metrics, _ = setup(changes={1: {"w10": {**MAIN["w8"]}}})  # one call less in seed 1
    costs = metrics["cost"]["policies"]
    assert costs["k3_a3"] == {
        "seed0": {"calls": 7, "prompt_tokens": 70},
        "seed1": {"calls": 6, "prompt_tokens": 60},
        "seed2": {"calls": 7, "prompt_tokens": 70},
    }
    assert set(costs) == {"k3_a3", "k3_a1", "no_registry", "llm_only"}
    path = setup.runs / NAMES[2] / "judgements.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps({**r, "prompt_tokens": None}) + "\n" for r in rows))
    metrics, _ = setup(prepare=False)
    assert metrics["cost"]["policies"]["k3_a3"]["seed2"] == {"calls": 7, "prompt_tokens": None}
