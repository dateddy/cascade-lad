"""S9: the real chain on a small synthetic BGL log, with a fake LLM.

verifiers.runner (pilot mode) -> gate_baselines -> cascade_run -> cascade_eval. Every file one step
reads was written by the step before it. The fake LLM answers from the request alone.

The validation period (D_val+) is the fifteen windows v0-v14, four lines each. N is the repeated
new template; X and Y are two other new ones; B widens the known SESSION template. K, L, M are
known lines. y is the window label.

  v    lines      y  new
  v0   K N K K    0  N
  v1   K K K K    0  -
  v2   L N K K    1  N     another n(S)
  v3   K N K K    0  N     the same n(S) as v0
  v4   K X Y K    1  X, Y
  v5   M N K K    0  N     third distinct n(S) of N
  v6   K B K K    1  widened only
  v7   K N M K    0  N
  v8   L M K K    1  -
  v9   L N L K    1  N
  v10  K K K K    0  -
  v11  K Y L K    0  Y
  v12  K N N M    1  N
  v13  M K K K    0  -
  v14  K X K K    0  X
"""

import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
import test_gate_baselines as tg
from omegaconf import OmegaConf
from test_cascade_run import TABLES, read_json, read_lines, replay_cfg, replay_in
from test_llm_runner import ENV, answer, completion

from cascadelad.data.prepare import SPLITS, load_split, prepare, processed_key
from cascadelad.data.vocab import Vocab
from cascadelad.evaluation import cascade_eval
from cascadelad.methods.pipeline import run_pipeline
from cascadelad.utils.run import setup_logging
from cascadelad.utils.seed import set_seed
from cascadelad.verifiers import runner

SEEDS = tg.SEEDS
TIMEOUT = 10.0
N_WINDOWS = 150  # chronological 70/10/20: windows 0-104 train, 105-119 val, 120-149 test
FIRST_VAL = 105

K = "link card status check passed"
L = "memory scrub cycle finished cleanly"
M = "fan speed reading nominal"
SESSION = "session opened for user alpha"  # train only
N = "fan failure"
X = "power rail voltage is now out of range"
Y = "torus receiver warning raised"
B = "session opened for user beta"  # widens SESSION
NEW_LINES = frozenset({N, X, Y, B})

VAL = [
    [K, N, K, K],
    [K, K, K, K],
    [L, N, K, K],
    [K, N, K, K],
    [K, X, Y, K],
    [M, N, K, K],
    [K, B, K, K],
    [K, N, M, K],
    [L, M, K, K],
    [L, N, L, K],
    [K, K, K, K],
    [K, Y, L, K],
    [K, N, N, M],
    [M, K, K, K],
    [K, X, K, K],
]
ANOMALOUS = {2, 4, 6, 8, 9, 12}  # val positions
NEW = [0, 2, 3, 4, 5, 6, 7, 9, 11, 12, 14]  # val positions with a non-empty N(S)
COUNTS = {"n_windows": 11, "new_id": 10, "widened_only": 1}
NEW_ANOMALOUS, NEW_NORMAL = 5, 6  # v2 v4 v6 v9 v12; v0 v3 v5 v7 v11 v14
CELLS = ("registry_cache", "registry_no_cache", "no_registry_cache", "no_registry_no_cache")

Judge = Callable[[list[str]], str]


def wid(v: int) -> str:
    return f"w{FIRST_VAL + v:09d}"


NEW_IDS = [wid(v) for v in NEW]
# N stays open until its third distinct n(S) at v5; the later windows with N are these.
AFTER_N_SETTLED = [wid(v) for v in (7, 9, 12)]


# ---- the fake LLM ----------------------------------------------------------------------------


def prompt_lines(messages: list[dict]) -> list[str]:
    """Contents of the numbered lines of the window in a request, in prompt order."""
    block = messages[1]["content"].split("<log>\n")[1].split("\n</log>")[0]
    found = [re.fullmatch(r"(\d+): (.*?)(?: \[×\d+\])?", line) for line in block.split("\n")]
    assert [int(m.group(1)) for m in found] == list(range(1, len(found) + 1))
    return [m.group(2) for m in found]


def cite_new(lines: list[str]) -> list[int]:
    return [i for i, content in enumerate(lines, start=1) if content in NEW_LINES]


def always_anomalous(lines: list[str]) -> str:
    return answer("anomalous", cite_new(lines))


def always_normal(lines: list[str]) -> str:
    return answer("normal")


def always_uncertain(lines: list[str]) -> str:
    return answer("uncertain")


def always_malformed(lines: list[str]) -> str:
    return "not json"


def mixed(lines: list[str]) -> str:
    """All three verdicts, chosen by what the window holds."""
    if B in lines:
        return answer("uncertain")
    if X in lines or L in lines:
        return answer("anomalous", cite_new(lines))
    if M in lines:
        return answer("uncertain")
    return answer("normal")


class FakeLLM:
    """Answers from the request content; keeps the window texts in the order calls returned."""

    def __init__(self, judge: Judge) -> None:
        self.judge = judge
        self.finished: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, base_url: str, body: dict, api_key: str, timeout_s: float) -> dict:
        text = body["messages"][1]["content"]
        reply = completion(self.judge(prompt_lines(body["messages"])))
        with self._lock:
            self.finished.append(text)
        return reply


class OrderedLLM(FakeLLM):
    """A call returns only after every call before it in `order` has returned."""

    def __init__(self, judge: Judge, order: list[str]) -> None:
        super().__init__(judge)
        self.order = order
        self._turn = threading.Condition()

    def __call__(self, base_url: str, body: dict, api_key: str, timeout_s: float) -> dict:
        rank = self.order.index(body["messages"][1]["content"])
        with self._turn:
            assert self._turn.wait_for(lambda: len(self.finished) == rank, TIMEOUT), rank
            reply = super().__call__(base_url, body, api_key, timeout_s)
            self._turn.notify_all()
        return reply


def no_call(*args) -> dict:
    raise AssertionError("the transport was called although every answer is cached")


# ---- the chain -------------------------------------------------------------------------------


def write_log(raw: Path) -> None:
    """One line per hour, so the validation windows span several calendar days."""
    windows = [[K, K, K, K] for _ in range(N_WINDOWS)]
    for w in range(0, FIRST_VAL, 5):
        windows[w][2] = M
    for w in range(1, FIRST_VAL, 7):
        windows[w][1] = L
    for w in (3, 13):
        windows[w][1] = SESSION
    windows[FIRST_VAL : FIRST_VAL + len(VAL)] = [list(w) for w in VAL]
    node = "R02-M1-N0-C:J12-U11"
    rows = []
    for i, content in enumerate(c for window in windows for c in window):
        label = "KERNDTLB" if i // tg.WINDOW - FIRST_VAL in ANOMALOUS else "-"
        time = f"2005-06-{1 + i // 24:02d}-{i % 24:02d}.00.00.000000"
        rows.append(
            f"{label} {1117838570 + i} 2005.06.03 {node} {time} {node} RAS KERNEL INFO {content}\n"
        )
    raw.mkdir(parents=True)
    (raw / "BGL.log").write_text("".join(rows), encoding="utf-8")


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    """Main and pilot splits, one trained source run per seed and the S8-9 baseline run."""
    root = tmp_path_factory.mktemp("e2e")
    write_log(root / "raw")
    logger = logging.getLogger("t_e2e")
    main = prepare(tg.point_at(tg.compose_cfg("deeplog_bgl"), root), logger)
    pilot_cfg = tg.point_at(tg.compose_cfg("deeplog_bgl"), root)
    pilot_cfg["split"]["drop_val_anomalies"] = False
    pilot = prepare(pilot_cfg, logger)
    splits = {name: load_split(main, name) for name in SPLITS}
    vocab_path = main / "vocab.json"
    for seed in SEEDS:
        cfg = tg.point_at(tg.compose_cfg("deeplog_bgl", seed), root)
        src = root / "runs" / f"src_seed{seed}"
        src.mkdir(parents=True)
        run_logger = setup_logging(src)
        set_seed(seed)
        run_pipeline(cfg, splits, Vocab.from_json(vocab_path).size, run_logger, src, vocab_path)
        tg.close_logger(run_logger)
        OmegaConf.save(OmegaConf.create(cfg), src / "config.yaml")
    (parsed,) = (root / "parsed").iterdir()
    out = {"root": root, "main": main, "pilot": pilot, "parsed_key": parsed.name}
    baseline = root / "baseline"
    cfg = tg.gate_cfg(out, "validation", expected=dict(COUNTS))
    cfg["evaluation"]["bootstrap"]["n_resamples"] = 40
    tg.run_in(baseline, cfg)
    return {**out, "baseline": baseline}


def verify(world: dict, run_dir: Path, transport, cache: Path, workers: int = 1) -> Path:
    """The pilot run of the real verifier experiment over the synthetic log."""
    cfg, root = tg.compose_cfg("verify_bgl_pilot"), world["root"]
    cfg["dataset"].update(
        raw_dir=str(root / "raw"),
        grouping={"mode": "fixed", "size": tg.WINDOW, "step": tg.WINDOW},
    )
    cfg["parser"]["parsed_dir"] = str(root / "parsed")
    cfg["paths"]["processed_dir"] = str(root / "processed")
    cfg["llm"]["cache_dir"] = str(cache)
    cfg["verify"].update(dry_run=False, max_workers=workers)
    cfg["verify"]["pilot"].update(parsed_key=world["parsed_key"], expected=dict(COUNTS))
    run_dir.mkdir()
    logger = setup_logging(run_dir)
    try:
        runner.run(cfg, run_dir, logger, transport=transport, env=ENV)
    finally:
        tg.close_logger(logger)
    return run_dir


def replay(world: dict, run_dir: Path, verify_run: Path) -> dict:
    cfg = replay_cfg(world, world["baseline"], verify_run)
    cfg["cascade_run"]["expected_judgements"] = len(NEW_IDS)
    return replay_in(run_dir, cfg)


def evaluate(world: dict, run_dir: Path, replay_run: Path) -> tuple[dict, dict]:
    cfg, root = tg.compose_cfg("evaluate_replay_bgl_val"), world["root"]
    cfg["dataset"].update(
        raw_dir=str(root / "raw"),
        grouping={"mode": "fixed", "size": tg.WINDOW, "step": tg.WINDOW},
    )
    cfg["parser"]["parsed_dir"] = str(root / "parsed")
    cfg["paths"]["processed_dir"] = str(root / "processed")
    cfg["gate_baselines"]["seeds"] = list(SEEDS)
    cfg["cascade_eval"]["replay_run"] = str(replay_run)
    cfg["evaluation"]["bootstrap"]["n_resamples"] = 40
    assert processed_key(cfg) == world["pilot"].name
    run_dir.mkdir()
    logger = setup_logging(run_dir)
    try:
        cascade_eval.run(cfg, run_dir, logger)
    finally:
        tg.close_logger(logger)
    return read_json(run_dir / "metrics.json"), read_json(run_dir / "details.json")


def chain(world: dict, tmp_path: Path, judge: Judge) -> dict:
    """Verify, replay and evaluate with one fake LLM."""
    verify_run = verify(world, tmp_path / "verify", FakeLLM(judge), tmp_path / "cache")
    replay_run = tmp_path / "replay"
    metrics = replay(world, replay_run, verify_run)
    evaluated, details = evaluate(world, tmp_path / "eval", replay_run)
    assert evaluated["validation"]["n_new_template"] == len(NEW)
    assert evaluated["validation"]["n_anomalous"] == len(ANOMALOUS)
    return {
        "verify": verify_run,
        "replay": replay_run,
        "metrics": metrics,
        "details": details,
        "decisions": pd.read_parquet(replay_run / "decisions.parquet"),
        "windows": pd.read_parquet(replay_run / "windows.parquet"),
        "registry": pd.read_parquet(replay_run / "registry.parquet"),
    }


def policy_rows(run: dict, policy: str, seed: int) -> pd.DataFrame:
    frame = run["decisions"]
    return frame[(frame["policy"] == policy) & (frame["seed"] == seed)].set_index("group_id")


def registry_rows(run: dict, policy: str) -> dict[str, dict]:
    """Template rows of one policy, by "N", "X", "Y" or "widened", told apart by first window."""
    frame = run["registry"]
    rows = frame[frame["policy"] == policy].to_dict("records")
    assert len(rows) == 4  # N, X, Y and the widened SESSION
    widened = [r for r in rows if isinstance(r["text"], str)]
    assert [r["first_seen"] for r in widened] == [wid(6)]
    plain = [r for r in rows if not isinstance(r["text"], str)]
    assert [r["first_seen"] for r in plain] == [wid(0), wid(4), wid(4)]  # N, then X before Y
    return dict(zip(("N", "X", "Y", "widened"), [*plain, *widened], strict=True))


def assert_equals_routing_only(run: dict) -> None:
    """Every policy and seed decides every window as routing-only does."""
    windows = run["windows"].set_index("group_id")
    assert windows.index.tolist() == [wid(v) for v in range(len(VAL))]
    for policy in run["metrics"]["policies"]:
        for seed in SEEDS:
            pred = policy_rows(run, policy, seed)["pred"]
            expected = windows[f"routing_only_seed{seed}"]
            assert pred.loc[expected.index].tolist() == expected.tolist(), (policy, seed)


def without_latency(value):
    if isinstance(value, dict):
        return {k: without_latency(v) for k, v in value.items() if "latency" not in k}
    if isinstance(value, list):
        return [without_latency(v) for v in value]
    return value


# ---- tests -----------------------------------------------------------------------------------


def test_s9_2_decisions_identical_when_llm_calls_complete_shuffled(world, tmp_path):
    """S9-2: the order in which parallel calls finish changes no verdict and no decision."""
    one = FakeLLM(mixed)
    sequential = verify(world, tmp_path / "v1", one, tmp_path / "c1", workers=1)
    assert len(one.finished) == len(NEW) - 1  # v3 has the prompt of v0
    order = one.finished[::-1]  # the last window's call returns first
    many = OrderedLLM(mixed, order)
    parallel = verify(world, tmp_path / "v2", many, tmp_path / "c2", workers=len(NEW))
    assert many.finished == order != one.finished

    records = [read_lines(run / "verdicts.jsonl") for run in (sequential, parallel)]
    assert [r["id"] for r in records[0]] == NEW_IDS
    assert {r["verdict"] for r in records[0]} == {"normal", "anomalous", "uncertain"}
    assert without_latency(records[0]) == without_latency(records[1])

    runs, metrics, evaluated = [], [], []
    for name, verify_run in (("r1", sequential), ("r2", parallel)):
        runs.append(tmp_path / name)
        metrics.append(replay(world, runs[-1], verify_run))
        got, details = evaluate(world, tmp_path / f"eval_{name}", runs[-1])
        del got["inputs"]  # names the replay run
        evaluated.append(without_latency([got, details]))
    for table in TABLES:  # decisions and registry among them
        pd.testing.assert_frame_equal(
            pd.read_parquet(runs[0] / f"{table}.parquet"),
            pd.read_parquet(runs[1] / f"{table}.parquet"),
        )
    judged = [without_latency(read_lines(run / "judgements.jsonl")) for run in runs]
    assert judged[0] == judged[1]
    assert without_latency(metrics[0]) == without_latency(metrics[1])
    assert evaluated[0] == evaluated[1]


def test_s9_7_fake_llm_always_anomalous_matches_routing_only_rows(world, tmp_path):
    """S9-7: a verifier that confirms every alert gives exactly the routing-only system."""
    run = chain(world, tmp_path, always_anomalous)
    assert_equals_routing_only(run)

    systems = run["details"]["systems"]
    for policy in run["metrics"]["policies"]:
        for seed in SEEDS:
            got, control = systems[policy][f"seed{seed}"], systems["routing_only"][f"seed{seed}"]
            for view in ("detection", "flagged", "new_template"):
                assert got[view] == control[view], (policy, seed, view)
            detection = got["detection"]
            # every new-template window is flagged, so these are at least in tp and fp
            assert detection["tp"] >= NEW_ANOMALOUS and detection["fp"] >= NEW_NORMAL
            assert detection["f1"] > 0

    # A = 3: N is cited at v0, v2 and v5 (v3 repeats v0's n(S) and counts no second time)
    rows = registry_rows(run, "k3_a3")
    assert (rows["N"]["state"], rows["N"]["anomalous"], rows["N"]["settled_at"]) == (
        "FLAGGED",
        3,
        wid(5),
    )
    for seed in SEEDS:
        decided = policy_rows(run, "k3_a3", seed)["decided_by"]
        assert decided[decided == "state"].index.tolist() == AFTER_N_SETTLED
        assert decided[wid(3)] == "cache"


def test_s9_7_fake_llm_always_normal_has_j_zero(world, tmp_path):
    """S9-7: a verifier that clears every alert clears all FP and loses all TP, so J = 0.

    Spec 3.5: an open template sends its window to gate 2, where the normal verdict clears it.
    An ALLOWED window goes to gate 1 with those events deleted; if gate 1 still flags it, step 8
    reads a verdict (normal, every new-template window has one in the pilot) or the train filter
    clears it. So under every policy each new-template window ends at 0: fp_cleared is every
    normal one, tp_lost every anomalous one, Spec_flag = 1, Rec_flag = 0, J = 0. A window without
    a new template that gate 1 flags has no verdict and keeps its alert (D-2124), so J over all
    routing-only flags may differ from 0.
    """
    run = chain(world, tmp_path, always_normal)
    for policy in run["metrics"]["policies"]:
        for seed in SEEDS:
            frame = policy_rows(run, policy, seed)
            assert frame.loc[NEW_IDS, "pred"].tolist() == [0] * len(NEW), (policy, seed)
            row = run["details"]["systems"][policy][f"seed{seed}"]
            view = row["new_template"]
            assert (view["n_anomalous"], view["n_normal"]) == (NEW_ANOMALOUS, NEW_NORMAL)
            assert (view["fp_cleared"], view["tp_lost"]) == (NEW_NORMAL, NEW_ANOMALOUS)
            assert (view["spec_flag"], view["rec_flag"], view["j"]) == (1.0, 0.0, 0.0)
            # the other routing-only flags are unverified and stay, so no more is cleared
            flagged = row["flagged"]
            assert (flagged["fp_cleared"], flagged["tp_lost"]) == (NEW_NORMAL, NEW_ANOMALOUS)

    # a window without a new template that routing-only flags has no verdict: it keeps the alert
    windows = run["windows"].set_index("group_id").drop(NEW_IDS)
    for seed in SEEDS:
        kept = windows.index[windows[f"routing_only_seed{seed}"] == 1]
        assert len(kept), "the scenario needs a gate-1 alert without a verdict"
        frame = policy_rows(run, "k3_a3", seed).loc[kept]
        assert set(frame["decided_by"]) == {"unverified"} and (frame["pred"] == 1).all()

    # K = 3: N has normal verdicts on three distinct n(S) at v0, v2, v5; v3 adds none
    rows = registry_rows(run, "k3_a3")
    assert (rows["N"]["state"], rows["N"]["normal"], rows["N"]["settled_at"]) == (
        "ALLOWED",
        3,
        wid(5),
    )
    for seed in SEEDS:
        frame = policy_rows(run, "k3_a3", seed)
        assert frame.loc[AFTER_N_SETTLED, "route"].tolist() == ["gate1"] * 3
        assert frame.loc[AFTER_N_SETTLED, "n_deleted"].tolist() == [1, 1, 2]
        assert not frame.loc[AFTER_N_SETTLED, "emptied"].any()
        assert run["metrics"]["policies"]["k3_a3"][f"seed{seed}"]["n_shortened"] == 3


def test_s9_7_fake_llm_always_uncertain_escalates(world, tmp_path):
    """S9-7: three uncertain verdicts escalate a template; its later windows stay flagged."""
    run = chain(world, tmp_path, always_uncertain)
    rows = registry_rows(run, "k3_a3")
    n = rows["N"]
    assert (n["state"], n["uncertain"], n["settled_at"]) == ("ESCALATED", 3, wid(5))
    assert (n["normal"], n["anomalous"]) == (0, 0)
    assert [rows[name]["state"] for name in ("X", "Y", "widened")] == ["PENDING"] * 3
    assert_equals_routing_only(run)

    for seed in SEEDS:
        decided = policy_rows(run, "k3_a3", seed)["decided_by"]
        assert decided[decided == "state"].index.tolist() == AFTER_N_SETTLED
        row = run["details"]["systems"]["k3_a3"][f"seed{seed}"]
        # uncertain verdicts decided v0 v2 v3 v4 v5 v6 v11 v14: anomalous v2 v4 v6, normal the rest.
        # The ESCALATED windows v7 (normal), v9 and v12 (anomalous) stay flagged.
        flipped, detection = row["sensitivity"], row["detection"]
        assert flipped["n_flipped"] == 8
        assert (detection["tp"] - flipped["tp"], detection["fp"] - flipped["fp"]) == (3, 5)
        assert flipped["tp"] >= 2 and flipped["fp"] >= 1

    # no template is ever ALLOWED, so a new-template window is decided by a verdict or by a state
    for policy in run["metrics"]["policies"]:
        for seed in SEEDS:
            decided = policy_rows(run, policy, seed).loc[NEW_IDS, "decided_by"]
            assert set(decided) <= {"llm", "cache", "state"}, (policy, seed)
            row = run["details"]["systems"][policy][f"seed{seed}"]
            assert row["sensitivity"]["n_flipped"] == len(NEW) - int((decided == "state").sum())


def test_s9_7_fake_llm_always_malformed_counts_format_errors(world, tmp_path):
    """S9-7 (D-f18d): an answer still malformed after the reminder is a format error."""
    run = chain(world, tmp_path, always_malformed)
    records = read_lines(run["verify"] / "verdicts.jsonl")
    assert [(r["verdict"], r["format_error"], r["calls"]) for r in records] == [
        (None, True, 2)
    ] * len(NEW)
    assert_equals_routing_only(run)

    for policy in run["metrics"]["policies"]:
        for seed in SEEDS:
            row = run["details"]["systems"][policy][f"seed{seed}"]
            # nothing is cached or settled: each new-template window is called once
            assert row["n_calls_answered"] == row["n_format_errors"] == len(NEW)
            assert row["format_error_rate"] == 1.0
    for cell in CELLS:
        for seed in SEEDS:
            cost = run["metrics"]["cost"][cell][f"seed{seed}"]
            assert cost["answered"] == cost["reminder_calls"] == len(NEW), (cell, seed)

    states = run["registry"]
    assert set(states["state"]) == {"NEW"}
    assert not states[["normal", "anomalous", "uncertain"]].to_numpy().any()
    assert len(registry_rows(run, "k3_a3")) == 4


def test_s9_6_end_to_end_cost_ignores_disk_cache_hits(world, tmp_path):
    """S9-6: a verify run answered from disk gives the same cost, latency included."""
    cache = tmp_path / "cache"
    cold = verify(world, tmp_path / "cold", FakeLLM(mixed), cache)
    warm = verify(world, tmp_path / "warm", no_call, cache)

    stats = [read_json(run / "metrics.json")["cost"] for run in (cold, warm)]
    # v3 has the prompt of v0, so even the cold run has one hit
    assert (stats[0]["api_calls_this_run"], stats[0]["cache_hits_this_run"]) == (10, 1)
    assert (stats[1]["api_calls_this_run"], stats[1]["cache_hits_this_run"]) == (0, 11)
    assert read_lines(warm / "verdicts.jsonl") == read_lines(cold / "verdicts.jsonl")

    costs = [replay(world, tmp_path / f"replay_{run.name}", run)["cost"] for run in (cold, warm)]
    assert costs[0] == costs[1]
    for seed in SEEDS:
        cost = costs[1]["no_registry_no_cache"][f"seed{seed}"]
        assert cost["answered"] == len(NEW) and cost["prompt_tokens"] == 100 * len(NEW)
        assert cost["latency_ms_median"] > 0 and cost["latency_ms_p95"] > 0
