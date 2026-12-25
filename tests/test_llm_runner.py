"""S8-4: verifier runs with a fake transport: errors, resuming, metrics, secrets."""

import json
import logging
import subprocess
import sys
import urllib.error
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.utils.run import setup_logging
from cascadelad.verifiers import runner
from cascadelad.verifiers.client import (
    EmptyContentError,
    LLMClient,
    LLMHTTPError,
    LLMTransportError,
    MalformedResponseError,
    MissingAPIKeyError,
    ReasoningInResponseError,
    UpstreamMismatchError,
)

ROOT = Path(__file__).resolve().parents[1]
CANARY = "canary-not-a-real-key-123"
ENV = {"OPENROUTER_API_KEY": CANARY}
WINDOW, N_WINDOWS = 4, 12


def answer(verdict="normal", lines=()):
    return json.dumps({"reason": "r", "evidence_lines": list(lines), "verdict": verdict})


def completion(content=None, provider="DeepInfra", reasoning_tokens=0, **message):
    content = answer() if content is None else content
    return {
        "provider": provider,
        "model": "served-model",
        "choices": [{"message": {"content": content, **message}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "cost": 0.5,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


BLANK = completion(content=" ")


class Transport:
    """Outcome i answers call i; calls past the end get a normal verdict."""

    def __init__(self, *outcomes):
        self.outcomes, self.bodies = outcomes, []

    def __call__(self, base_url, body, api_key, timeout_s):
        self.bodies.append(body)
        i = len(self.bodies) - 1
        outcome = self.outcomes[i] if i < len(self.outcomes) else completion()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def compose_cfg(*overrides):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=["experiment=verify_bgl_smoke", "run_name=t", *overrides])
    return OmegaConf.to_container(cfg, resolve=True)


@pytest.fixture
def setup(tmp_path):
    """(cfg, run): the real experiment config on a small log; run(transport, **verify) runs it."""
    raw = tmp_path / "raw"
    raw.mkdir()
    node = "R02-M1-N0-C:J12-U11"
    lines = [
        f"KERNDTLB {1117838570 + i} 2005.06.03 {node} 2005-06-03-15.42.{i:02d}.000000 {node} "
        f"RAS KERNEL INFO message number {i} {'y' * (i % 7)}\n"
        for i in range(WINDOW * N_WINDOWS)
    ]
    (raw / "BGL.log").write_text("".join(lines), encoding="utf-8")
    cfg = compose_cfg()
    cfg["dataset"].update(
        raw_dir=str(raw), grouping={"mode": "fixed", "size": WINDOW, "step": WINDOW}
    )
    cfg["llm"]["cache_dir"] = str(tmp_path / "cache")
    cfg["llm"]["retry"].update(max_retries=1, backoff_initial_s=0)
    cfg["verify"].update(n_longest=2, n_random=3, dry_run=False)
    cfg["paths"]["processed_dir"] = str(tmp_path / "processed")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    def run(transport, env=ENV, **verify):
        cfg["verify"].update(verify)
        logger = setup_logging(run_dir)
        runner.run(cfg, run_dir, logger, transport=transport, env=env)
        return read_records(run_dir), json.loads((run_dir / "metrics.json").read_text("utf-8"))

    yield cfg, run_dir, run
    for handler in list(logging.getLogger("cascadelad").handlers):
        handler.close()
        logging.getLogger("cascadelad").removeHandler(handler)
    logging.getLogger("cascadelad").propagate = True


def read_records(run_dir):
    text = (run_dir / "verdicts.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def http_error(code):
    return urllib.error.HTTPError("https://example.invalid", code, "status", {}, None)


FATAL = [
    ([http_error(503)] * 2, LLMTransportError),
    ([TimeoutError("t")] * 2, LLMTransportError),
    ([http_error(401)], LLMHTTPError),
    ([{"error": {"code": 400, "message": "bad"}}], LLMHTTPError),
    ([completion(reasoning="step 1")], ReasoningInResponseError),
    ([{"provider": "DeepInfra"}], MalformedResponseError),
    ([completion(provider="Together")], UpstreamMismatchError),
]


@pytest.mark.parametrize(("outcomes", "error"), FATAL, ids=lambda v: getattr(v, "__name__", ""))
def test_s8_4_fatal_errors_stop_run(setup, outcomes, error):
    """The run stops at once, says where, and keeps the finished windows; no metrics."""
    _, run_dir, run = setup
    transport = Transport(completion(), completion(), *outcomes)
    with pytest.raises(error):
        run(transport)
    assert len(transport.bodies) == 2 + len(outcomes)
    assert len(read_records(run_dir)) == 2
    assert not (run_dir / "metrics.json").exists()
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert f"after 2 of 5: {error.__name__}" in log


def test_s8_4_missing_key_stops_run(setup):
    _, run_dir, run = setup
    transport = Transport()
    with pytest.raises(MissingAPIKeyError, match="OPENROUTER_API_KEY"):
        run(transport, env={})
    assert transport.bodies == [] and read_records(run_dir) == []


def test_s8_4_empty_then_valid(setup):
    """A blank answer uses the reminder, sent without an empty assistant turn."""
    cfg, _, run = setup
    transport = Transport(BLANK, completion(answer("anomalous", [1])))
    records, metrics = run(transport)
    first = records[0]
    assert first["verdict"] == "anomalous" and not first["format_error"]
    assert first["raw_outputs"][0] == "" and first["calls"] == 2
    assert (first["prompt_tokens"], first["completion_tokens"], first["cost"]) == (200, 20, 1.0)
    roles = [m["role"] for m in transport.bodies[1]["messages"]]
    assert roles == ["system", "user", "user"]
    reminder = cfg["llm"]["verdict"]["format_reminder"]
    assert transport.bodies[1]["messages"][-1]["content"] == reminder
    assert metrics["format_errors"] == 0 and metrics["reminded_windows"] == 1


@pytest.mark.parametrize("second", [BLANK, completion("oops")])
def test_s8_4_empty_twice_is_format_error_and_continues(setup, second):
    _, _, run = setup
    records, metrics = run(Transport(BLANK, second))
    assert records[0]["verdict"] is None and records[0]["format_error"]
    assert records[0]["calls"] == 2  # one reminder is shared, not one per kind of error
    assert [r["verdict"] for r in records[1:]] == ["normal"] * 4
    assert metrics["format_errors"] == 1 and metrics["verdict_count"]["none"] == 1


def test_s8_4_empty_error_without_response_propagates():
    """An error that carries no answer has nothing to record."""

    def complete(messages):
        raise EmptyContentError("blank")

    prompt = runner.WindowPrompt("w1", [{"role": "user", "content": "x"}], 1)
    with pytest.raises(EmptyContentError):
        runner.verify_window(prompt, complete, {"retries": 1, "labels": []})


def test_s8_4_resume_from_cache_after_stop(setup):
    """The second run asks only for what is missing and gives the uninterrupted result."""
    _, _, run = setup
    with pytest.raises(LLMHTTPError):
        run(Transport(completion("oops"), completion(answer("uncertain")), http_error(402)))
    transport = Transport()
    records, metrics = run(transport)
    assert len(transport.bodies) == 4
    assert [r["verdict"] for r in records] == ["uncertain"] + ["normal"] * 4
    assert records[0]["raw_outputs"][0] == "oops" and records[0]["calls"] == 2
    assert metrics["cost"]["cache_hits_this_run"] == 2
    assert metrics["cost"]["api_calls_this_run"] == 4
    assert metrics["cost"]["calls"] == 6 and metrics["cost"]["credits"] == 3.0


def test_s8_4_no_key_in_cache_log_run_dir(setup, tmp_path):
    _, _, run = setup
    run(Transport(BLANK))
    with pytest.raises(LLMHTTPError):
        run(
            Transport({"error": {"code": 401, "message": f"bad key {CANARY}"}}),
            n_random=4,
        )
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert {"verdicts.jsonl", "metrics.json", "run.log"} <= {p.name for p in files}
    assert any(p.parent.parent.name == "cache" for p in files)
    assert not [p for p in files if CANARY in p.read_text(encoding="utf-8")]


def test_s8_4_metrics_counts(setup):
    _, _, run = setup
    over = completion(answer("anomalous", [1, 1, 2, 2, 3, 9]))
    records, m = run(
        Transport(over, completion(answer("anomalous")), completion("oops"), completion("no"))
    )
    assert [r["id"] for r in records] == sorted({r["id"] for r in records})
    assert m["n_windows"] == m["n_distinct_prompts"] == 5
    assert (m["format_errors"], m["reminded_windows"]) == (1, 1)
    assert m["verdict_count"] == {"normal": 2, "anomalous": 2, "uncertain": 0, "none": 1}
    assert m["verdict_share"] == {"normal": 0.4, "anomalous": 0.4, "uncertain": 0.0, "none": 0.2}
    assert (m["evidence_missing"], m["evidence_over_limit"], m["evidence_dropped"]) == (1, 1, 1)
    assert m["prompt_tokens"] == {"median": 100.0, "p95": pytest.approx(180.0), "max": 200.0}
    assert set(m["latency_ms"]) == set(m["completion_tokens"]) == {"median", "p95", "max"}
    assert (m["model"], m["provider"]) == ("qwen/qwen3.5-9b", "openrouter-deepinfra")
    assert (m["served_models"], m["upstreams"]) == (["served-model"], ["DeepInfra"])
    assert m["prompt_version"] == "v2"
    assert (m["cost"]["calls"], m["cost"]["prompt_tokens"]) == (6, 600)
    assert m["cost"]["reasoning_tokens"] == 0


def forbid_client(monkeypatch):
    def no_client(*args, **kwargs):
        raise AssertionError("a dry run created an LLM client")

    monkeypatch.setattr(runner, "LLMClient", no_client)


@pytest.mark.parametrize(("mode", "n"), [("smoke", 5), ("probe", 1)])
def test_s8_4_dry_run_makes_no_client(setup, monkeypatch, mode, n):
    cfg, run_dir, _ = setup
    forbid_client(monkeypatch)
    cfg["verify"].update(mode=mode, dry_run=True)
    runner.run(cfg, run_dir, setup_logging(run_dir))
    rows = [json.loads(x) for x in (run_dir / "prompts.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == n
    assert "KERNDTLB" not in json.dumps(rows)
    assert rows[0]["prompt_chars"] == sum(len(m["content"]) for m in rows[0]["messages"])
    assert not (run_dir / "verdicts.jsonl").exists()


def test_s8_4_prompt_stats_covers_split_without_client(setup, monkeypatch):
    """prompt_stats reads the split's own positions on the whole log, also with dry_run false."""
    cfg, run_dir, _ = setup
    forbid_client(monkeypatch)
    cfg["dataset"]["max_lines"] = WINDOW * 6  # the slice; the split points past it
    cfg["verify"]["mode"] = "prompt_stats"
    split_dir = (
        Path(cfg["paths"]["processed_dir"]) / cfg["verify"]["split_windows"]["processed_key"]
    )
    split_dir.mkdir(parents=True)
    positions = [list(range(i * WINDOW, (i + 1) * WINDOW)) for i in range(8, N_WINDOWS)]
    frame = pd.DataFrame({"group_id": [f"w{i}" for i in range(4)], "line_pos": positions})
    frame.to_parquet(split_dir / "test.parquet")
    runner.run(cfg, run_dir, setup_logging(run_dir))
    m = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    assert m["smoke_chars"]["n_windows"] == 5 and m["split_chars"]["n_windows"] == 4
    assert {"median", "p95", "p99", "max", "total"} <= set(m["split_chars"])
    text = (run_dir / "prompts.jsonl").read_text("utf-8")
    assert f"message number {8 * WINDOW} " in text and "message number 0 " not in text


@pytest.mark.parametrize("tokens", [0, 25])
def test_s8_4_probe_fails_on_reasoning_tokens(setup, tokens):
    """The probe sends one window; hidden reasoning tokens fail it although no text shows them."""
    _, run_dir, run = setup
    transport = Transport(completion(reasoning_tokens=tokens))
    if tokens:
        with pytest.raises(ReasoningInResponseError, match="25"):
            run(transport, mode="probe")
    else:
        run(transport, mode="probe")
    assert len(transport.bodies) == 1
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    for line in ("upstream: DeepInfra", "model: served-model", f"reasoning_tokens: {tokens}"):
        assert line in log


def test_s8_4_unknown_mode_raises(setup):
    _, _, run = setup
    with pytest.raises(ValueError, match="verify.mode"):
        run(Transport(), mode="no_such_mode")


def test_s8_4_experiment_composes():
    """D-5c2b sizes, the pinned config, prompt v2 frozen, and no call unless asked for."""
    cfg = compose_cfg()
    assert cfg["dataset"]["name"] == "bgl" and cfg["dataset"]["max_lines"] == 100000
    assert cfg["dataset"]["grouping"]["size"] == 100
    verify = cfg["verify"]
    assert (verify["n_longest"], verify["n_random"], verify["dry_run"]) == (50, 100, True)
    assert cfg["llm"]["name"] == "qwen3_5_9b_openrouter"
    assert cfg["llm"]["prompt"]["version"] == "v2" and cfg["llm"]["prompt"]["frozen"] is True
    assert cfg["llm"]["verdict"]["retries"] == 1
    LLMClient(cfg["llm"], env={})  # the composed config is what the client expects


def test_s8_4_script_dry_run(setup, tmp_path):
    """The thin script wires config, run dir and runner together."""
    cfg, _, _ = setup
    command = [sys.executable, "scripts/verify_windows.py", "experiment=verify_bgl_smoke"]
    command += ["run_name=s", f"paths.runs_dir={tmp_path.as_posix()}/runs"]
    command += [f"dataset.raw_dir={Path(cfg['dataset']['raw_dir']).as_posix()}"]
    command += [f"dataset.grouping.{k}={WINDOW}" for k in ("size", "step")]
    command += ["verify.n_longest=2", "verify.n_random=3"]
    subprocess.run(command, cwd=ROOT, check=True)
    names = {p.name for p in (tmp_path / "runs" / "s").iterdir()}
    assert names == {"config.yaml", "git_commit.txt", "run.log", "prompts.jsonl", "metrics.json"}


def test_long_prompt_experiment_only_changes_the_selection():
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=["experiment=verify_bgl_long", "run_name=t"])
    long, smoke = OmegaConf.to_container(cfg, resolve=True), compose_cfg()
    assert long["llm"] == smoke["llm"]
    assert long["dataset"] == {**smoke["dataset"], "max_lines": None}
    assert long["verify"] == {**smoke["verify"], "n_longest": 8, "n_random": 0}
    assert long["verify"]["dry_run"] is True
