"""S9-2, S9-6: run index, parallel verifier calls and the LLM-only mode, all with fake transports.

Calls are finished in a chosen order with events; every wait has a timeout, so a bug fails the test
instead of hanging it.
"""

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest
from test_llm_client import make_cfg
from test_llm_pilot import EXPECTED, compose_cfg, read_jsonl, read_metrics, setup  # noqa: F401
from test_llm_runner import Transport, completion, http_error
from test_llm_runner import compose_cfg as compose_smoke_cfg

from cascadelad.verifiers import runner
from cascadelad.verifiers.client import LLMClient, LLMHTTPError, cache_key
from cascadelad.verifiers.windows import WindowPrompt

TIMEOUT = 10.0
SHORT = 0.3  # long enough for a wrongly started call to show up
MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
RUN1_KEY = "ab2e07e195015f4552cf36db9f9def37102603fd1f1e880921c0d83e78ed0987"
KEY_ENV = {"LLM_API_KEY": "canary-not-a-real-key-123"}
VERDICT_CFG = compose_smoke_cfg()["llm"]["verdict"]


def client_for(tmp_path, transport, **over):
    return LLMClient(
        make_cfg(tmp_path, **over), transport=transport, env=KEY_ENV, sleep=lambda _: None
    )


def window(window_id, text=None):
    return WindowPrompt(window_id, [{"role": "user", "content": text or window_id}], 1)


def reply_for(text):
    return completion(json.dumps({"reason": text, "evidence_lines": [], "verdict": "normal"}))


def text_of(body):
    return body["messages"][0]["content"]


def wait_until(predicate):
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def written(run_dir):
    """Records whose whole line is already in verdicts.jsonl."""
    path = run_dir / "verdicts.jsonl"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return [json.loads(line) for line in text.split("\n")[:-1]]


class GatedTransport:
    """The call for a window text blocks until the test releases that text."""

    def __init__(self, names, **outcomes):
        self.outcomes = outcomes
        self.started = {name: threading.Event() for name in names}
        self.gates = {name: threading.Event() for name in names}

    def __call__(self, base_url, body, api_key, timeout_s):
        name = text_of(body)
        self.started[name].set()
        assert self.gates[name].wait(TIMEOUT), f"{name} was never released"
        outcome = self.outcomes.get(name) or reply_for(name)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def release(self, *names):
        for name in names:
            self.gates[name].set()

    def started_names(self):
        return {name for name, event in self.started.items() if event.is_set()}


class ByContent:
    """Answers from the request alone, so the order of the calls cannot change the answers."""

    def __init__(self):
        self.bodies, self._lock = [], threading.Lock()

    def __call__(self, base_url, body, api_key, timeout_s):
        with self._lock:
            self.bodies.append(body)
        text, reminded = text_of(body), len(body["messages"]) > 1
        if text == "blank" and not reminded:
            return completion(content=" ")
        if text == "garbled":
            return completion("oops")
        return reply_for(text)


def in_background(fn):
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    pool.shutdown(wait=False)
    return future


def test_s9_2_run_index_one_keeps_current_cache_key(tmp_path):
    """S9-2: run 1 has today's key, so the answers already paid for are still found."""
    params = {"temperature": 0, "max_tokens": 8}
    assert cache_key(MSGS, "m", params, provider="p") == RUN1_KEY
    assert cache_key(MSGS, "m", params, provider="p", run_index=1) == RUN1_KEY
    for bad in (0, -1):
        with pytest.raises(ValueError, match="run_index"):
            cache_key(MSGS, "m", params, provider="p", run_index=bad)
    first = client_for(tmp_path, Transport()).complete(MSGS)
    second = client_for(tmp_path, Transport(), run_index=1).complete(MSGS)
    assert second.cached and second.key == first.key


def test_s9_2_run_index_changes_key_but_not_request_body(tmp_path):
    """S9-2, D-205e: runs from 2 on have their own answers; the provider never sees the index."""
    transports = [Transport(), Transport(), Transport()]
    replies = [
        client_for(tmp_path, transport, run_index=i).complete(MSGS)
        for i, transport in zip((1, 2, 3), transports, strict=True)
    ]
    assert len({r.key for r in replies}) == 3 and not any(r.cached for r in replies)
    bodies = [t.bodies[0] for t in transports]
    assert bodies[0] == bodies[1] == bodies[2]
    assert "run_index" not in json.dumps(bodies)
    for i, reply in zip((1, 2, 3), replies, strict=True):
        path = tmp_path / "cache" / reply.key[:2] / f"{reply.key}.json"
        assert json.loads(path.read_text(encoding="utf-8"))["run_index"] == i
    assert client_for(tmp_path, Transport(), run_index=2).complete(MSGS).cached


def test_s9_2_records_in_window_order_when_calls_finish_shuffled(tmp_path):
    """S9-2: records are written in window order, each as soon as all before it are there."""
    names = [f"w{i}" for i in range(6)]
    transport = GatedTransport(names)
    client = client_for(tmp_path, transport)
    logger = logging.getLogger("test_s9_2")
    run = in_background(
        lambda: runner.run_windows(
            [window(n) for n in names], client, VERDICT_CFG, tmp_path, logger, max_workers=6
        )
    )
    wait_until(lambda: transport.started_names() == set(names))
    transport.release("w3", "w1")
    time.sleep(SHORT)
    assert written(tmp_path) == []
    for release, n_written in (("w0", 2), ("w2", 4), ("w5", 4), ("w4", 6)):
        transport.release(release)
        wait_until(lambda n=n_written: len(written(tmp_path)) == n)
    records = run.result(TIMEOUT)
    assert [r["id"] for r in records] == names
    assert [r["reason"] for r in records] == names
    assert records == written(tmp_path)


def test_s9_2_parallel_equals_sequential_records(tmp_path):
    """S9-2: same records and stats as one call at a time, reminders and repeats included."""
    texts = ["a", "blank", "b", "a", "garbled", "c", "d", "e"]
    prompts = [window(f"w{i}", text) for i, text in enumerate(texts)]
    results = []
    for name, workers in (("seq", 1), ("par", 4)):
        run_dir = tmp_path / name
        run_dir.mkdir()
        client = client_for(run_dir, ByContent())
        records = runner.run_windows(
            prompts, client, VERDICT_CFG, run_dir, logging.getLogger("t"), max_workers=workers
        )
        assert records == written(run_dir)
        results.append(([{**r, "latency_ms": None} for r in records], client.stats))
    assert results[0] == results[1]
    assert results[0][1]["cache"]["hits"] == 1


def test_s9_2_identical_prompts_in_parallel_send_one_call(tmp_path):
    """S9-2: the second thread with a prompt waits, then reads the first one's answer."""
    calls, release, again = [], threading.Event(), threading.Event()

    def transport(base_url, body, api_key, timeout_s):
        calls.append(body)
        if len(calls) > 1:
            again.set()
        assert release.wait(TIMEOUT)
        return completion()

    client = client_for(tmp_path, transport)
    run = in_background(
        lambda: runner.run_windows(
            [window("w0", "x"), window("w1", "x")],
            client,
            VERDICT_CFG,
            tmp_path,
            logging.getLogger("t"),
            max_workers=2,
        )
    )
    wait_until(lambda: calls)
    assert not again.wait(SHORT)
    release.set()
    assert [r["id"] for r in run.result(TIMEOUT)] == ["w0", "w1"]
    assert len(calls) == 1
    assert client.stats["api"]["calls"] == 1 and client.stats["cache"]["hits"] == 1


def test_s9_2_identical_prompt_is_tried_again_after_a_failure(tmp_path):
    """S9-2: a failed call leaves nothing behind; the waiting thread makes its own call."""
    calls, release = [], threading.Event()

    def transport(base_url, body, api_key, timeout_s):
        calls.append(body)
        if len(calls) == 1:
            assert release.wait(TIMEOUT)
            raise http_error(402)
        return completion()

    client = client_for(tmp_path, transport)
    first = in_background(lambda: client.complete(MSGS))
    wait_until(lambda: calls)
    second = in_background(lambda: client.complete(MSGS))
    time.sleep(SHORT)
    assert len(calls) == 1
    release.set()
    with pytest.raises(LLMHTTPError):
        first.result(TIMEOUT)
    assert not second.result(TIMEOUT).cached
    assert len(calls) == 2


def test_s9_2_parallel_error_stops_run_and_resumes_from_cache(tmp_path, caplog):
    """S9-2: no window starts after a failure; the earliest failed window's error is raised."""
    names = [f"w{i}" for i in range(6)]
    prompts = [window(n) for n in names]
    transport = GatedTransport(names, w1=http_error(402), w2=http_error(401))
    client = client_for(tmp_path, transport)
    logger = logging.getLogger("test_s9_2")
    with caplog.at_level(logging.ERROR, logger="test_s9_2"):
        run = in_background(
            lambda: runner.run_windows(
                prompts, client, VERDICT_CFG, tmp_path, logger, max_workers=4
            )
        )
        wait_until(lambda: transport.started_names() == set(names[:4]))
        transport.release("w2")  # the later window fails first
        time.sleep(SHORT)
        transport.release("w1")
        time.sleep(SHORT)
        assert not run.done()
        transport.release("w0", "w3")
        with pytest.raises(LLMHTTPError, match="HTTP 402"):
            run.result(TIMEOUT)
    assert transport.started_names() == set(names[:4])
    assert [r["id"] for r in written(tmp_path)] == ["w0"]
    assert "stopped at window w1 after 1 of 6: LLMHTTPError" in caplog.text

    resumed = ByContent()
    records = runner.run_windows(
        prompts, client_for(tmp_path, resumed), VERDICT_CFG, tmp_path, logger, max_workers=4
    )
    assert sorted(map(text_of, resumed.bodies)) == ["w1", "w2", "w4", "w5"]
    assert [r["id"] for r in records] == names


def test_s9_6_stats_are_exact_under_threads(tmp_path):
    """S9-6: calls, retries, hits and tokens add up when many threads share one client."""
    n, tried, lock = 100, set(), threading.Lock()

    def transport(base_url, body, api_key, timeout_s):
        with lock:
            first = text_of(body) not in tried
            tried.add(text_of(body))
        if first:
            raise http_error(503)
        return reply_for(text_of(body))

    client = client_for(tmp_path, transport)
    messages = [[{"role": "user", "content": f"m{i % n}"}] for i in range(3 * n)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        replies = list(pool.map(client.complete, messages))
    assert sum(not r.cached for r in replies) == n
    assert client.stats == {
        "api": {"calls": n, "retries": n, "prompt_tokens": 100 * n, "completion_tokens": 10 * n},
        "cache": {"hits": 2 * n, "prompt_tokens": 200 * n, "completion_tokens": 20 * n},
    }


def use_llm_only(cfg, **over):
    cfg["verify"]["mode"] = "llm_only"
    cfg["verify"]["llm_only"] = {
        "split": "val",
        "parsed_key": cfg["verify"]["pilot"]["parsed_key"],
        "selection": "all",
        "expected": dict(EXPECTED),
        "expected_total": 5,
        **over,
    }


def test_s9_6_llm_only_selects_every_window_once(setup):  # noqa: F811
    cfg, run_dir, run = setup
    use_llm_only(cfg)
    run(Transport(), max_workers=8)
    ids = [f"w0000000{i}" for i in range(35, 40)]
    assert [r["id"] for r in read_jsonl(run_dir / "verdicts.jsonl")] == ids
    rows = read_jsonl(run_dir / "windows.jsonl")
    assert [r["id"] for r in rows] == ids
    assert [len(r["new_templates"]) for r in rows] == [0, 1, 2, 1, 0]
    metrics = read_metrics(run_dir)
    assert metrics["mode"] == "llm_only" and metrics["n_windows"] == 5
    assert metrics["selection"] == EXPECTED
    assert (metrics["max_workers"], metrics["run_index"]) == (8, 1)


def test_s9_6_llm_only_new_templates_selection_matches_pilot(setup):  # noqa: F811
    cfg, run_dir, run = setup
    run(dry_run=True)
    files = ("prompts.jsonl", "windows.jsonl")
    pilot = [(run_dir / name).read_bytes() for name in files]
    for name in files:
        (run_dir / name).unlink()
    use_llm_only(cfg, selection="new_templates")
    run(dry_run=True)
    assert [(run_dir / name).read_bytes() for name in files] == pilot


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"expected": {**EXPECTED, "n_windows": 4}}, "new-template window counts differ"),
        ({"expected_total": 6}, "got 5, expected 6"),
        ({"selection": "new_templates", "expected_total": 3}, "got 5, expected 3"),
        ({"selection": "some"}, "selection"),
    ],
)
def test_s9_6_llm_only_count_mismatch_stops_before_any_call(
    setup,  # noqa: F811
    monkeypatch,
    over,
    message,
):
    cfg, run_dir, run = setup
    use_llm_only(cfg, **over)

    def forbidden(*args, **kwargs):
        raise AssertionError("reached past the count check")

    monkeypatch.setattr(runner, "LLMClient", forbidden)
    monkeypatch.setattr(runner, "load_content", forbidden)
    with pytest.raises(ValueError, match=message):
        run(Transport())
    for name in ("verdicts.jsonl", "prompts.jsonl", "windows.jsonl"):
        assert not (run_dir / name).exists()


def test_s9_6_llm_only_reads_no_label_column(setup, monkeypatch):  # noqa: F811
    cfg, run_dir, run = setup
    use_llm_only(cfg)
    processed = Path(cfg["paths"]["processed_dir"])
    real_read, reads = pd.read_parquet, []

    def spy(path, *args, **kwargs):
        if processed in Path(path).parents:
            reads.append((Path(path).name, kwargs.get("columns")))
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    run(dry_run=True)
    assert {name for name, _ in reads} == {"train.parquet", "val.parquet"}
    for _, columns in reads:
        assert columns and not {"label", "line_labels"} & set(columns)
    before = (run_dir / "prompts.jsonl").read_bytes()

    (val_path,) = processed.glob("*/val.parquet")
    val = real_read(val_path)
    val["label"] = 1 - val["label"]
    val["line_labels"] = [[1 - int(x) for x in cell] for cell in val["line_labels"]]
    val.to_parquet(val_path, index=False)
    run(dry_run=True)
    assert (run_dir / "prompts.jsonl").read_bytes() == before


def test_s9_6_verify_bgl_test_composes_as_dry_run():
    cfg, pilot = compose_cfg("verify_bgl_test"), compose_cfg("verify_bgl_pilot")
    assert cfg["llm"].pop("run_index") == 1
    assert cfg["llm"] == pilot["llm"]
    assert cfg["split"]["drop_val_anomalies"] is True
    assert cfg["split"]["drop_train_anomalies"] is True
    assert cfg["dataset"] == pilot["dataset"] and cfg["parser"] == pilot["parser"]
    verify = cfg["verify"]
    assert (verify["mode"], verify["dry_run"], verify["max_workers"]) == ("llm_only", True, 8)
    assert verify["llm_only"] == {
        "split": "test",
        "parsed_key": pilot["verify"]["pilot"]["parsed_key"],
        "selection": "all",
        "expected": {"n_windows": 4941, "new_id": 4897, "widened_only": 44},
        "expected_total": 9497,
    }
    LLMClient(cfg["llm"], env={})
