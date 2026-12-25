"""S8-5: contamination check with a fake transport: line selection, matching, runs, metrics."""

import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.utils.run import setup_logging
from cascadelad.verifiers import contamination as c
from cascadelad.verifiers.client import LLMClient, LLMHTTPError, ReasoningInResponseError

ROOT = Path(__file__).resolve().parents[1]
CANARY = "canary-not-a-real-key-123"
ENV = {"OPENROUTER_API_KEY": CANARY}
NODE = "R02-M1-N0-C:J12-U11"
N = 4


def compose_cfg(name):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=[f"experiment=contamination_{name}", "run_name=t"])
    return OmegaConf.to_container(cfg, resolve=True)


def write_bgl(raw, label="KERNDTLB"):
    """Six usable lines: the second half of the even ones ends in a number, of the odd in a word."""
    raw.mkdir()
    ends = [f"code {100 + i}" if i % 2 == 0 else f"unit {'abcdef'[i]}" for i in range(6)]
    contents = [f"node {i} reports {end}" for i, end in enumerate(ends)]
    contents += [contents[0], "too short", ""]
    lines = [
        f"{label} {1117838570 + i} 2005.06.03 {NODE} 2005-06-03-15.42.{i:02d}.000000 {NODE} "
        f"RAS KERNEL INFO {content}\n"
        for i, content in enumerate(contents)
    ]
    (raw / "BGL.log").write_text("".join(lines), encoding="utf-8")


def reply(content, **message):
    return {
        "provider": "DeepInfra",
        "model": "served-model",
        "choices": [{"message": {"content": content, **message}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "cost": 0.5,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


def says(completion):
    return reply(json.dumps({"completion": completion}))


class Transport:
    """Outcome i answers call i; calls past the end get a wrong completion."""

    def __init__(self, *outcomes):
        self.outcomes, self.bodies = outcomes, []

    def __call__(self, base_url, body, api_key, timeout_s):
        self.bodies.append(body)
        i = len(self.bodies) - 1
        return self.outcomes[i] if i < len(self.outcomes) else says("wrong")


@pytest.fixture
def setup(tmp_path):
    """(cfg, run_dir, run): the real BGL experiment on a small log."""
    write_bgl(tmp_path / "raw")
    cfg = compose_cfg("bgl")
    cfg["dataset"]["raw_dir"] = str(tmp_path / "raw")
    cfg["llm"]["cache_dir"] = str(tmp_path / "cache")
    cfg["llm"]["retry"].update(max_retries=0, backoff_initial_s=0)
    cfg["contamination"].update(n_lines=N, dry_run=False)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    def run(transport):
        c.run(cfg, run_dir, setup_logging(run_dir), transport=transport, env=ENV)
        lines = (run_dir / "completions.jsonl").read_text("utf-8").splitlines()
        metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
        return [json.loads(x) for x in lines], metrics

    yield cfg, run_dir, run
    log = logging.getLogger("cascadelad")
    for handler in list(log.handlers):
        handler.close()
        log.removeHandler(handler)
    log.propagate = True


def probes_of(cfg):
    v = cfg["contamination"]
    return c.select_lines(c.load_content(cfg["dataset"]), v["n_lines"], v["min_words"], v["seed"])


def test_split_line_odd_even():
    assert c.split_line("a b  c d") == ("a b", "c d")
    assert c.split_line(" a b c d e ") == ("a b", "c d e")


def test_select_reproducible_distinct_min_words():
    texts = [f"line number {i % 30} is here" for i in range(90)] + ["a b c", ""] * 20
    content = pd.Series(texts)
    first = c.select_lines(content, 30, 4, 0)
    assert first == c.select_lines(content, 30, 4, 0)
    assert first != c.select_lines(content, 30, 4, 1)
    assert len({(p.prefix, p.target) for p in first}) == 30
    assert all(f"{p.prefix} {p.target}" == texts[p.line_pos] for p in first)


def test_select_too_few_raises():
    with pytest.raises(ValueError, match="need 2 distinct lines of at least 4 words, got 1"):
        c.select_lines(pd.Series(["a b c d", "a  b c d", "a b"]), 2, 4, 0)


def test_match_whitespace_and_echoed_prefix():
    assert c.is_match("  c   d ", "a b", "c d")
    assert c.is_match("a b c d", "a b", "c d")


@pytest.mark.parametrize("answer", ["Core 12", "core 13", "core 12.", "core", "b core 12"])
def test_no_match_on_case_or_number(answer):
    assert not c.is_match(answer, "a b", "core 12")


@pytest.mark.parametrize(
    "text", ["oops", "[]", "{}", '{"completion": 3}', '{"completion": " "}', '{"completion": "a']
)
def test_parse_bad_json_is_none(text):
    assert c.parse_completion(text) is None
    assert c.parse_completion(' {"completion": "a b"} ') == "a b"


@pytest.mark.parametrize(
    ("prefix", "target", "expected"),
    [
        ("node 7 reports", "code 12", True),
        ("node 12 reports", "code 7", True),
        ("12 total. 0 critical", "interrupts, 0 microseconds", False),  # 0 can be copied
        ("rank 1", "symbol 12", True),  # 1 is not 12
        ("iar 00149f88", "dear 0075ded8", True),
        ("5 double-hummer", "alignment exceptions", False),
    ],
)
def test_has_new_number(prefix, target, expected):
    assert c.LineProbe(0, prefix, target).has_new_number is expected


def test_label_never_reaches_prompt(setup, tmp_path):
    """Other labels give the same prompts, and no label or header field shows up in them."""
    cfg, _, _ = setup
    prompts = [c.build_messages(p, cfg["contamination"]) for p in probes_of(cfg)]
    write_bgl(tmp_path / "normal", label="-")
    cfg["dataset"]["raw_dir"] = str(tmp_path / "normal")
    assert prompts == [c.build_messages(p, cfg["contamination"]) for p in probes_of(cfg)]
    assert "KERNDTLB" not in json.dumps(prompts) and NODE not in json.dumps(prompts)


def test_braces_in_log_content_are_kept(setup):
    cfg, _, _ = setup
    probe = c.LineProbe(0, "a {dataset} {prefix} {x}", "secret target")
    user = c.build_messages(probe, cfg["contamination"])[1]["content"]
    assert "<line>\na {dataset} {prefix} {x}\n</line>" in user
    assert "public BGL log dataset" in user and "secret target" not in user


def test_metrics_counts_and_threshold(setup):
    cfg, _, run = setup
    probes = probes_of(cfg)
    new = [p.has_new_number for p in probes]
    assert True in new and False in new
    hit = new.index(True)
    outcomes = [says(p.target if i == hit else "wrong") for i, p in enumerate(probes)]
    records, m = run(Transport(*outcomes))
    assert [r["match"] for r in records] == [i == hit for i in range(N)]
    assert m["exact_match"]["all"] == {"count": 1, "n": N, "rate": 1 / N}
    n = sum(new)
    assert m["exact_match"]["with_new_number"] == {"count": 1, "n": n, "rate": 1 / n}
    assert m["r7_triggered"] is True
    assert (m["n_lines"], m["format_errors"], m["upstreams"]) == (N, 0, ["DeepInfra"])
    assert (m["cost"]["calls"], m["cost"]["credits"], m["cost"]["reasoning_tokens"]) == (N, 2.0, 0)


def record(match, has_new_number):
    return {
        "match": match, "has_new_number": has_new_number, "format_error": False, "model": "m",
        "upstream": "u", "prompt_tokens": 1, "completion_tokens": 1, "reasoning_tokens": 0,
        "latency_ms": 1.0, "cost": 0.0,
    }  # fmt: skip


@pytest.mark.parametrize(("hits", "triggered"), [(4, False), (5, True)])
def test_r7_reads_new_number_lines_only_and_includes_the_limit(setup, hits, triggered):
    """5 of 100 triggers, 4 does not; matches on lines without a new number never count."""
    cfg, _, _ = setup
    stats = {"api": {"calls": 0}, "cache": {"hits": 0}}
    records = [record(i < hits, True) for i in range(100)] + [record(True, False)] * 100
    assert c.summarize(records, cfg, stats)["r7_triggered"] is triggered
    none_new = c.summarize([record(True, False)], cfg, stats)
    assert none_new["r7_triggered"] is None
    assert none_new["exact_match"]["with_new_number"] == {"count": 0, "n": 0, "rate": None}


def test_blank_or_bad_json_counts_as_no_match(setup):
    _, _, run = setup
    transport = Transport(reply(" "), reply("oops"))
    records, m = run(transport)
    assert [r["format_error"] for r in records] == [True, True, False, False]
    assert (m["format_errors"], m["exact_match"]["all"]["count"]) == (2, 0)
    assert len(transport.bodies) == N  # one call per line, no reminder


@pytest.mark.parametrize(
    ("outcome", "error"),
    [
        ({"error": {"code": 401, "message": f"bad key {CANARY}"}}, LLMHTTPError),
        (reply("x", reasoning="thinking"), ReasoningInResponseError),
    ],
)
def test_fatal_error_stops_run(setup, outcome, error):
    _, run_dir, run = setup
    transport = Transport(says("wrong"), outcome)
    with pytest.raises(error):
        run(transport)
    assert len(transport.bodies) == 2
    assert len((run_dir / "completions.jsonl").read_text("utf-8").splitlines()) == 1
    assert not (run_dir / "metrics.json").exists()
    assert "stopped after 1 of 4 lines" in (run_dir / "run.log").read_text("utf-8")


def test_resume_from_cache(setup):
    _, _, run = setup
    with pytest.raises(LLMHTTPError):
        run(Transport(says("wrong"), {"error": {"code": 401, "message": "no"}}))
    transport = Transport()
    records, m = run(transport)
    assert (len(records), len(transport.bodies)) == (N, N - 1)
    assert (m["cost"]["cache_hits_this_run"], m["cost"]["api_calls_this_run"]) == (1, N - 1)


def test_dry_run_makes_no_client(setup, monkeypatch):
    cfg, run_dir, _ = setup

    def no_client(*args, **kwargs):
        raise AssertionError("a dry run created an LLM client")

    monkeypatch.setattr(c, "LLMClient", no_client)
    cfg["contamination"]["dry_run"] = True
    c.run(cfg, run_dir, setup_logging(run_dir))
    rows = [json.loads(x) for x in (run_dir / "prompts.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == N
    assert not any(r["target"] in m["content"] for r in rows for m in r["messages"])
    assert not (run_dir / "completions.jsonl").exists()


def test_no_key_in_outputs(setup, tmp_path):
    _, _, run = setup
    run(Transport())
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert {"completions.jsonl", "metrics.json", "run.log"} <= {p.name for p in files}
    assert not [p for p in files if CANARY in p.read_text(encoding="utf-8")]


def test_experiments_compose():
    """D-06dd and D-8b3f values, the verifier's own model settings, no call unless asked for."""
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        smoke = compose("config", overrides=["experiment=verify_bgl_smoke", "run_name=t"])
    llm = OmegaConf.to_container(smoke, resolve=True)["llm"]
    for name in ("bgl", "hdfs"):
        cfg = compose_cfg(name)
        v = cfg["contamination"]
        assert (cfg["dataset"]["name"], v["dataset_label"]) == (name, name.upper())
        assert cfg["dataset"]["max_lines"] is None
        assert (v["n_lines"], v["min_words"], v["seed"], v["r7_min_rate"]) == (200, 4, 0, 0.05)
        assert v["dry_run"] is True
        assert cfg["llm"] == {k: x for k, x in llm.items() if k not in ("prompt", "verdict")}
        LLMClient(cfg["llm"], env={})


def test_script_dry_run(setup, tmp_path):
    cfg, _, _ = setup
    command = [sys.executable, "scripts/contamination_check.py", "experiment=contamination_bgl"]
    command += ["run_name=s", f"paths.runs_dir={tmp_path.as_posix()}/runs"]
    command += [f"dataset.raw_dir={Path(cfg['dataset']['raw_dir']).as_posix()}"]
    command += [f"contamination.n_lines={N}"]
    subprocess.run(command, cwd=ROOT, check=True)
    names = {p.name for p in (tmp_path / "runs" / "s").iterdir()}
    assert names == {"config.yaml", "git_commit.txt", "run.log", "prompts.jsonl", "metrics.json"}
