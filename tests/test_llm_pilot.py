"""S8-10: the pilot mode of the verifier runner, on a small BGL log built by the real `prepare`."""

import json
import logging
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from test_llm_runner import ENV, Transport, completion, http_error

from cascadelad.data.prepare import prepare
from cascadelad.utils.run import setup_logging
from cascadelad.verifiers import runner
from cascadelad.verifiers.client import LLMHTTPError

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 4
N_WINDOWS = 50  # chronological 70/10/20: windows 0-34 train, 35-39 val, 40-49 test
KNOWN = "link card status check passed"
SESSION = "session opened for user alpha"  # in train; one other user later widens its template
WIDENED = "session opened for user <*>"
NEW_A = "fan failure"
NEW_B = "power rail voltage is now out of range"
EXPECTED = {"n_windows": 3, "new_id": 2, "widened_only": 1}


def compose_cfg(experiment):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=[f"experiment={experiment}", "run_name=t"])
    return OmegaConf.to_container(cfg, resolve=True)


def write_log(raw):
    """Val windows 36 (normal, new id), 37 (anomalous, new id) and 38 (widened) are selected."""
    contents = [[KNOWN] * WINDOW for _ in range(N_WINDOWS)]
    for w in (0, 10):
        contents[w][1] = SESSION
    contents[36][1] = NEW_A
    contents[37][2] = NEW_B
    contents[37][3] = NEW_A
    contents[38][0] = "session opened for user beta"
    node = "R02-M1-N0-C:J12-U11"
    rows = []
    for i, content in enumerate(c for window in contents for c in window):
        label = "KERNDTLB" if i // WINDOW == 37 else "-"
        time = f"2005-06-03-00.{i // 60:02d}.{i % 60:02d}.000000"
        rows.append(
            f"{label} {1117838570 + i} 2005.06.03 {node} {time} {node} RAS KERNEL INFO {content}\n"
        )
    raw.mkdir()
    (raw / "BGL.log").write_text("".join(rows), encoding="utf-8")


@pytest.fixture
def setup(tmp_path):
    """(cfg, run_dir, run): the real pilot config; run(transport, **verify) runs it."""
    write_log(tmp_path / "raw")
    cfg = compose_cfg("verify_bgl_pilot")
    cfg["dataset"].update(
        raw_dir=str(tmp_path / "raw"), grouping={"mode": "fixed", "size": WINDOW, "step": WINDOW}
    )
    cfg["parser"]["parsed_dir"] = str(tmp_path / "parsed")
    cfg["paths"]["processed_dir"] = str(tmp_path / "processed")
    cfg["llm"]["cache_dir"] = str(tmp_path / "cache")
    cfg["llm"]["retry"].update(max_retries=1, backoff_initial_s=0)
    cfg["verify"]["dry_run"] = False
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    logger = setup_logging(run_dir)
    prepare(cfg, logger)
    (parsed,) = (tmp_path / "parsed").iterdir()
    cfg["verify"]["pilot"].update(parsed_key=parsed.name, expected=dict(EXPECTED))

    def run(transport=None, **verify):
        cfg["verify"].update(verify)
        runner.run(cfg, run_dir, logger, transport=transport, env=ENV)

    yield cfg, run_dir, run
    for handler in list(logging.getLogger("cascadelad").handlers):
        handler.close()
        logging.getLogger("cascadelad").removeHandler(handler)
    logging.getLogger("cascadelad").propagate = True


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_metrics(run_dir):
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def test_s8_10_selects_every_new_template_window(setup):
    _, run_dir, run = setup
    run(Transport())
    records = read_jsonl(run_dir / "verdicts.jsonl")
    ids = [r["id"] for r in records]
    assert ids == ["w000000036", "w000000037", "w000000038"]
    assert ids == [r["id"] for r in read_jsonl(run_dir / "windows.jsonl")]
    metrics = read_metrics(run_dir)
    assert metrics["selection"] == EXPECTED
    assert metrics["mode"] == "pilot"
    assert metrics["n_windows"] == metrics["n_distinct_prompts"] == 3


def test_s8_10_count_mismatch_stops_before_any_call(setup):
    cfg, run_dir, run = setup
    cfg["verify"]["pilot"]["expected"]["n_windows"] = 4
    transport = Transport()
    with pytest.raises(ValueError, match="got .*'n_windows': 3.*expected .*'n_windows': 4"):
        run(transport)
    assert transport.bodies == []
    assert not (run_dir / "verdicts.jsonl").exists()
    assert not (run_dir / "prompts.jsonl").exists()


def test_s8_10_missing_processed_dir_names_the_prepare_run(setup, tmp_path):
    cfg, _, run = setup
    cfg["paths"]["processed_dir"] = str(tmp_path / "elsewhere")
    with pytest.raises(FileNotFoundError, match="prepare_bgl_pilot"):
        run(Transport())
    assert not (tmp_path / "elsewhere").exists()


def test_s8_7_pilot_mode_reads_no_label_column(setup, monkeypatch):
    cfg, run_dir, run = setup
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
    assert sorted(val["label"]) == [0, 0, 0, 0, 1]  # the anomalous val window is kept
    val["label"] = 1 - val["label"]
    val["line_labels"] = [[1 - int(x) for x in cell] for cell in val["line_labels"]]
    val.to_parquet(val_path, index=False)
    run(dry_run=True)
    assert (run_dir / "prompts.jsonl").read_bytes() == before


def test_s8_10_dry_run_makes_no_client(setup, monkeypatch):
    _, run_dir, run = setup

    def no_client(*args, **kwargs):
        raise AssertionError("a dry run created an LLM client")

    monkeypatch.setattr(runner, "LLMClient", no_client)
    run(dry_run=True)
    rows = read_jsonl(run_dir / "prompts.jsonl")
    metrics = read_metrics(run_dir)
    assert metrics["dry_run"] is True and metrics["selection"] == EXPECTED
    assert metrics["pilot_chars"]["n_windows"] == len(rows) == 3
    assert metrics["pilot_chars"]["total"] == sum(r["prompt_chars"] for r in rows)
    assert len(read_jsonl(run_dir / "windows.jsonl")) == 3
    assert not (run_dir / "verdicts.jsonl").exists()


def test_s8_10_resumes_from_cache(setup):
    _, run_dir, run = setup
    with pytest.raises(LLMHTTPError):
        run(Transport(completion(), http_error(402)))
    assert len(read_jsonl(run_dir / "verdicts.jsonl")) == 1
    transport = Transport()
    run(transport)
    assert len(transport.bodies) == 2
    assert len(read_jsonl(run_dir / "verdicts.jsonl")) == 3
    cost = read_metrics(run_dir)["cost"]
    assert (cost["cache_hits_this_run"], cost["api_calls_this_run"]) == (1, 2)


def test_s8_10_uses_frozen_prompt_v2():
    pilot, smoke = compose_cfg("verify_bgl_pilot"), compose_cfg("verify_bgl_smoke")
    assert pilot["llm"] == smoke["llm"]
    assert pilot["llm"]["prompt"]["version"] == "v2" and pilot["llm"]["prompt"]["frozen"] is True
    assert pilot["llm"]["extra_body"]["provider"]["only"] == ["deepinfra"]
    assert pilot["llm"]["extra_body"]["reasoning"] == {"enabled": False}
    assert pilot["verify"]["dry_run"] is True
    assert pilot["verify"]["pilot"]["split"] == "val"
    assert pilot["verify"]["pilot"]["expected"] == {
        "n_windows": 902,
        "new_id": 842,
        "widened_only": 60,
    }
    assert pilot["split"]["drop_val_anomalies"] is False
    assert pilot["split"]["drop_train_anomalies"] is True
    assert pilot["dataset"]["max_lines"] is None


def test_s8_10_windows_file_keeps_keys(setup):
    _, run_dir, run = setup
    run(dry_run=True)
    rows = read_jsonl(run_dir / "windows.jsonl")
    keys = [r["new_templates"] for r in rows]
    assert [len(k) for k in keys] == [1, 2, 1]
    assert all(text is None for window in keys[:2] for _, text in window)
    assert keys[1] == sorted(keys[1])
    assert keys[0][0] in keys[1]  # the same template has the same key in both windows
    ((_, text),) = keys[2]
    assert text == WIDENED
