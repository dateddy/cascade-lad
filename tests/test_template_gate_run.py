import json
import logging
import math
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.methods import template_gate_run
from cascadelad.methods.template_gate_run import load_period, make_fold, run

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NODE = "R02-M1-N0-C:J12-U11"
SIZE = 4
LOG = logging.getLogger("test-template-gate")


def bgl(i: int, content: str, level: str = "INFO", label: str = "-") -> str:
    day, sec = 1 + i // 20, i % 60
    stamp = f"2005-06-{day:02d}-15.42.{sec:02d}.{i:06d}"
    return (
        f"{label} 1117838570 2005.06.{day:02d} {NODE} {stamp} {NODE} RAS KERNEL {level} {content}"
    )


# window -> its one line that is not routine. Parts of 2 windows, 2 of them history.
SPECIAL = {
    1: ("disk crashed hard", "FATAL", "KERN"),  # anomalous history: its template stays new
    4: ("disk crashed hard", "FATAL", "KERN"),
    5: ("cache parity problem corrected fine", "FATAL", "-"),
    6: ("fan speed changed slowly today", "INFO", "-"),
    7: ("job aborted by user command", "INFO", "-"),
    8: ("disk crashed hard", "FATAL", "KERN"),
    9: ("fan speed changed slowly today", "INFO", "-"),  # known by now
}
N_WINDOWS = 12


def make_cfg(tmp_path: Path, name="template_gate_bgl_folds", **tg) -> dict:
    lines = []
    for w in range(N_WINDOWS):
        block = [bgl(w * SIZE + j, "heartbeat ok all good here") for j in range(SIZE)]
        if w in SPECIAL:
            text, level, label = SPECIAL[w]
            block[2] = bgl(w * SIZE + 2, text, level, label)
        lines += block
    (tmp_path / "BGL.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        cfg = compose("config", overrides=[f"experiment={name}", "run_name=x"])
    cfg = OmegaConf.to_container(cfg, resolve=False)
    cfg.pop("hydra", None)
    cfg = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
    cfg["dataset"].update(raw_dir=str(tmp_path), grouping={"mode": "fixed", "size": 4, "step": 4})
    cfg["parser"]["parsed_dir"] = str(tmp_path / "parsed")
    for model in cfg["template_gate"]["models"].values():
        model["cache_dir"] = str(tmp_path / "cache")
    cfg["template_gate"].update(limit=10, folds={"n_parts": 5, "n_history": 2}, **tg)
    cfg["evaluation"]["bootstrap"]["n_resamples"] = 50
    return cfg


class FakeModel:
    """Says A for a line that holds one of `faults`, else B."""

    def __init__(self, *faults):
        self.faults, self.asked = faults, []

    def __call__(self, base_url, body, api_key, timeout_s):
        line = body["messages"][1]["content"].rsplit("Message: ", 1)[1]
        self.asked.append(line)
        p = 0.9 if any(f in line for f in self.faults) else 0.2
        top = [{"token": t, "logprob": math.log(q)} for t, q in (("A", p), ("B", 1 - p))]
        return {
            "choices": [
                {"message": {"content": "A"}, "logprobs": {"content": [{"top_logprobs": top}]}}
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1},
        }


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER_KEY", "local")


def run_dir(tmp_path: Path, name: str = "run") -> Path:
    out = tmp_path / name
    out.mkdir()
    return out


def models():
    return {"main": FakeModel("crashed", "parity"), "second": FakeModel("crashed")}


def test_run_end_to_end_on_a_small_log(tmp_path):
    fakes, out = models(), run_dir(tmp_path)
    metrics = run(make_cfg(tmp_path), out, LOG, fakes)

    pred = pd.read_parquet(out / "predictions.parquet").set_index("window")
    assert pred.index.tolist() == [4, 5, 6, 7, 8, 9]
    flagged = {
        rule: pred.index[pred[rule] == 1].tolist() for rule in pred.columns if rule != "fold"
    }
    assert flagged["routing"] == [4, 5, 6, 7, 8]  # 9 repeats the template of 6, normal by then
    assert flagged["keyword"] == [7]
    assert flagged["severity"] == [4, 5, 8]
    assert flagged["none"] == [4, 5, 8]
    assert flagged["two_models"] == [4, 5, 8]  # (0.9 + 0.2) / 2 beats 0.45
    assert flagged["llm_severity"] == [4, 5, 8]
    row = metrics["rows"]["llm_severity"]
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (2, 1, 0, 3)
    assert metrics["templates"]["llm_severity"] == {"tp": 2, "fp": 1, "fn": 0, "tn": 2}
    wrong = metrics["damage"]["llm_severity"]
    assert [(w["kind"], w["windows"], w["line"]) for w in wrong] == [
        ("false alarm", 1, "cache parity problem corrected fine")
    ]
    assert json.loads((out / "metrics.json").read_text())["spans"] == [[4, 6], [6, 8], [8, 10]]

    # A template is asked about once, although it is new in two folds.
    assert sorted(fakes["second"].asked) == sorted(
        {"disk crashed hard", "cache parity problem corrected fine",
         "fan speed changed slowly today", "job aborted by user command"}
    )  # fmt: skip


def test_second_run_calls_no_model(tmp_path):
    cfg = make_cfg(tmp_path)
    first = run(cfg, run_dir(tmp_path), LOG, models())
    again = models()
    second = run(cfg, run_dir(tmp_path, "again"), LOG, again)
    assert not again["main"].asked and not again["second"].asked
    assert first["rows"].keys() == second["rows"].keys()
    assert first["paired_f1"] == second["paired_f1"]


def test_evidence_holds_every_labelled_line_and_changes_nothing_else(tmp_path):
    plain, stored = run_dir(tmp_path), run_dir(tmp_path, "stored")
    first = run(make_cfg(tmp_path), plain, LOG, models())
    second = run(make_cfg(tmp_path, store_evidence=True), stored, LOG, models())
    assert first["rows"]["none"] == pytest.approx(second["rows"]["none"], nan_ok=True)
    assert not (plain / "evidence.parquet").exists()
    lines = pd.read_parquet(stored / "evidence.parquet")
    # The special line of windows 4 to 8 is new; window 9 repeats a template that is known by then.
    assert lines["line_pos"].tolist() == [w * SIZE + 2 for w in (4, 5, 6, 7, 8)]
    assert lines["window"].tolist() == [4, 5, 6, 7, 8]
    assert lines["anomalous"].tolist() == [True, False, False, False, True]
    assert lines["severe"].tolist() == [True, True, False, False, True]
    assert lines["template_id"].notna().all()


def test_evidence_keeps_an_anomalous_line_of_a_known_template(tmp_path):
    cfg = make_cfg(tmp_path)
    path = tmp_path / "BGL.log"
    lines = path.read_text().splitlines()
    lines[9 * SIZE + 2] = "KERN" + lines[9 * SIZE + 2][1:]
    path.write_text("\n".join(lines) + "\n")
    cfg["template_gate"]["store_evidence"] = True
    run(cfg, run_dir(tmp_path), LOG, models())
    last = pd.read_parquet(tmp_path / "run" / "evidence.parquet").iloc[-1]
    assert last["window"] == 9 and last["anomalous"] and pd.isna(last["template_id"])


def test_evidence_and_answers_only_exclude_each_other(tmp_path):
    cfg = answers_cfg(tmp_path)
    cfg["template_gate"]["store_evidence"] = True
    with pytest.raises(ValueError, match="store_evidence"):
        run(cfg, run_dir(tmp_path), LOG, models())


def test_window_after_the_limit_is_never_read(tmp_path):
    cfg = make_cfg(tmp_path)
    period = load_period(cfg["dataset"], 10)
    assert len(period.window_labels) == 10 and len(period.line_labels) == 10 * SIZE
    before = run(cfg, run_dir(tmp_path), LOG, models())
    # Flip every label after the limit: nothing may change.
    path = tmp_path / "BGL.log"
    lines = path.read_text().splitlines()
    lines[10 * SIZE :] = [line.replace("- 1117", "KERN 1117", 1) for line in lines[10 * SIZE :]]
    path.write_text("\n".join(lines) + "\n")
    after = run(cfg, run_dir(tmp_path, "after"), LOG, models())
    assert before["rows"].keys() == after["rows"].keys()
    for rule, row in before["rows"].items():
        assert {k: v for k, v in row.items() if v == v} == {
            k: v for k, v in after["rows"][rule].items() if v == v
        }


def test_known_templates_come_only_from_earlier_normal_windows(tmp_path):
    cfg = make_cfg(tmp_path)
    period = load_period(cfg["dataset"], 10)
    parsed, _ = template_gate_run.parse_lines(period.content, cfg["parser"], None)
    fold = make_fold(period, parsed, cfg["vocab"], (4, 6), 1)
    asked = [period.content[p[0]] for p in fold.asked.values()]
    # window 1 holds the crash before the span, but it is anomalous
    assert asked == ["disk crashed hard", "cache parity problem corrected fine"]
    later = make_fold(period, parsed, cfg["vocab"], (8, 10), 1)
    assert [period.content[p[0]] for p in later.asked.values()] == ["disk crashed hard"]


@pytest.mark.parametrize(
    "tg, message",
    [
        ({"start": 4}, "exactly one"),
        ({"rules": ["none", "nonsense"]}, "unknown rules"),
        ({"limit": 13}, "limit must be"),
        ({"answers_only": True}, "needs known_until"),
        ({"known_until": 5}, "known_until must be"),
    ],
)
def test_bad_config_raises(tmp_path, tg, message):
    cfg = make_cfg(tmp_path)
    cfg["template_gate"].update(tg)
    with pytest.raises(ValueError, match=message):
        run(cfg, run_dir(tmp_path), LOG, models())


def answers_cfg(tmp_path):
    """Windows 6-11 are the test split, windows 0-3 the training period."""
    cfg = make_cfg(tmp_path)
    cfg["template_gate"].update(folds=None, start=6, limit=None, known_until=4, answers_only=True)
    return cfg


def test_answers_only_keeps_no_label_after_the_training_period(tmp_path):
    cfg, out = answers_cfg(tmp_path), run_dir(tmp_path)
    period = load_period(cfg["dataset"], None, 4)
    assert len(period.window_labels) == 4 and len(period.line_labels) == 4 * SIZE
    assert len(period.days) == N_WINDOWS
    metrics = run(cfg, out, LOG, models())
    assert "rows" not in metrics and "damage" not in metrics
    assert metrics["templates"] == 3  # window 6, 7 and 8; 9 repeats the template of 6
    assert sorted(p.name for p in out.iterdir()) == [
        "answers.parquet", "metrics.json", "predictions.parquet",
    ]  # fmt: skip


def test_answers_only_does_not_depend_on_later_labels(tmp_path):
    cfg = answers_cfg(tmp_path)
    run(cfg, run_dir(tmp_path), LOG, models())
    path = tmp_path / "BGL.log"
    lines = path.read_text().splitlines()
    lines[4 * SIZE :] = [
        "KERN" + line[1:] if line.startswith("- ") else "-" + line[4:] for line in lines[4 * SIZE :]
    ]
    path.write_text("\n".join(lines) + "\n")
    run(cfg, run_dir(tmp_path, "flipped"), LOG, models())
    before, after = (pd.read_parquet(tmp_path / d / "answers.parquet") for d in ("run", "flipped"))
    pd.testing.assert_frame_equal(before, after)
    stored, flipped = (
        pd.read_parquet(tmp_path / d / "predictions.parquet") for d in ("run", "flipped")
    )
    pd.testing.assert_frame_equal(stored, flipped)


def test_stored_answers_serve_the_evaluation(tmp_path):
    cfg = answers_cfg(tmp_path)
    run(cfg, run_dir(tmp_path), LOG, models())
    cfg["template_gate"]["answers_only"] = False
    fakes = models()
    metrics = run(cfg, run_dir(tmp_path, "scored"), LOG, fakes)
    assert not fakes["main"].asked and not fakes["second"].asked
    assert metrics["rows"]["routing"]["tp"] == 1  # window 8
    stored, scored = (
        pd.read_parquet(tmp_path / d / "predictions.parquet") for d in ("run", "scored")
    )
    pd.testing.assert_frame_equal(stored, scored)


def test_known_until_ignores_templates_between_it_and_the_span(tmp_path):
    cfg = make_cfg(tmp_path)
    period = load_period(cfg["dataset"], 10)
    parsed, _ = template_gate_run.parse_lines(period.content, cfg["parser"], None)
    fan = "fan speed changed slowly today"  # normal window 6
    asked = [make_fold(period, parsed, cfg["vocab"], (8, 10), 1, until) for until in (None, 6)]
    assert [fan in [period.content[p[0]] for p in f.asked.values()] for f in asked] == [False, True]


def test_a2prime_knows_a_template_seen_in_an_anomalous_window(tmp_path):
    cfg = make_cfg(tmp_path)
    period = load_period(cfg["dataset"], 10)
    parsed, _ = template_gate_run.parse_lines(period.content, cfg["parser"], None)
    fold = make_fold(period, parsed, cfg["vocab"], (4, 6), 1, None, False)
    # window 1 holds the crash; under A2 it is asked about again
    asked = [period.content[p[0]] for p in fold.asked.values()]
    assert asked == ["cache parity problem corrected fine"]


def test_a2prime_predictions_do_not_depend_on_any_label(tmp_path):
    cfg = make_cfg(tmp_path, drop_known_anomalies=False)
    run(cfg, run_dir(tmp_path), LOG, models())
    path = tmp_path / "BGL.log"
    lines = path.read_text().splitlines()
    flipped = ["KERN" + x[1:] if x.startswith("- ") else "-" + x[4:] for x in lines]
    path.write_text("\n".join(flipped) + "\n")
    run(cfg, run_dir(tmp_path, "flipped"), LOG, models())
    for name in ("answers.parquet", "predictions.parquet"):
        before, after = (pd.read_parquet(tmp_path / d / name) for d in ("run", "flipped"))
        pd.testing.assert_frame_equal(before, after)


def test_default_still_drops_anomalous_history(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cfg["template_gate"]["drop_known_anomalies"] is True
    run(cfg, run_dir(tmp_path), LOG, models())
    cfg["template_gate"]["drop_known_anomalies"] = False
    run(cfg, run_dir(tmp_path, "a2prime"), LOG, models())
    asked = [len(pd.read_parquet(tmp_path / d / "answers.parquet")) for d in ("run", "a2prime")]
    assert asked[0] > asked[1]


@pytest.mark.parametrize("name", ["template_gate_bgl_folds", "template_gate_bgl_val"])
def test_bgl_configs_never_reach_the_test_split(name):
    """The BGL test labels stay closed until the user opens them (D-c84d)."""
    first_test_window = 33235 + 4747  # floor(0.7 n) and floor(0.1 n) of 47,479 windows
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        cfg = compose("config", overrides=[f"experiment={name}", "run_name=x"])
    assert cfg.template_gate.limit <= first_test_window


def test_bgl_test_config_only_stores_answers():
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        cfg = compose(
            "config", overrides=["experiment=template_gate_bgl_test_answers", "run_name=x"]
        )
    assert cfg.template_gate.answers_only is True
    assert cfg.template_gate.known_until == 33235


def _gate_config(name: str) -> dict:
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        cfg = compose("config", overrides=[f"experiment={name}", "run_name=x"])
    return OmegaConf.to_container(cfg, resolve=False)


@pytest.mark.parametrize("name", ["folds", "val", "test_answers"])
def test_a2prime_configs_differ_only_in_the_history(name):
    a2, a2prime = (_gate_config(f"template_gate_bgl_{name}{end}") for end in ("", "_a2prime"))
    assert a2["template_gate"].pop("drop_known_anomalies") is True
    assert a2prime["template_gate"].pop("drop_known_anomalies") is False
    for cfg in (a2, a2prime):
        cfg.pop("note"), cfg["template_gate"].pop("name")
    assert a2 == a2prime


def test_a2prime_test_config_only_stores_answers():
    gate = _gate_config("template_gate_bgl_test_answers_a2prime")["template_gate"]
    assert gate["answers_only"] is True and gate["known_until"] == 33235
