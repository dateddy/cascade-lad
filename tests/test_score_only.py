"""D7-0: score-only path. Load best.pt from an earlier run and score without training."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cascadelad.data.vocab import Vocab
from cascadelad.detectors.base import Detector
from cascadelad.detectors.deeplog import DeepLogDetector
from cascadelad.methods.detector_only import strip_labels
from cascadelad.methods.pipeline import check_end_token, run_pipeline
from cascadelad.utils.run import setup_logging

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
N_FEATURES = 8


def load_cfg(*overrides: str) -> dict:
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(
            config_name="config",
            overrides=["experiment=deeplog_hdfs_dev", "run_name=t", *overrides],
        )
    plain = OmegaConf.to_container(cfg, resolve=True)
    plain["model"]["training"]["max_epochs"] = 2
    plain["model"]["history"] = 3
    return plain


def split(sequences, labels, start) -> pd.DataFrame:
    n = len(sequences)
    return pd.DataFrame(
        {
            "group_id": [f"g{start + i}" for i in range(n)],
            "event_ids": sequences,
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
            "label": labels,
            "line_labels": [[0] * len(s) for s in sequences],
            "line_pos": [list(range(len(s))) for s in sequences],
        }
    )


def make_splits():
    def normal(n, start):
        return split([[2, 3, 4, 5] * 3] * n, [0] * n, start)

    test_seqs = [[2, 3, 4, 5] * 3] * 20 + [[2, 3, 1, 5], [1, 1], [2, 3, 4, 1]]
    return {
        "train": normal(30, 0),
        "val": normal(10, 1000),
        "test": split(test_seqs, [0] * 20 + [1] * 3, 2000),
    }


def run_in(run_dir: Path, cfg: dict, vocab_path: Path | None = None) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(run_dir)
    try:
        return run_pipeline(cfg, make_splits(), N_FEATURES, logger, run_dir, vocab_path=vocab_path)
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


@pytest.fixture
def source(tmp_path):
    """A trained run dir with the config.yaml a real run writes."""
    cfg = load_cfg()
    src = tmp_path / "source"
    run_in(src, cfg)
    OmegaConf.save(OmegaConf.create(cfg), src / "config.yaml")
    return src, cfg


def score_only_cfg(cfg: dict, src: Path, **model) -> dict:
    out = copy.deepcopy(cfg)
    out["score_from"] = str(src)
    out["model"].update(model)
    return out


def test_d7_0_score_only_scores_bit_identical(source, tmp_path):
    """D7-0: reloading best.pt and scoring reproduces scores.parquet exactly."""
    src, cfg = source
    dst = tmp_path / "score_only"
    run_in(dst, score_only_cfg(cfg, src))
    a = pd.read_parquet(src / "scores.parquet")
    b = pd.read_parquet(dst / "scores.parquet")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert np.array_equal(a["score_deeplog"].to_numpy(), b["score_deeplog"].to_numpy())
    ma = json.loads((src / "metrics.json").read_text(encoding="utf-8"))
    mb = json.loads((dst / "metrics.json").read_text(encoding="utf-8"))

    def drop_timing(node):
        if isinstance(node, dict):
            return {k: drop_timing(v) for k, v in node.items() if k != "infer_ms_per_window"}
        return node

    assert drop_timing(ma) == drop_timing(mb)


def test_d7_0_score_only_does_not_train(source, tmp_path):
    """D7-0: a score-only run writes no checkpoints or history and logs no epoch."""
    src, cfg = source
    dst = tmp_path / "score_only"
    run_in(dst, score_only_cfg(cfg, src))
    assert not (dst / "checkpoints").exists()
    assert not (dst / "history.csv").exists()
    log = (dst / "run.log").read_text(encoding="utf-8")
    assert "score_from" in log
    assert "epoch 1 " not in log


def test_d7_0_load_checkpoint_unit(source):
    """D7-0: a fresh DeepLogDetector given best.pt scores the same windows bit-identically."""
    src, cfg = source
    test = strip_labels(make_splits()["test"])
    fresh = DeepLogDetector(cfg["model"], N_FEATURES)
    info = fresh.load_checkpoint(src / "checkpoints" / "best.pt")
    assert info["best_epoch"] in (1, 2)
    again = DeepLogDetector(cfg["model"], N_FEATURES)
    again.load_checkpoint(src / "checkpoints" / "best.pt")
    assert np.array_equal(fresh.score(test), again.score(test))
    scores = pd.read_parquet(src / "scores.parquet")
    saved = scores[scores["split"] == "test"]["score_deeplog"].to_numpy()
    assert np.array_equal(fresh.score(test), saved)


def test_d7_0_window_score_may_differ(source, tmp_path):
    """D7-0: window_score may differ from the source run; count_outside_topg = n_outside_topg."""
    src, cfg = source
    dst = tmp_path / "score_only"
    run_in(dst, score_only_cfg(cfg, src, window_score="count_outside_topg"))
    a = pd.read_parquet(src / "scores.parquet")
    b = pd.read_parquet(dst / "scores.parquet")
    assert np.array_equal(b["score_deeplog"].to_numpy(), a["n_outside_topg"].to_numpy(float))


def test_d7_0_rejects_config_mismatch(source, tmp_path):
    """D7-0: a model or seed that differs from the source run is refused, naming the key."""
    src, cfg = source
    bad_model = score_only_cfg(cfg, src, history=4)
    with pytest.raises(ValueError, match=r"model\.history"):
        run_in(tmp_path / "a", bad_model)
    bad_seed = score_only_cfg(cfg, src)
    bad_seed["seed"] = cfg["seed"] + 1
    with pytest.raises(ValueError, match="seed"):
        run_in(tmp_path / "b", bad_seed)


def test_d7_0_missing_checkpoint(tmp_path):
    """D7-0: score_from pointing at a dir without config.yaml / best.pt fails loudly."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        run_in(tmp_path / "out", score_only_cfg(load_cfg(), empty))


def test_d7_0_base_detector_has_no_checkpoint():
    """D7-0: a detector that does not override load_checkpoint cannot be used score-only."""

    class Dummy(Detector):
        def fit(self, train, val=None):
            pass

        def score(self, windows):
            return np.zeros(len(windows))

    with pytest.raises(NotImplementedError, match="Dummy"):
        Dummy().load_checkpoint(Path("x.pt"))


def test_d7_0_config_keys():
    """D7-0 / D7-1: score_from defaults to null; the outside_topg experiment points at seed k."""
    assert load_cfg()["score_from"] is None
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        cfg = compose(
            config_name="config",
            overrides=["experiment=deeplog_bgl_outside_topg", "seed=1", "run_name=t"],
        )
    plain = OmegaConf.to_container(cfg, resolve=True)
    assert plain["score_from"] == "runs/2026-12-10_bgl_deeplog_chrono_seed1"
    assert plain["model"]["window_score"] == "count_outside_topg"


def test_fixed_window_rejects_end_token(tmp_path):
    """D-a402: the end of a fixed window is artificial, so end_token=true is refused."""
    cfg = load_cfg()
    cfg["dataset"]["grouping"] = {"mode": "fixed", "size": 100, "step": 100}
    assert cfg["model"]["end_token"] is True
    with pytest.raises(ValueError) as err:
        run_in(tmp_path / "run", cfg)
    assert "dataset.grouping.mode" in str(err.value)
    assert "model.end_token" in str(err.value)
    assert not (tmp_path / "run" / "metrics.json").exists()


def test_fixed_window_accepts_model_without_end_token():
    """PCA on BGL has no end_token key; DeepLog with end_token=false and sessions also pass."""
    fixed = {"grouping": {"mode": "fixed"}}
    check_end_token({"dataset": fixed, "model": {"name": "pca"}})
    check_end_token({"dataset": fixed, "model": {"name": "deeplog", "end_token": False}})
    session = {"grouping": {"mode": "session"}}
    check_end_token({"dataset": session, "model": {"name": "deeplog", "end_token": True}})


# Written out by hand, not taken from SCORE_FROM_KEYS: dropping a key there must fail a test.
@pytest.mark.parametrize(
    ("key", "changed"),
    [
        ("seed", 12345),
        ("dataset", {"max_lines": 7}),
        ("parser", {"fit_on": "changed"}),
        ("split", {"mode": "changed"}),
        ("vocab", {"min_count": 12345}),
    ],
)
def test_score_from_rejects_each_key(source, tmp_path, key, changed):
    """D7-0: a run that differs from its source in this one key only is refused, naming it."""
    src, cfg = source
    bad = score_only_cfg(cfg, src)
    if isinstance(changed, dict):
        assert set(changed) <= set(bad[key])  # a real config key, not a new one
        bad[key].update(changed)
    else:
        bad[key] = changed
    assert bad[key] != cfg[key]
    with pytest.raises(ValueError, match=rf"(?m)^  {key}: "):
        run_in(tmp_path / "out", bad)
    assert not (tmp_path / "out" / "metrics.json").exists()


def write_vocab(path: Path, *tokens: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Vocab.build([tokens], {"pad_token": "<PAD>", "unk_token": "<UNK>", "min_count": 1}).to_json(
        path
    )
    return path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_vocab_hash_written(tmp_path):
    """Every new run stores the sha256 of its vocab.json."""
    vocab = write_vocab(tmp_path / "processed" / "vocab.json", "a", "b")
    run_in(tmp_path / "run", load_cfg(), vocab)
    saved = (tmp_path / "run" / "vocab_sha256.txt").read_text(encoding="utf-8").strip()
    assert saved == file_sha256(vocab)


def test_vocab_hash_match(source, tmp_path):
    src, cfg = source
    vocab = write_vocab(tmp_path / "processed" / "vocab.json", "a", "b")
    (src / "vocab_sha256.txt").write_text(file_sha256(vocab) + "\n", encoding="utf-8")
    dst = tmp_path / "score_only"
    run_in(dst, score_only_cfg(cfg, src), vocab)
    assert (dst / "scores.parquet").is_file()
    assert (dst / "vocab_sha256.txt").read_text(encoding="utf-8").strip() == file_sha256(vocab)
    assert "WARNING" not in (dst / "run.log").read_text(encoding="utf-8")


def test_vocab_hash_mismatch(source, tmp_path):
    """Same config, same vocab size, other templates: refused before anything is scored."""
    src, cfg = source
    old = write_vocab(tmp_path / "old" / "vocab.json", "a", "b")
    new = write_vocab(tmp_path / "new" / "vocab.json", "a", "c")
    (src / "vocab_sha256.txt").write_text(file_sha256(old) + "\n", encoding="utf-8")
    dst = tmp_path / "score_only"
    with pytest.raises(ValueError, match="vocab") as err:
        run_in(dst, score_only_cfg(cfg, src), new)
    assert file_sha256(old) in str(err.value)
    assert file_sha256(new) in str(err.value)
    for name in ("vocab_sha256.txt", "metrics.json", "scores.parquet"):
        assert not (dst / name).exists()


def test_vocab_hash_missing_in_source_warns(source, tmp_path):
    """Stage 7 runs have no stored hash: warn, then score as usual."""
    src, cfg = source
    assert not (src / "vocab_sha256.txt").exists()
    vocab = write_vocab(tmp_path / "processed" / "vocab.json", "a", "b")
    dst = tmp_path / "score_only"
    run_in(dst, score_only_cfg(cfg, src), vocab)
    log = (dst / "run.log").read_text(encoding="utf-8")
    assert "WARNING" in log and "vocab_sha256.txt" in log
    assert (dst / "scores.parquet").is_file()
    assert (dst / "vocab_sha256.txt").is_file()
