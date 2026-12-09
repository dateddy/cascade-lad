import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cascadelad.evaluation.aggregate import AggregationError, load_runs

IGNORE = ["seed", "run_name", "split.seed", "device", "overwrite", "paths"]


def metric_dict(f1: float) -> dict:
    return {
        "tp": 10, "fp": 5, "fn": 3, "tn": 100, "n": 118,
        "precision": 0.6, "recall": 0.7, "f1": f1, "specificity": 0.95, "mcc": 0.5,
        "flag_rate": 0.13, "f1_ci_low": f1 - 0.05, "f1_ci_high": f1 + 0.05,
        "recall_ci_low": 0.6, "recall_ci_high": 0.8, "ci_block_length": 5,
        "au_pr": 0.4, "recall_at_10": 0.5, "recall_at_20": 0.6,
    }  # fmt: skip


def baseline_metrics(f1: float = 0.05) -> dict:
    return {"test": metric_dict(f1), "threshold": 0.5, "threshold_method": "rule"}


def make_run(
    runs_dir: Path,
    name: str,
    *,
    seed: int,
    f1: float = 0.2,
    dataset: str = "hdfs",
    split: str = "chrono",
    model: str = "pca",
    threshold_method: str = "val_percentile",
    state: str = "clean",
    data: dict | None = None,
    extra: dict | None = None,
    baselines: dict | None = None,
) -> Path:
    run = runs_dir / name
    run.mkdir(parents=True)
    cfg = {
        "run_name": name,
        "seed": seed,
        "device": "cpu",
        "dataset": {"name": dataset},
        "split": {"name": split, **({"seed": seed} if split == "random" else {})},
        "model": {"name": model, **(extra or {})},
        "evaluation": {"bootstrap": {"ci_level": 0.95}},
        "paths": {"runs_dir": str(runs_dir)},
    }
    OmegaConf.save(OmegaConf.create(cfg), run / "config.yaml")
    metrics = {
        "test": metric_dict(f1),
        "threshold": 0.5,
        "threshold_method": threshold_method,
        "threshold_split": "val",
        "data": {"max_lines": None} if data is None else data,
        "baselines": baselines
        if baselines is not None
        else {"always_anomaly": baseline_metrics(0.05), "unseen_sequence": baseline_metrics(0.3)},
    }
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run / "git_commit.txt").write_text(f"abc123 {state}\n", encoding="utf-8")
    return run


def errors_of(excinfo) -> str:
    return "\n".join(excinfo.value.errors)


def test_load_runs_ok(tmp_path):
    for seed in (0, 1, 2):
        make_run(tmp_path, f"pca_s{seed}", seed=seed, f1=0.1 * (seed + 1))
    records = load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_s*"]}], IGNORE)
    assert [r.seed for r in records] == [0, 1, 2]
    first = records[0]
    assert (first.label, first.run_name, first.dataset, first.split) == (
        "PCA",
        "pca_s0",
        "hdfs",
        "chrono",
    )
    assert first.threshold_method == "val_percentile"
    assert first.test["f1"] == pytest.approx(0.1)
    assert set(first.baselines) == {"always_anomaly", "unseen_sequence"}
    assert first.ci_level == 0.95


def test_dirty_run_fails(tmp_path):
    make_run(tmp_path, "pca_s0", seed=0)
    make_run(tmp_path, "pca_s1", seed=1, state="dirty")
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_s*"]}], IGNORE)
    assert "pca_s1" in errors_of(excinfo) and "clean" in errors_of(excinfo)


def test_max_lines_set_fails(tmp_path):
    make_run(tmp_path, "pca_s0", seed=0, data={"max_lines": 100000})
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_s0"]}], IGNORE)
    assert "max_lines" in errors_of(excinfo)


def test_missing_data_key_fails(tmp_path):
    run = make_run(tmp_path, "pca_s0", seed=0)
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    del metrics["data"]
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_s0"]}], IGNORE)
    assert "max_lines" in errors_of(excinfo)


def test_missing_file_fails(tmp_path):
    run = make_run(tmp_path, "pca_s0", seed=0)
    (run / "metrics.json").unlink()
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_s0"]}], IGNORE)
    assert "metrics.json" in errors_of(excinfo)


def test_config_mismatch_in_label_fails(tmp_path):
    make_run(tmp_path, "dl_s0", seed=0, model="deeplog")
    make_run(tmp_path, "dl_s1", seed=1, model="deeplog", extra={"eos": True})
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, [{"label": "DeepLog", "runs": ["dl_s*"]}], IGNORE)
    assert "model.eos" in errors_of(excinfo)


def test_random_split_seed_is_ignored(tmp_path):
    for seed in (0, 1):
        make_run(tmp_path, f"pca_r{seed}", seed=seed, split="random")
    records = load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_r*"]}], IGNORE)
    assert len(records) == 2


def test_unmatched_glob_fails(tmp_path):
    make_run(tmp_path, "pca_s0", seed=0)
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_s0", "nothing_*"]}], IGNORE)
    assert "nothing_*" in errors_of(excinfo)


def test_run_in_two_labels_fails(tmp_path):
    make_run(tmp_path, "pca_s0", seed=0)
    methods = [{"label": "A", "runs": ["pca_s0"]}, {"label": "B", "runs": ["pca_*"]}]
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, methods, IGNORE)
    assert "pca_s0" in errors_of(excinfo)


def test_all_errors_collected(tmp_path):
    make_run(tmp_path, "pca_s0", seed=0, state="dirty")
    make_run(tmp_path, "pca_s1", seed=1, data={"max_lines": 10})
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_s*"]}], IGNORE)
    assert len(excinfo.value.errors) == 2
