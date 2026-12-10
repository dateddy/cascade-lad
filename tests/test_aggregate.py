import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cascadelad.evaluation.aggregate import (
    AggregationError,
    aggregate,
    collect_baselines,
    group_runs,
    load_runs,
)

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
    dedup: bool = False,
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
    if dedup:  # D-8293: the dedup view of the primary method and of every baseline
        metrics["test_dedup"] = {**metric_dict(0.9), "n_sessions": 7, "n_anomalies": 3}
        for entry in metrics["baselines"].values():
            entry["test_dedup"] = {**metric_dict(0.7), "n_sessions": 7, "n_anomalies": 3}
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


def test_one_label_may_span_datasets(tmp_path):
    for seed in (0, 1):
        make_run(tmp_path, f"hdfs_s{seed}", seed=seed, dataset="hdfs")
        make_run(tmp_path, f"bgl_s{seed}", seed=seed, dataset="bgl")
    methods = [{"label": "PCA", "runs": ["hdfs_s*", "bgl_s*"]}]
    records = load_runs(tmp_path, methods, IGNORE)
    assert sorted({r.dataset for r in records}) == ["bgl", "hdfs"]


def test_config_mismatch_within_dataset_still_fails_across_datasets(tmp_path):
    make_run(tmp_path, "hdfs_s0", seed=0, dataset="hdfs")
    make_run(tmp_path, "hdfs_s1", seed=1, dataset="hdfs", extra={"n_components": 3})
    make_run(tmp_path, "bgl_s0", seed=0, dataset="bgl")
    methods = [{"label": "PCA", "runs": ["hdfs_s*", "bgl_s*"]}]
    with pytest.raises(AggregationError) as excinfo:
        load_runs(tmp_path, methods, IGNORE)
    assert "hdfs_s1" in errors_of(excinfo) and "bgl_s0" not in errors_of(excinfo)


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


def load_three(tmp_path, label="PCA", prefix="pca", seeds=(0, 1, 2), **kwargs):
    for seed in seeds:
        make_run(tmp_path, f"{prefix}_s{seed}", seed=seed, f1=0.1 * (seed + 1), **kwargs)
    return [{"label": label, "runs": [f"{prefix}_s*"]}]


def test_three_seeds_grouped(tmp_path):
    records = load_runs(tmp_path, load_three(tmp_path), IGNORE)
    groups = group_runs(records, min_seeds=3)
    assert list(groups) == [("hdfs", "chrono", "val_percentile")]
    runs = groups[("hdfs", "chrono", "val_percentile")]["PCA"]
    assert [r.seed for r in runs] == [0, 1, 2]


def test_two_seeds_fails(tmp_path):
    records = load_runs(tmp_path, load_three(tmp_path, seeds=(0, 1)), IGNORE)
    with pytest.raises(AggregationError) as excinfo:
        group_runs(records, min_seeds=3)
    assert "PCA" in errors_of(excinfo) and "2 seed" in errors_of(excinfo)


def test_duplicate_seed_fails(tmp_path):
    methods = load_three(tmp_path)
    make_run(tmp_path, "pca_again_s2", seed=2)
    methods[0]["runs"].append("pca_again_s2")
    records = load_runs(tmp_path, methods, IGNORE)
    with pytest.raises(AggregationError) as excinfo:
        group_runs(records, min_seeds=3)
    assert "seed 2" in errors_of(excinfo)


def test_seed_sets_differ_fails(tmp_path):
    methods = load_three(tmp_path)
    methods += load_three(tmp_path, label="DeepLog", prefix="dl", seeds=(0, 1, 3), model="deeplog")
    records = load_runs(tmp_path, methods, IGNORE)
    with pytest.raises(AggregationError) as excinfo:
        group_runs(records, min_seeds=3)
    assert "seeds differ" in errors_of(excinfo)


def test_eos_variant_kept_apart(tmp_path):
    methods = load_three(tmp_path, label="DeepLog", prefix="dl", model="deeplog")
    methods += load_three(
        tmp_path, label="DeepLog+eos", prefix="dleos", model="deeplog", extra={"eos": True}
    )
    groups = group_runs(load_runs(tmp_path, methods, IGNORE), min_seeds=3)
    table = groups[("hdfs", "chrono", "val_percentile")]
    assert list(table) == ["DeepLog", "DeepLog+eos"]
    assert all(len(runs) == 3 for runs in table.values())


def test_threshold_methods_make_separate_tables(tmp_path):
    methods = load_three(tmp_path)
    methods += load_three(tmp_path, label="PCA flag", prefix="pcaf", threshold_method="flag_rate")
    groups = group_runs(load_runs(tmp_path, methods, IGNORE), min_seeds=3)
    assert set(groups) == {
        ("hdfs", "chrono", "val_percentile"),
        ("hdfs", "chrono", "flag_rate"),
    }


def test_baselines_deduplicated(tmp_path):
    methods = load_three(tmp_path)
    methods += load_three(tmp_path, label="DeepLog", prefix="dl", model="deeplog")
    baselines = collect_baselines(load_runs(tmp_path, methods, IGNORE))
    assert list(baselines) == [("hdfs", "chrono")]
    table = baselines[("hdfs", "chrono")]
    assert list(table) == ["always_anomaly", "unseen_sequence"]
    assert [run["f1"] for run in table["always_anomaly"]] == [0.05]


def test_baselines_vary_by_seed_kept_per_seed(tmp_path):
    for seed in (0, 1, 2):
        make_run(
            tmp_path,
            f"pca_r{seed}",
            seed=seed,
            split="random",
            baselines={"always_anomaly": baseline_metrics(0.01 * (seed + 1))},
        )
    records = load_runs(tmp_path, [{"label": "PCA", "runs": ["pca_r*"]}], IGNORE)
    runs = collect_baselines(records)[("hdfs", "random")]["always_anomaly"]
    assert [run["f1"] for run in runs] == pytest.approx([0.01, 0.02, 0.03])


def test_baselines_conflict_fails(tmp_path):
    methods = load_three(tmp_path)
    make_run(tmp_path, "dl_s0", seed=0, model="deeplog",
             baselines={"always_anomaly": baseline_metrics(0.06),
                        "unseen_sequence": baseline_metrics(0.3)})  # fmt: skip
    methods.append({"label": "DeepLog", "runs": ["dl_s0"]})
    with pytest.raises(AggregationError) as excinfo:
        collect_baselines(load_runs(tmp_path, methods, IGNORE))
    assert "always_anomaly" in errors_of(excinfo) and "seed 0" in errors_of(excinfo)


def test_baselines_missing_in_one_run_fails(tmp_path):
    methods = load_three(tmp_path)
    make_run(tmp_path, "dl_s0", seed=0, model="deeplog",
             baselines={"always_anomaly": baseline_metrics(0.05)})  # fmt: skip
    methods.append({"label": "DeepLog", "runs": ["dl_s0"]})
    with pytest.raises(AggregationError) as excinfo:
        collect_baselines(load_runs(tmp_path, methods, IGNORE))
    assert "unseen_sequence" in errors_of(excinfo)


def test_baselines_with_nan_metric_still_deduplicated(tmp_path):
    nan_baseline = baseline_metrics(0.05)
    nan_baseline["test"]["au_pr"] = float("nan")
    methods = []
    for prefix, model in (("pca", "pca"), ("dl", "deeplog")):
        for seed in (0, 1, 2):
            make_run(tmp_path, f"{prefix}_s{seed}", seed=seed, model=model,
                     baselines={"always_anomaly": nan_baseline})  # fmt: skip
        methods.append({"label": prefix, "runs": [f"{prefix}_s*"]})
    table = collect_baselines(load_runs(tmp_path, methods, IGNORE))[("hdfs", "chrono")]
    assert len(table["always_anomaly"]) == 1


def write_reported(path: Path, dataset: str, entries: list[dict]) -> Path:
    OmegaConf.save(OmegaConf.create({"dataset": dataset, "reported": entries}), path)
    return path


def agg_cfg(tmp_path, methods, reported_files=()) -> dict:
    return {
        "runs_dir": str(tmp_path / "runs"),
        "output_dir": str(tmp_path / "out"),
        "min_seeds": 3,
        "decimals": 4,
        "std_ddof": 1,
        "ignore_config_keys": IGNORE,
        "reported_files": [str(p) for p in reported_files],
        "methods": methods,
    }


def write_tables(tmp_path, methods=None, reported_files=()) -> str:
    runs = tmp_path / "runs"
    if methods is None:
        methods = load_three(runs)
    paths = aggregate(agg_cfg(tmp_path, methods, reported_files))
    assert paths == [tmp_path / "out" / "hdfs.md"]
    return paths[0].read_text(encoding="utf-8")


def row(text: str, method: str) -> list[str]:
    for line in text.splitlines():
        if line.startswith(f"| {method} |"):
            return [cell.strip() for cell in line.strip("|").split("|")]
    raise AssertionError(f"no row for {method}")


def test_mean_std_values(tmp_path):
    text = write_tables(tmp_path)
    cells = row(text, "PCA")
    assert cells[3] == "0.2000 ± 0.1000"  # method, P, R, F1
    assert cells[1] == "0.6000 ± 0.0000"


def test_au_pr_and_recall_at_columns_present(tmp_path):
    text = write_tables(tmp_path)
    header = next(line for line in text.splitlines() if line.startswith("| method | P |"))
    assert "| F1 |" in header and "| AU-PR |" in header
    assert "| R@10% |" in header and "| R@20% |" in header


def test_header_dataset_split_seeds_threshold(tmp_path):
    text = write_tables(tmp_path)
    assert "dataset: hdfs | split: chrono | seeds: 0,1,2 | threshold: val_percentile" in text
    assert "dataset: hdfs | split: chrono | seeds: 0,1,2 | threshold: rule" in text


def test_baseline_rows_single_value(tmp_path):
    text = write_tables(tmp_path)
    assert row(text, "always_anomaly")[3] == "0.0500"
    assert row(text, "unseen_sequence")[3] == "0.3000"


def test_reported_rows_separate_not_averaged(tmp_path):
    entry = {"method": "PaperA", "source": "A et al. 2020, Table 3", "split": "random 80/20",
             "metrics": {"f1": 0.99}}  # fmt: skip
    hdfs = write_reported(tmp_path / "hdfs.yaml", "hdfs", [entry])
    bgl = write_reported(tmp_path / "bgl.yaml", "bgl", [{**entry, "method": "PaperBGL"}])
    text = write_tables(tmp_path, reported_files=[hdfs, bgl])
    assert row(text, "PCA")[3] == "0.2000 ± 0.1000"
    assert row(text, "PaperA")[1:] == ["A et al. 2020, Table 3", "random 80/20", "0.9900"]
    assert text.index("PaperA") > text.index("| PCA |")
    assert "reported in papers, not reproduced, never averaged" in text
    assert "PaperBGL" not in text


def test_reported_entry_missing_source_fails(tmp_path):
    entry = {"method": "PaperA", "split": "random", "metrics": {"f1": 0.9}}
    hdfs = write_reported(tmp_path / "hdfs.yaml", "hdfs", [entry])
    with pytest.raises(AggregationError) as excinfo:
        write_tables(tmp_path, reported_files=[hdfs])
    assert "source" in errors_of(excinfo)


def test_ci_table_one_row_per_seed(tmp_path):
    text = write_tables(tmp_path)
    assert "ci: 95% circular block bootstrap" in text
    seeds = [line.split("|")[2].strip() for line in text.splitlines()
             if line.startswith("| PCA | ") and "[" in line]  # fmt: skip
    assert seeds == ["0", "1", "2"]


DEDUP_HEADER = "split: chrono (dedup: count vector unseen in train)"


def test_dedup_table_written(tmp_path):
    text = write_tables(tmp_path, methods=load_three(tmp_path / "runs", dedup=True))
    assert f"dataset: hdfs | {DEDUP_HEADER} | seeds: 0,1,2 | threshold: val_percentile" in text
    assert f"dataset: hdfs | {DEDUP_HEADER} | seeds: 0,1,2 | threshold: rule" in text
    assert f"dataset: hdfs | {DEDUP_HEADER} | seeds: 0,1,2 | ci: 95%" in text
    dedup_part = text[text.index("### threshold: val_percentile, dedup") :]
    assert row(dedup_part, "PCA")[3] == "0.9000 ± 0.0000"
    base_part = text[text.index("### baselines (threshold: rule), dedup") :]
    assert row(base_part, "always_anomaly")[3] == "0.7000"
    assert row(text, "PCA")[3] == "0.2000 ± 0.1000"  # the main table is unchanged


def test_dedup_mixed_presence_fails(tmp_path):
    methods = load_three(tmp_path, dedup=True)
    make_run(tmp_path, "pca_s3", seed=3)  # no test_dedup in one run
    methods[0]["runs"] = ["pca_s0", "pca_s1", "pca_s2", "pca_s3"]
    records = load_runs(tmp_path, methods, IGNORE)
    with pytest.raises(AggregationError) as excinfo:
        group_runs(records, min_seeds=3)
    assert "test_dedup missing in pca_s3" in errors_of(excinfo)


def test_dedup_baselines_conflict_fails(tmp_path):
    methods = load_three(tmp_path, dedup=True)
    other = make_run(tmp_path, "deeplog_s0", seed=0, model="deeplog", dedup=True)
    other_metrics = json.loads((other / "metrics.json").read_text(encoding="utf-8"))
    other_metrics["baselines"]["always_anomaly"]["test_dedup"]["f1"] = 0.1
    (other / "metrics.json").write_text(json.dumps(other_metrics), encoding="utf-8")
    methods.append({"label": "DeepLog", "runs": ["deeplog_s0"]})
    records = load_runs(tmp_path, methods, IGNORE)
    with pytest.raises(AggregationError) as excinfo:
        collect_baselines(records, dedup=True)
    assert "baseline always_anomaly differs" in errors_of(excinfo)


def test_no_dedup_no_table(tmp_path):
    text = write_tables(tmp_path)
    assert "dedup" not in text


def test_two_seeds_fails_in_aggregate(tmp_path):
    methods = load_three(tmp_path / "runs", seeds=(0, 1))
    with pytest.raises(AggregationError):
        aggregate(agg_cfg(tmp_path, methods))
    assert not (tmp_path / "out").exists()


def test_no_runs_selected_fails(tmp_path):
    (tmp_path / "runs").mkdir()
    with pytest.raises(AggregationError) as excinfo:
        aggregate(agg_cfg(tmp_path, []))
    assert "no run" in errors_of(excinfo)


def test_ci_level_mismatch_fails(tmp_path):
    runs = tmp_path / "runs"
    methods = load_three(runs)
    methods += load_three(runs, label="DeepLog", prefix="dl", model="deeplog")
    for seed in (0, 1, 2):  # the whole DeepLog label at 90%, so load_runs passes
        cfg_path = runs / f"dl_s{seed}" / "config.yaml"
        cfg = OmegaConf.load(cfg_path)
        cfg.evaluation.bootstrap.ci_level = 0.9
        OmegaConf.save(cfg, cfg_path)
    with pytest.raises(AggregationError) as excinfo:
        aggregate(agg_cfg(tmp_path, methods))
    assert "ci_level" in errors_of(excinfo)
