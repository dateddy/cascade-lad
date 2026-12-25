import subprocess
import sys
from pathlib import Path

from test_aggregate import make_run

ROOT = Path(__file__).resolve().parents[1]


def run_script(tmp_path: Path, seeds: tuple[int, ...]) -> subprocess.CompletedProcess:
    runs = tmp_path / "runs"
    for seed in seeds:
        make_run(runs, f"pca_s{seed}", seed=seed, f1=0.1 * (seed + 1))
    return subprocess.run(
        [
            sys.executable,
            "scripts/aggregate_results.py",
            f"runs_dir={runs.as_posix()}",
            f"output_dir={(tmp_path / 'out').as_posix()}",
            "reported_files=[]",
            "gate_runs=[]",
            "methods=[{label:PCA,runs:['pca_s*']}]",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_script_writes_tables(tmp_path):
    result = run_script(tmp_path, (0, 1, 2))
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "out" / "hdfs.md").read_text(encoding="utf-8")
    assert "| PCA | " in text and "0.2000 ± 0.1000" in text


def test_script_exit_nonzero_on_two_seeds(tmp_path):
    result = run_script(tmp_path, (0, 1))
    assert result.returncode != 0
    assert "need at least 3" in result.stderr
    assert not (tmp_path / "out").exists()
