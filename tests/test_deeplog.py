import numpy as np
import pandas as pd
import pytest
import torch

from cascadelad.detectors import get_detector
from cascadelad.detectors.deeplog import PAD_ID, UNK_ID, DeepLogDetector

N_FEATURES = 6  # pad, unk, ids 2..5


def cfg(**kw):
    training = {
        "batch_size": 4,
        "eval_batch_size": 8,
        "lr": 0.05,
        "max_epochs": 3,
        "patience": 100,
        "min_delta": 0.0,
        "resume": False,
    }
    training.update(kw.pop("training", {}))
    base = {
        "name": "deeplog",
        "decision": "threshold",
        "history": 3,
        "top_g": 2,
        "num_layers": 1,
        "hidden_size": 16,
        "window_score": "min_prob",
        "end_token": False,
        "device": "cpu",
        "training": training,
    }
    return {**base, **kw}


def windows(seqs) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group_id": [f"g{i}" for i in range(len(seqs))],
            "event_ids": [list(s) for s in seqs],
            "timestamp": pd.date_range("2024-01-01", periods=len(seqs), freq="min"),
        }
    )


CYCLE = [[2, 3, 4, 5] * 4 for _ in range(6)]


def test_registered_and_built_from_config():
    assert isinstance(get_detector(cfg(), N_FEATURES), DeepLogDetector)


def test_bad_window_score_raises():
    with pytest.raises(ValueError, match="window_score"):
        DeepLogDetector(cfg(window_score="nope"), N_FEATURES)


def test_overfits_tiny_batch(tmp_path):
    """S6-1: training loss falls below 0.05 within 200 steps (1 step per epoch here)."""
    torch.manual_seed(0)
    data = windows(CYCLE[:1])
    det = DeepLogDetector(cfg(training={"batch_size": 1000, "max_epochs": 200}), N_FEATURES)
    det.attach_run_dir(tmp_path)
    det.fit(data, data)
    losses = [row["train_loss"] for row in det.fit_result_["history"]]
    assert len(losses) <= 200
    assert min(losses) < 0.05


def test_every_event_predicted_with_padding():
    det = DeepLogDetector(cfg(), N_FEATURES)
    stream, positions, session = det._flatten(windows([[2, 3], [4], []]))
    assert len(positions) == 3  # one target per event, the first event of a session included
    assert session.tolist() == [0, 0, 1]
    x, y = det._batch(stream, positions)
    assert x[0].tolist() == [PAD_ID] * 3 and y[0].item() == 2  # first event: all-pad context
    assert x[1].tolist() == [PAD_ID, PAD_ID, 2] and y[1].item() == 3
    assert x[2].tolist() == [PAD_ID] * 3 and y[2].item() == 4  # next session starts clean


def test_flatten_rejects_out_of_range_ids():
    det = DeepLogDetector(cfg(), N_FEATURES)
    with pytest.raises(ValueError, match="outside"):
        det._flatten(windows([[2, N_FEATURES]]))


def test_pad_and_unk_have_zero_probability():
    torch.manual_seed(0)
    det = DeepLogDetector(cfg(), N_FEATURES)
    stream, positions, _ = det._flatten(windows(CYCLE[:1]))
    x, _ = det._batch(stream, positions)
    probs = det.net(x).softmax(dim=1)
    assert (probs[:, [PAD_ID, UNK_ID]] == 0).all()
    assert torch.allclose(probs.sum(dim=1), torch.ones(len(probs)))


def test_unk_targets_do_not_break_val_metrics(tmp_path):
    torch.manual_seed(0)
    train = windows(CYCLE)
    val = windows([[2, 3, UNK_ID, 5, 2, 3]])
    det = DeepLogDetector(cfg(), N_FEATURES)
    det.attach_run_dir(tmp_path)
    det.fit(train, val)
    last = det.fit_result_["history"][-1]
    assert np.isfinite(last["val_loss"])
    assert last["topg"] <= 5 / 6  # the <UNK> target is a miss


def test_fit_requires_val():
    with pytest.raises(ValueError, match="val"):
        DeepLogDetector(cfg(), N_FEATURES).fit(windows(CYCLE))


def test_fit_rejects_empty_train():
    with pytest.raises(ValueError, match="at least one event"):
        DeepLogDetector(cfg(), N_FEATURES).fit(windows([[]]), windows(CYCLE))


def test_checkpoints_and_history_written(tmp_path):
    torch.manual_seed(0)
    det = DeepLogDetector(cfg(), N_FEATURES)
    det.attach_run_dir(tmp_path)
    det.fit(windows(CYCLE), windows(CYCLE[:2]))
    assert (tmp_path / "checkpoints" / "best.pt").is_file()
    assert (tmp_path / "checkpoints" / "last.pt").is_file()
    cols = pd.read_csv(tmp_path / "history.csv").columns.tolist()
    assert cols == ["epoch", "train_loss", "val_loss", "top1", "topg", "time_s"]


def test_resume_matches_uninterrupted(tmp_path):
    """S6-3: resuming from last.pt reproduces the uninterrupted run's next-epoch val loss."""
    train, val = windows(CYCLE), windows(CYCLE[:2])

    def run(run_dir, max_epochs, resume=False):
        torch.manual_seed(0)
        det = DeepLogDetector(
            cfg(training={"max_epochs": max_epochs, "resume": resume}), N_FEATURES
        )
        det.attach_run_dir(run_dir)
        det.fit(train, val)
        return pd.read_csv(run_dir / "history.csv")

    straight = run(tmp_path / "a", 2)
    run(tmp_path / "b", 1)
    resumed = run(tmp_path / "b", 2, resume=True)
    assert resumed["epoch"].tolist() == [1, 2]
    assert abs(resumed["val_loss"][1] - straight["val_loss"][1]) < 1e-4


@pytest.fixture(scope="module")
def trained():
    torch.manual_seed(0)
    dets = {}
    for mode in ("min_prob", "count_outside_topg"):
        det = DeepLogDetector(
            cfg(window_score=mode, training={"max_epochs": 40, "batch_size": 16}), N_FEATURES
        )
        det.fit(windows(CYCLE), windows(CYCLE[:2]))
        dets[mode] = det
    return dets


@pytest.mark.parametrize("mode", ["min_prob", "count_outside_topg"])
def test_unk_raises_score_both_modes(trained, mode):
    """S6-4: one key replaced by <UNK> scores higher than the unmodified copy."""
    original = CYCLE[0]
    replaced = original[:7] + [UNK_ID] + original[8:]
    scores = trained[mode].score(windows([original, replaced]))
    assert scores[1] > scores[0]


def test_min_prob_of_unk_window_is_exactly_one(trained):
    assert trained["min_prob"].score(windows([[2, UNK_ID, 4]]))[0] == 1.0


def test_unk_never_in_topg_and_n_unk_le_outside(trained):
    """S6-5: <UNK> events are always outside top-g, so n_unk <= n_outside_topg."""
    seqs = [[UNK_ID] * 5, [2, UNK_ID, 4, UNK_ID], CYCLE[0], [UNK_ID]]
    diag = trained["min_prob"].diagnostics(windows(seqs))
    assert diag["n_unk"].tolist() == [5, 2, 0, 1]
    assert (diag["n_unk"] <= diag["n_outside_topg"]).all()
    assert diag["n_outside_topg"][0] == 5 and diag["n_outside_topg"][3] == 1


def test_clean_windows_have_no_outside_events(trained):
    diag = trained["min_prob"].diagnostics(windows(CYCLE[:2]))
    assert diag["n_outside_topg"].tolist() == [0, 0]


def test_empty_session_scores_zero(trained):
    data = windows([[], CYCLE[0]])
    assert trained["min_prob"].score(data)[0] == 0.0
    assert trained["count_outside_topg"].score(data)[0] == 0.0
    diag = trained["min_prob"].diagnostics(data)
    assert diag["n_outside_topg"][0] == 0 and diag["n_unk"][0] == 0


def test_score_shape_and_row_order(trained):
    data = windows([CYCLE[0], [UNK_ID, UNK_ID], CYCLE[1][:5]])
    forward = trained["min_prob"].score(data)
    backward = trained["min_prob"].score(data.iloc[::-1].reset_index(drop=True))
    assert forward.shape == (3,)
    assert np.allclose(forward, backward[::-1], atol=1e-6)


def test_score_before_fit_raises():
    with pytest.raises(RuntimeError, match="before fit"):
        DeepLogDetector(cfg(), N_FEATURES).score(windows(CYCLE[:1]))


def test_diagnostics_reject_label_column(trained):
    with pytest.raises(ValueError, match="label"):
        trained["min_prob"].diagnostics(windows(CYCLE[:1]).assign(label=[0]))


def test_end_token_adds_one_target_per_session():
    det = DeepLogDetector(cfg(end_token=True), N_FEATURES)
    stream, positions, session = det._flatten(windows([[2, 3], [], [4]]))
    assert session.tolist() == [0, 0, 0, 1, 2, 2]
    x, y = det._batch(stream, positions)
    assert y.tolist() == [2, 3, det.eos_id, det.eos_id, 4, det.eos_id]
    assert x[2].tolist() == [PAD_ID, 2, 3]  # end is predicted from the session's last events
    assert (x < N_FEATURES).all()  # the end marker is never an input


def test_end_token_flags_truncated_session():
    """B-7b9e: a session that stops early scores higher than the full session it was cut from."""
    torch.manual_seed(0)
    det = DeepLogDetector(
        cfg(end_token=True, training={"max_epochs": 40, "batch_size": 16}), N_FEATURES
    )
    det.fit(windows(CYCLE), windows(CYCLE[:2]))
    full, cut = CYCLE[0], CYCLE[0][:2]
    scores = det.score(windows([full, cut]))
    assert scores[1] > scores[0]
    diag = det.diagnostics(windows([full, cut]))
    assert diag["n_outside_topg"][1] >= 1 and diag["n_unk"][1] == 0


def test_without_end_token_truncated_session_looks_normal(trained):
    full, cut = CYCLE[0], CYCLE[0][:2]
    diag = trained["min_prob"].diagnostics(windows([full, cut]))
    assert diag["n_outside_topg"].tolist() == [0, 0]
