import logging

import pandas as pd
import pytest
import torch
from torch import nn

from cascadelad.training.trainer import Trainer

LOGGER = logging.getLogger("test_trainer")


def cfg(**kw):
    base = {"max_epochs": 20, "patience": 3, "min_delta": 0.0, "resume": False}
    return {**base, **kw}


def make(tmp_path, losses, **kw):
    """A 1-weight model whose weight is set to the epoch number, so the best epoch is visible."""
    model = nn.Linear(1, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    state = {"epoch": 0}

    def train_step(epoch):
        state["epoch"] = epoch
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        return 1.0 / epoch

    def evaluate():
        return {"val_loss": losses[state["epoch"] - 1], "top1": 0.5}

    trainer = Trainer(model, opt, cfg(**kw), tmp_path, LOGGER)
    return trainer, model, train_step, evaluate


def test_early_stopping_stops_after_patience(tmp_path):
    trainer, _, train_step, evaluate = make(tmp_path, [1, 0.5, 0.6, 0.7, 0.8, 0.9, 0.9, 0.9])
    out = trainer.fit(train_step, evaluate)
    assert out["epochs_run"] == 5  # best at epoch 2, then 3 epochs without improvement
    assert out["best_epoch"] == 2
    assert out["best_val_loss"] == 0.5
    assert out["stopped_early"] is True


def test_runs_to_max_epochs_while_improving(tmp_path):
    trainer, _, train_step, evaluate = make(tmp_path, [1, 0.9, 0.8, 0.7], max_epochs=4)
    out = trainer.fit(train_step, evaluate)
    assert out["epochs_run"] == 4
    assert out["stopped_early"] is False


def test_min_delta_counts_small_gain_as_no_improvement(tmp_path):
    trainer, _, train_step, evaluate = make(tmp_path, [1.0, 0.95, 0.94, 0.93, 0.92], min_delta=0.1)
    out = trainer.fit(train_step, evaluate)
    assert out["best_epoch"] == 1
    assert out["epochs_run"] == 4


def test_best_weights_restored(tmp_path):
    trainer, model, train_step, evaluate = make(tmp_path, [1, 0.5, 0.6, 0.7, 0.8])
    trainer.fit(train_step, evaluate)
    assert model.weight.item() == 2.0  # weight of the best epoch, not the last


def test_best_weights_restored_without_out_dir():
    trainer, model, train_step, evaluate = make(None, [1, 0.5, 0.6, 0.7, 0.8])
    trainer.fit(train_step, evaluate)
    assert model.weight.item() == 2.0


def test_history_csv_and_checkpoints_written(tmp_path):
    trainer, _, train_step, evaluate = make(tmp_path, [1, 0.5, 0.6, 0.7, 0.8])
    trainer.fit(train_step, evaluate)
    history = pd.read_csv(tmp_path / "history.csv")
    assert list(history.columns) == ["epoch", "train_loss", "val_loss", "top1", "time_s"]
    assert history["epoch"].tolist() == [1, 2, 3, 4, 5]
    assert (tmp_path / "checkpoints" / "best.pt").is_file()
    last = torch.load(tmp_path / "checkpoints" / "last.pt")
    assert last["epoch"] == 5
    assert set(last) >= {"model", "optimizer", "epoch", "best_val_loss", "bad_epochs", "history"}


def test_no_out_dir_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer, _, train_step, evaluate = make(None, [1, 0.5, 0.6, 0.7, 0.8])
    trainer.fit(train_step, evaluate)
    assert list(tmp_path.iterdir()) == []


def test_resume_missing_last_raises(tmp_path):
    trainer, _, train_step, evaluate = make(tmp_path, [1, 0.9], resume=True)
    with pytest.raises(FileNotFoundError):
        trainer.fit(train_step, evaluate)


def test_resume_continues_after_last_epoch(tmp_path):
    losses = [1, 0.9, 0.8, 0.7, 0.6]
    first, _, train_step, evaluate = make(tmp_path, losses, max_epochs=2)
    first.fit(train_step, evaluate)
    second, _, train_step2, evaluate2 = make(tmp_path, losses, max_epochs=4, resume=True)
    out = second.fit(train_step2, evaluate2)
    history = pd.read_csv(tmp_path / "history.csv")
    assert history["epoch"].tolist() == [1, 2, 3, 4]
    assert out["epochs_run"] == 4


def test_evaluate_must_return_val_loss(tmp_path):
    trainer, _, train_step, _ = make(tmp_path, [1])
    with pytest.raises(KeyError):
        trainer.fit(train_step, lambda: {"top1": 0.5})
