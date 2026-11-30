"""Training loop with early stopping on val loss, checkpoints, history and resume.

Model selection reads one number only: the val loss on normal sequences (research invariant 4).
`evaluate()` may return other numbers (top-1, top-g accuracy); they are logged and written to
`history.csv`, never used to pick `best.pt`. No label or F1 is computed per epoch.

Files written under `out_dir` (nothing if `out_dir` is None):
  history.csv              one row per epoch: epoch, train_loss, the evaluate() keys, time_s
  checkpoints/last.pt      model, optimizer, epoch, best_val_loss, bad_epochs, history
  checkpoints/best.pt      model weights of the epoch with the lowest val loss
"""

import copy
import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd
import torch
from torch import nn

HISTORY_FILE = "history.csv"
CHECKPOINT_DIR = "checkpoints"
LAST_FILE = "last.pt"
BEST_FILE = "best.pt"
SELECTION_KEY = "val_loss"


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        cfg: Mapping,
        out_dir: Path | None,
        logger: logging.Logger,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.max_epochs = cfg["max_epochs"]
        self.patience = cfg["patience"]
        self.min_delta = cfg["min_delta"]
        self.resume = cfg["resume"]
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.logger = logger
        self._best_state: dict | None = None  # in-memory copy, used when out_dir is None

    def _path(self, name: str) -> Path:
        assert self.out_dir is not None
        return self.out_dir / CHECKPOINT_DIR / name

    def _save(self, name: str, payload: dict) -> None:
        self._path(name).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, self._path(name))

    def _write_history(self, history: list[dict]) -> None:
        assert self.out_dir is not None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(self.out_dir / HISTORY_FILE, index=False)

    def _restore(self) -> tuple[int, float, int, list[dict]]:
        """Load last.pt; return (last epoch, best_val_loss, bad_epochs, history)."""
        if self.out_dir is None:
            raise ValueError("resume needs an out_dir with checkpoints/last.pt")
        last = self._path(LAST_FILE)
        if not last.is_file():
            raise FileNotFoundError(f"cannot resume: {last} does not exist")
        state = torch.load(last)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        return state["epoch"], state["best_val_loss"], state["bad_epochs"], state["history"]

    def fit(
        self,
        train_step: Callable[[int], float],
        evaluate: Callable[[], dict[str, float]],
    ) -> dict:
        """Run epochs 1..max_epochs, or until `patience` epochs pass without val-loss gain.

        `train_step(epoch)` trains one epoch (epoch starts at 1) and returns the mean train loss.
        `evaluate()` returns a dict with at least `val_loss`. On return the model holds the
        weights of the best epoch.
        """
        epoch, best_val, bad_epochs, history = 0, float("inf"), 0, []
        if self.resume:
            epoch, best_val, bad_epochs, history = self._restore()
        best_epoch = min(history, key=lambda r: r[SELECTION_KEY])["epoch"] if history else 0

        while epoch < self.max_epochs and bad_epochs < self.patience:
            epoch += 1
            start = time.perf_counter()
            train_loss = train_step(epoch)
            metrics = evaluate()
            val_loss = metrics[SELECTION_KEY]
            elapsed = time.perf_counter() - start

            history.append({"epoch": epoch, "train_loss": train_loss, **metrics, "time_s": elapsed})
            if val_loss < best_val - self.min_delta:
                best_val, best_epoch, bad_epochs = val_loss, epoch, 0
                if self.out_dir is not None:
                    self._save(BEST_FILE, {"model": self.model.state_dict(), "epoch": epoch})
                else:
                    self._best_state = copy.deepcopy(self.model.state_dict())
            else:
                bad_epochs += 1

            self.logger.info(
                "  epoch %d train_loss %.6f %s time %.1fs",
                epoch,
                train_loss,
                " ".join(f"{k} {v:.6f}" for k, v in metrics.items()),
                elapsed,
            )
            if self.out_dir is not None:
                self._write_history(history)
                self._save(
                    LAST_FILE,
                    {
                        "model": self.model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "epoch": epoch,
                        "best_val_loss": best_val,
                        "bad_epochs": bad_epochs,
                        "history": history,
                    },
                )

        if self.out_dir is not None:
            if self._path(BEST_FILE).is_file():
                self.model.load_state_dict(torch.load(self._path(BEST_FILE))["model"])
        elif self._best_state is not None:
            self.model.load_state_dict(self._best_state)
        return {
            "epochs_run": epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "stopped_early": bad_epochs >= self.patience,
            "history": history,
        }
