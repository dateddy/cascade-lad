"""DeepLog detector (Du et al. 2017): an LSTM predicts each event from the h events before it.

Data. A window is one session. Every session is left-padded with h `<PAD>` ids (D-01a7), so each
event, including the first, is a prediction target. Targets are rows (position, session); the
(h events -> next event) pairs are cut from one flat stream batch by batch, never all at once.

Model. One-hot of the vocab id -> LSTM -> Linear over the vocab. The logits of `<PAD>` and
`<UNK>` are set to -inf, so p(`<UNK>`) = 0 exactly and `<UNK>` is never inside top-g. A target
that is `<UNK>` cannot be learned (its loss would be infinite): it is left out of the loss and
counts as a miss in top-1 / top-g accuracy.

Training. Cross-entropy, Adam, early stopping on val loss only (invariant 4), through
`training.trainer.Trainer`.

Scoring. `window_score` = `min_prob` (1 - the smallest probability the model gave an actual next
event) or `count_outside_topg`. Both are continuous; the decision is made by the threshold policy.
"""

import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from cascadelad.detectors.base import Detector
from cascadelad.detectors.registry import register_detector
from cascadelad.training.trainer import Trainer

PAD_ID = 0  # Vocab contract (data/vocab.py): id 0 = pad, id 1 = unk
UNK_ID = 1
N_SPECIAL = 2
WINDOW_SCORES = ("min_prob", "count_outside_topg")


class _Net(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.n_features = n_features
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True)
        self.out = nn.Linear(hidden_size, n_features)
        blocked = torch.zeros(n_features, dtype=torch.bool)
        blocked[[PAD_ID, UNK_ID]] = True
        self.register_buffer("blocked", blocked)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, h) vocab ids -> (batch, n_features) logits for the next event."""
        onehot = F.one_hot(x, self.n_features).float()
        hidden, _ = self.lstm(onehot)
        return self.out(hidden[:, -1]).masked_fill(self.blocked, float("-inf"))


@register_detector("deeplog")
class DeepLogDetector(Detector):
    def __init__(self, cfg: Mapping, n_features: int) -> None:
        if cfg["window_score"] not in WINDOW_SCORES:
            raise ValueError(
                f"window_score must be one of {WINDOW_SCORES}, got {cfg['window_score']!r}"
            )
        if n_features <= N_SPECIAL:
            raise ValueError(f"n_features must exceed {N_SPECIAL} (pad, unk), got {n_features}")
        self.decision = cfg["decision"]
        self.history = cfg["history"]
        # g is capped at the number of real templates: pad and unk can never be predicted
        self.top_g = min(cfg["top_g"], n_features - N_SPECIAL)
        self.window_score = cfg["window_score"]
        self.train_cfg = cfg["training"]
        self.device = torch.device(cfg["device"])
        self.n_features = n_features
        self.net = _Net(n_features, cfg["hidden_size"], cfg["num_layers"]).to(self.device)
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.run_dir: Path | None = None
        self.fit_result_: dict | None = None

    def attach_run_dir(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)

    # ---- windowing -------------------------------------------------------------------------

    def _flatten(self, windows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (stream, positions, session): one id stream with h pads before each session;
        the stream index of every event (= every target); the row of the session it belongs to."""
        pad = np.full(self.history, PAD_ID, dtype=np.int64)
        stream, positions, session, offset = [], [], [], 0
        for row, ids in enumerate(windows["event_ids"]):
            ids = np.asarray(ids, dtype=np.int64)
            if ids.size and (ids.min() < 0 or ids.max() >= self.n_features):
                raise ValueError(f"event id outside [0, {self.n_features}) in window {row}")
            stream += [pad, ids]
            positions.append(np.arange(offset + self.history, offset + self.history + ids.size))
            session.append(np.full(ids.size, row))
            offset += self.history + ids.size
        empty = np.empty(0, dtype=np.int64)
        cat = lambda parts: np.concatenate(parts) if parts else empty  # noqa: E731
        return cat(stream), cat(positions), cat(session)

    def _batch(
        self, stream: np.ndarray, positions: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inputs (batch, h) and targets (batch,) for the given stream positions."""
        context = positions[:, None] - self.history + np.arange(self.history)
        x = torch.from_numpy(stream[context]).to(self.device)
        y = torch.from_numpy(stream[positions]).to(self.device)
        return x, y

    # ---- training --------------------------------------------------------------------------

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> None:
        if val is None:
            raise ValueError("DeepLog needs val windows for early stopping on val loss")
        t_stream, t_pos, _ = self._flatten(train)
        v_stream, v_pos, _ = self._flatten(val)
        if len(t_pos) == 0 or len(v_pos) == 0:
            raise ValueError("train and val need at least one event each")
        # <UNK> targets cannot be learned: keep them as context, drop them as targets
        t_pos = t_pos[t_stream[t_pos] != UNK_ID]
        tc = self.train_cfg
        optimizer = torch.optim.Adam(self.net.parameters(), lr=tc["lr"])
        base_seed = torch.initial_seed()  # set by start_run; the shuffle depends on it and epoch

        def train_step(epoch: int) -> float:
            self.net.train()
            order = torch.randperm(
                len(t_pos), generator=torch.Generator().manual_seed(base_seed + epoch)
            ).numpy()
            total, count = 0.0, 0
            for start in range(0, len(order), tc["batch_size"]):
                x, y = self._batch(t_stream, t_pos[order[start : start + tc["batch_size"]]])
                loss = F.cross_entropy(self.net(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
                count += len(y)
            return total / count

        def evaluate() -> dict[str, float]:
            return self._val_metrics(v_stream, v_pos)

        trainer = Trainer(self.net, optimizer, tc, self.run_dir, logging.getLogger("cascadelad"))
        self.fit_result_ = trainer.fit(train_step, evaluate)

    @torch.no_grad()
    def _val_metrics(self, stream: np.ndarray, positions: np.ndarray) -> dict[str, float]:
        """Val loss (<UNK> targets left out) and top-1 / top-g accuracy (<UNK> = miss)."""
        self.net.eval()
        loss_sum, top1, topg, n_loss = 0.0, 0, 0, 0
        for start in range(0, len(positions), self.train_cfg["eval_batch_size"]):
            x, y = self._batch(stream, positions[start : start + self.train_cfg["eval_batch_size"]])
            logits = self.net(x)
            known = y != UNK_ID
            if known.any():
                loss_sum += F.cross_entropy(logits[known], y[known], reduction="sum").item()
                n_loss += int(known.sum())
            ranked = logits.topk(self.top_g, dim=1).indices
            top1 += int(((ranked[:, 0] == y) & known).sum())
            topg += int(((ranked == y[:, None]).any(dim=1) & known).sum())
        n = len(positions)
        return {
            "val_loss": loss_sum / n_loss if n_loss else float("inf"),
            "top1": top1 / n,
            "topg": topg / n,
        }

    # ---- scoring ---------------------------------------------------------------------------

    @torch.no_grad()
    def _window_stats(self, windows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per window: (min_prob, n_outside_topg, n_unk) over its events.

        min_prob is the smallest p(actual next event | previous h); an `<UNK>` event has p = 0
        and is always outside top-g (D-0b2f). An empty window has min_prob 1 and counts 0.
        """
        if self.fit_result_ is None:
            raise RuntimeError("DeepLogDetector.score called before fit")
        stream, positions, session = self._flatten(windows)
        min_prob = np.ones(len(windows))
        outside = np.zeros(len(windows), dtype=np.int64)
        n_unk = np.zeros(len(windows), dtype=np.int64)
        self.net.eval()
        step = self.train_cfg["eval_batch_size"]
        for start in range(0, len(positions), step):
            x, y = self._batch(stream, positions[start : start + step])
            logits = self.net(x)
            prob = logits.softmax(dim=1).gather(1, y[:, None])[:, 0]
            in_topg = (logits.topk(self.top_g, dim=1).indices == y[:, None]).any(dim=1)
            in_topg &= y != UNK_ID
            rows = session[start : start + step]
            np.minimum.at(min_prob, rows, prob.double().cpu().numpy())
            np.add.at(outside, rows, (~in_topg).cpu().numpy())
            np.add.at(n_unk, rows, (y == UNK_ID).cpu().numpy())
        return min_prob, outside, n_unk

    def score(self, windows: pd.DataFrame) -> np.ndarray:
        """`min_prob`: 1 - min p(actual next event); `count_outside_topg`: events outside top-g."""
        min_prob, outside, _ = self._window_stats(windows)
        if self.window_score == "min_prob":
            return 1.0 - min_prob
        return outside.astype(float)

    def diagnostics(self, windows: pd.DataFrame) -> dict[str, np.ndarray]:
        """`n_outside_topg` and `n_unk` per window, for scores.parquet (n_unk <= n_outside_topg)."""
        self.check_windows(windows)
        _, outside, n_unk = self._window_stats(windows)
        return {"n_outside_topg": outside, "n_unk": n_unk}
