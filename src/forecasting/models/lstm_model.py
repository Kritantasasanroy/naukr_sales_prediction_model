"""Global LSTM forecaster (PyTorch, CPU).

A single sequence model is trained on sliding windows pooled from every
state. Each state's series is standardised with its own mean/std (so the
network sees comparable magnitudes across very differently-sized states),
and forecasts are generated recursively one step at a time. Deterministic:
seeds are fixed and Torch runs single-threaded for reproducibility.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.logging_config import get_logger
from forecasting.models.base import BaseForecaster, ForecastResult

logger = get_logger(__name__)


class _LSTMNet:
    """Lazily-built torch module (import torch only when LSTM is used)."""

    def __new__(cls, input_size, hidden_size, num_layers, dropout):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size, hidden_size, num_layers,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0.0,
                )
                self.head = nn.Linear(hidden_size, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :]).squeeze(-1)

        return Net()


class LSTMForecaster(BaseForecaster):
    name = "lstm"
    is_global = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.model = None
        self.scalers: dict[str, tuple[float, float]] = {}
        self.resid_std: dict[str, float] = {}
        self.lookback = int(cfg.models.lstm.lookback)

    # -- window construction -------------------------------------------
    def _make_windows(self, panel: pd.DataFrame):
        X, y = [], []
        for state, g in panel.groupby("state", observed=True):
            series = g.sort_values("date")["total"].to_numpy("float64")
            mu, sd = float(series.mean()), float(series.std() or 1.0)
            self.scalers[state] = (mu, sd)
            z = (series - mu) / sd
            for i in range(self.lookback, len(z)):
                X.append(z[i - self.lookback:i])
                y.append(z[i])
        if not X:
            return np.empty((0, self.lookback, 1)), np.empty((0,))
        X = np.asarray(X, dtype="float32")[..., None]  # (N, lookback, 1)
        return X, np.asarray(y, dtype="float32")

    def fit(self, panel: pd.DataFrame) -> "LSTMForecaster":
        import torch

        lc = self.cfg.models.lstm
        seed = int(self.cfg.project.random_seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(max(1, torch.get_num_threads()))

        X, y = self._make_windows(panel)
        if len(X) < 50:
            logger.warning("LSTM: only %d windows; training a tiny model", len(X))

        # Chronological-ish split for early stopping (last 15% of windows).
        n_val = max(1, int(0.15 * len(X)))
        Xtr, ytr = X[:-n_val], y[:-n_val]
        Xva, yva = X[-n_val:], y[-n_val:]

        net = _LSTMNet(1, lc.hidden_size, lc.num_layers, lc.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=lc.learning_rate)
        loss_fn = torch.nn.MSELoss()

        Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
        Xva_t = torch.from_numpy(Xva); yva_t = torch.from_numpy(yva)
        n = len(Xtr_t)
        bs = int(lc.batch_size)

        best_val, best_state, patience = np.inf, None, 0
        for epoch in range(int(lc.epochs)):
            net.train()
            perm = torch.randperm(n)
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                opt.zero_grad()
                pred = net(Xtr_t[idx])
                loss = loss_fn(pred, ytr_t[idx])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vloss = float(loss_fn(net(Xva_t), yva_t))
            if vloss < best_val - 1e-5:
                best_val, best_state, patience = vloss, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= int(lc.patience):
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.model = net

        # Per-state one-step residual std in ORIGINAL units (for PI).
        self._compute_resid_std(panel)
        logger.info("LSTM trained: %d windows, val_mse=%.4f", len(X), best_val)
        return self

    def _compute_resid_std(self, panel: pd.DataFrame) -> None:
        import torch

        for state, g in panel.groupby("state", observed=True):
            series = g.sort_values("date")["total"].to_numpy("float64")
            mu, sd = self.scalers.get(state, (series.mean(), series.std() or 1.0))
            z = (series - mu) / sd
            if len(z) <= self.lookback:
                self.resid_std[state] = float(np.nanstd(np.diff(series)) if len(series) > 1 else 0.0)
                continue
            wins = np.asarray([z[i - self.lookback:i] for i in range(self.lookback, len(z))], dtype="float32")[..., None]
            with torch.no_grad():
                pred_z = self.model(torch.from_numpy(wins)).numpy()
            pred = pred_z * sd + mu
            actual = series[self.lookback:]
            self.resid_std[state] = float(np.nanstd(actual - pred))

    def forecast(self, state: str, history: pd.Series, horizon: int) -> ForecastResult:
        import torch

        if self.model is None:
            raise RuntimeError("LSTMForecaster.fit must be called before forecast.")
        mu, sd = self.scalers.get(state, (history.mean(), history.std() or 1.0))
        z = list((history.to_numpy("float64") - mu) / sd)

        preds = []
        for _ in range(horizon):
            window = np.asarray(z[-self.lookback:], dtype="float32")[None, :, None]
            with torch.no_grad():
                nxt = float(self.model(torch.from_numpy(window))[0])
            z.append(nxt)
            preds.append(nxt * sd + mu)

        yhat = np.clip(np.asarray(preds, dtype="float64"), 0, None)
        future = self._future_index(history, horizon)
        std = float(self.resid_std.get(state, np.nanstd(np.diff(history.to_numpy()))))
        lower, upper = self._residual_interval(yhat, std if np.isfinite(std) else 0.0)
        return ForecastResult(future, yhat, lower, upper)
