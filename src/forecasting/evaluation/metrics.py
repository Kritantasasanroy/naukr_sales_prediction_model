"""Point-forecast error metrics.

All functions accept array-likes and ignore NaNs pairwise. We expose
several metrics because each tells a different story:

* MAE   — average absolute error in the data's own units.
* RMSE  — penalises large misses; sensitive to outliers/spikes.
* MAPE  — scale-free %, but explodes near zero actuals.
* sMAPE — symmetric %, bounded in [0, 200]; our default selection metric
          because it compares fairly across states of very different size.
"""
from __future__ import annotations

import numpy as np


def _align(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    mask = ~(np.isnan(yt) | np.isnan(yp))
    return yt[mask], yp[mask]


def mae(y_true, y_pred) -> float:
    yt, yp = _align(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp))) if yt.size else float("nan")


def rmse(y_true, y_pred) -> float:
    yt, yp = _align(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2))) if yt.size else float("nan")


def mape(y_true, y_pred, eps: float = 1e-8) -> float:
    yt, yp = _align(y_true, y_pred)
    if not yt.size:
        return float("nan")
    return float(np.mean(np.abs((yt - yp) / np.clip(np.abs(yt), eps, None))) * 100)


def smape(y_true, y_pred, eps: float = 1e-8) -> float:
    yt, yp = _align(y_true, y_pred)
    if not yt.size:
        return float("nan")
    denom = np.clip((np.abs(yt) + np.abs(yp)) / 2.0, eps, None)
    return float(np.mean(np.abs(yt - yp) / denom) * 100)


METRIC_FUNCS = {"mae": mae, "rmse": rmse, "mape": mape, "smape": smape}


def evaluate(y_true, y_pred) -> dict[str, float]:
    """Return every metric as a dict (handy for logging / DataFrames)."""
    return {name: fn(y_true, y_pred) for name, fn in METRIC_FUNCS.items()}
