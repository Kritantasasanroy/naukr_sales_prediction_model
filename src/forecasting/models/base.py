"""Common model interface and the forecast result container."""
from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ForecastResult:
    """A horizon-step forecast with optional prediction interval."""

    dates: pd.DatetimeIndex
    yhat: np.ndarray
    yhat_lower: np.ndarray | None = None
    yhat_upper: np.ndarray | None = None

    def to_frame(self, state: str, model: str) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "state": state,
                "model": model,
                "date": self.dates,
                "yhat": np.asarray(self.yhat, dtype="float64"),
            }
        )
        df["yhat_lower"] = (
            np.asarray(self.yhat_lower, dtype="float64")
            if self.yhat_lower is not None else np.nan
        )
        df["yhat_upper"] = (
            np.asarray(self.yhat_upper, dtype="float64")
            if self.yhat_upper is not None else np.nan
        )
        # Sales cannot be negative; clip the point + interval at zero.
        for c in ("yhat", "yhat_lower", "yhat_upper"):
            df[c] = df[c].clip(lower=0)
        return df


class BaseForecaster(ABC):
    """Interface implemented by every model.

    Per-series models implement :meth:`fit_forecast`. Global models
    implement :meth:`fit` (once, on the whole panel) and :meth:`forecast`
    (per state). The pipeline branches on :attr:`is_global`.
    """

    name: str = "base"
    is_global: bool = False

    def __init__(self, cfg):
        self.cfg = cfg

    # --- per-series API ------------------------------------------------
    def fit_forecast(self, history: pd.Series, horizon: int) -> ForecastResult:
        raise NotImplementedError

    # --- global API ----------------------------------------------------
    def fit(self, panel: pd.DataFrame) -> "BaseForecaster":
        raise NotImplementedError

    def forecast(self, state: str, history: pd.Series, horizon: int) -> ForecastResult:
        raise NotImplementedError

    # --- shared helpers ------------------------------------------------
    @staticmethod
    def _future_index(history: pd.Series, horizon: int) -> pd.DatetimeIndex:
        freq = pd.infer_freq(history.index) or "W-SUN"
        start = history.index[-1] + pd.tseries.frequencies.to_offset(freq)
        return pd.date_range(start=start, periods=horizon, freq=freq)

    @staticmethod
    def _residual_interval(
        yhat: np.ndarray, resid_std: float, z: float = 1.645
    ) -> tuple[np.ndarray, np.ndarray]:
        """Grow a simple PI as sqrt(step) * residual std (random-walk-ish)."""
        steps = np.arange(1, len(yhat) + 1)
        band = z * resid_std * np.sqrt(steps)
        return yhat - band, yhat + band
