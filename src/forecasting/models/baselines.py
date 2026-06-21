"""Baseline forecasters.

A serious forecasting system always reports a naive baseline: a fancy model
that cannot beat "last year's same week" is not worth deploying. The
seasonal-naive baseline therefore competes on equal footing in model
selection and keeps the comparison honest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.models.base import BaseForecaster, ForecastResult


class SeasonalNaive(BaseForecaster):
    """Predict each future week with the value 1 season (52 weeks) earlier.

    Falls back to the last observed value when fewer than one full season of
    history is available.
    """

    name = "seasonal_naive"
    is_global = False

    def fit_forecast(self, history: pd.Series, horizon: int) -> ForecastResult:
        m = int(self.cfg.models.sarima.seasonal_period)
        y = history.to_numpy(dtype="float64")
        future = self._future_index(history, horizon)

        if len(y) >= m:
            # Repeat the last season, tiling if horizon > m.
            season = y[-m:]
            yhat = np.array([season[i % m] for i in range(horizon)])
        else:
            yhat = np.repeat(y[-1], horizon)

        # PI from seasonal residual std (one-step seasonal differences).
        if len(y) > m:
            resid_std = float(np.nanstd(y[m:] - y[:-m]))
        else:
            resid_std = float(np.nanstd(np.diff(y))) if len(y) > 1 else 0.0
        lower, upper = self._residual_interval(yhat, resid_std)
        return ForecastResult(future, yhat, lower, upper)
