"""SARIMA / SARIMAX forecaster (statsmodels).

Auto-order selection without the heavy ``pmdarima`` dependency: we score a
small, bounded grid of non-seasonal ``(p,d,q)`` orders by AIC, then test a
single seasonal extension on the winning order. This keeps a 43-state run
tractable (only one slow ``m=52`` seasonal fit per state) while still
capturing yearly seasonality when it genuinely helps.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from forecasting.logging_config import get_logger
from forecasting.models.base import BaseForecaster, ForecastResult

logger = get_logger(__name__)


class SarimaForecaster(BaseForecaster):
    name = "sarima"
    is_global = False

    def _fit_one(self, y: pd.Series, order, seasonal_order):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                y,
                order=tuple(order),
                seasonal_order=tuple(seasonal_order),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            return model.fit(disp=False, maxiter=50, method="lbfgs")

    def _select(self, y: pd.Series):
        cfg = self.cfg.models.sarima
        orders = [tuple(o) for o in cfg.orders]
        seasonal_orders = [tuple(s) for s in cfg.seasonal_orders]

        # 1) Pick the best non-seasonal order by AIC (fast fits).
        best, best_aic, best_so = None, np.inf, (0, 0, 0, 0)
        best_order = orders[0]
        for order in orders:
            try:
                res = self._fit_one(y, order, (0, 0, 0, 0))
            except Exception:
                continue
            if np.isfinite(res.aic) and res.aic < best_aic:
                best, best_aic, best_order = res, res.aic, order
        if best is None:  # everything failed -> simplest possible model
            return self._fit_one(y, (1, 1, 0), (0, 0, 0, 0)), (1, 1, 0), (0, 0, 0, 0)

        # 2) Try one seasonal extension on the winning order.
        for so in seasonal_orders:
            if tuple(so) == (0, 0, 0, 0):
                continue
            if len(y) < 2 * int(so[-1]):  # not enough data for the season
                continue
            try:
                res = self._fit_one(y, best_order, so)
            except Exception:
                continue
            if np.isfinite(res.aic) and res.aic < best_aic:
                best, best_aic, best_so = res, res.aic, tuple(so)
        return best, best_order, best_so

    def fit_forecast(self, history: pd.Series, horizon: int) -> ForecastResult:
        y = history.astype("float64")
        res, order, so = self._select(y)
        logger.debug("SARIMA(%s)x%s aic=%.1f", order, so, res.aic)

        fc = res.get_forecast(steps=horizon)
        yhat = np.asarray(fc.predicted_mean, dtype="float64")
        ci = fc.conf_int(alpha=0.10)  # 90% interval
        ci = np.asarray(ci, dtype="float64")
        future = self._future_index(history, horizon)
        return ForecastResult(future, yhat, ci[:, 0], ci[:, 1])
