"""Facebook Prophet forecaster.

Prophet handles trend + yearly seasonality with native, well-calibrated
prediction intervals, which makes it a strong member of the ensemble for
weekly retail-style series. Intra-week ("weekly") seasonality is disabled
because every observation is a Sunday — there is no sub-weekly signal to
learn.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from forecasting.models.base import BaseForecaster, ForecastResult

# Silence Prophet/cmdstanpy chatter at import time.
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)


class ProphetForecaster(BaseForecaster):
    name = "prophet"
    is_global = False

    def fit_forecast(self, history: pd.Series, horizon: int) -> ForecastResult:
        from prophet import Prophet

        pcfg = self.cfg.models.prophet
        df = pd.DataFrame({"ds": history.index, "y": history.to_numpy("float64")})

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = Prophet(
                yearly_seasonality=pcfg.yearly_seasonality,
                weekly_seasonality=pcfg.weekly_seasonality,
                daily_seasonality=pcfg.daily_seasonality,
                seasonality_mode=pcfg.seasonality_mode,
                interval_width=pcfg.interval_width,
            )
            m.fit(df)
            future = m.make_future_dataframe(periods=horizon, freq="W-SUN")
            fc = m.predict(future).tail(horizon)

        dates = pd.DatetimeIndex(fc["ds"].to_numpy())
        return ForecastResult(
            dates,
            fc["yhat"].to_numpy("float64"),
            fc["yhat_lower"].to_numpy("float64"),
            fc["yhat_upper"].to_numpy("float64"),
        )
