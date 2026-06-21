"""Light model tests: forecast shape, non-negativity, recursive global path.

Heavy stochastic models (Prophet/LSTM) are exercised end-to-end by the
training smoke run, not here, to keep the unit suite fast and deterministic.
"""
from __future__ import annotations

import numpy as np

from forecasting.config import get_config
from forecasting.data.preprocess import to_series
from forecasting.models import build_model
from forecasting.models.base import ForecastResult


def test_seasonal_naive_repeats_last_season(synthetic_panel):
    cfg = get_config()
    s = to_series(synthetic_panel, "StateA")
    m = build_model("seasonal_naive", cfg)
    res = m.fit_forecast(s, horizon=8)
    assert isinstance(res, ForecastResult)
    assert len(res.yhat) == 8
    assert np.all(res.yhat >= 0)
    # 1-season-ago values (52 weeks back) drive the forecast.
    assert res.yhat[0] == s.to_numpy()[-52]


def test_forecast_result_to_frame_clips_negatives(synthetic_panel):
    cfg = get_config()
    s = to_series(synthetic_panel, "StateA")
    res = build_model("seasonal_naive", cfg).fit_forecast(s, horizon=8)
    res.yhat[:] = -100  # force negatives
    df = res.to_frame("StateA", "seasonal_naive")
    assert (df["yhat"] >= 0).all()
    assert list(df.columns) == ["state", "model", "date", "yhat", "yhat_lower", "yhat_upper"]


def test_xgboost_global_recursive_forecast(synthetic_panel):
    cfg = get_config()
    m = build_model("xgboost", cfg)
    m.fit(synthetic_panel)  # global fit across both states
    s = to_series(synthetic_panel, "StateB")
    res = m.forecast("StateB", s, horizon=8)
    assert len(res.yhat) == 8
    assert np.all(np.isfinite(res.yhat)) and np.all(res.yhat >= 0)
    # Forecast should be in a plausible neighbourhood of recent history.
    assert res.yhat.mean() > 0.3 * s.iloc[-12:].mean()
