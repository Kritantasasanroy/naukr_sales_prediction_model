"""Forecasting models behind a common interface.

Two families share :class:`BaseForecaster`:

* **Per-series** models (``is_global = False``) are fit independently on one
  state's history: ``SeasonalNaive``, ``SarimaForecaster``,
  ``ProphetForecaster``.
* **Global** models (``is_global = True``) are fit once across every state
  (state is a feature) and then queried per state: ``XGBForecaster``,
  ``LSTMForecaster``.

``build_model(name, cfg)`` is the factory used by the training pipeline.
"""
from forecasting.models.base import BaseForecaster, ForecastResult
from forecasting.models.baselines import SeasonalNaive
from forecasting.models.sarima import SarimaForecaster
from forecasting.models.prophet_model import ProphetForecaster
from forecasting.models.xgboost_model import XGBForecaster
from forecasting.models.lstm_model import LSTMForecaster

_REGISTRY = {
    "seasonal_naive": SeasonalNaive,
    "sarima": SarimaForecaster,
    "prophet": ProphetForecaster,
    "xgboost": XGBForecaster,
    "lstm": LSTMForecaster,
}


def build_model(name: str, cfg) -> BaseForecaster:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Known: {list(_REGISTRY)}")
    return _REGISTRY[name](cfg)


__all__ = [
    "BaseForecaster", "ForecastResult", "build_model",
    "SeasonalNaive", "SarimaForecaster", "ProphetForecaster",
    "XGBForecaster", "LSTMForecaster",
]
