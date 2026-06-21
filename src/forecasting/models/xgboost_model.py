"""Global XGBoost forecaster with lag features.

A SINGLE gradient-boosted model is trained across every state (state is a
categorical feature), which lets the model borrow strength across the panel
— far more data-efficient than 43 tiny per-state models. Multi-step
forecasts are produced **recursively**: each predicted week is appended to
the history before the next week's lag/rolling features are computed, using
the exact same feature code as training (train/inference parity).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.features.engineering import make_features, FEATURE_COLUMNS
from forecasting.logging_config import get_logger
from forecasting.models.base import BaseForecaster, ForecastResult

logger = get_logger(__name__)


class XGBForecaster(BaseForecaster):
    name = "xgboost"
    is_global = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.model = None
        self.feature_cols: list[str] = []
        self.state_codes: dict[str, int] = {}
        self.resid_std: dict[str, float] = {}
        self._category: dict[str, str] = {}

    def fit(self, panel: pd.DataFrame) -> "XGBForecaster":
        import xgboost as xgb

        feats = make_features(panel, self.cfg, dropna=True)
        self.feature_cols = feats.attrs.get("feature_columns", list(FEATURE_COLUMNS))
        # Persist the state -> code mapping so inference matches training.
        self.state_codes = (
            feats[["state", "state_code"]].drop_duplicates()
            .set_index("state")["state_code"].to_dict()
        )
        self._category = panel.groupby("state")["category"].first().to_dict()

        # NOTE ON MODEL CHOICE (see docs/MODELING.md): we train XGBoost on the
        # raw LEVEL with lag/rolling/calendar features. This is the canonical
        # "tree model with lag features" the brief asks for. Tree ensembles
        # extrapolate a rising trend poorly (they cannot predict beyond the
        # target range seen in training), so on this strongly-trending data
        # XGBoost is deliberately *not* expected to beat the statistical
        # models — and the automatic selector correctly rarely picks it. We
        # tried differencing / log-returns to remove the trend, but recursive
        # multi-step then compounds small biases multiplicatively and was
        # worse; the stable level model is the honest baseline we keep.
        feats = feats.assign(_target=feats["total"].to_numpy())

        # Temporal split for early stopping: last 2*horizon weeks as eval.
        horizon = int(self.cfg.split.horizon)
        cutoff = feats["date"].sort_values().unique()
        cutoff = cutoff[-2 * horizon] if len(cutoff) > 2 * horizon else cutoff[len(cutoff) // 2]
        tr = feats[feats["date"] < cutoff]
        va = feats[feats["date"] >= cutoff]

        params = dict(self.cfg.models.xgboost)
        early = params.pop("early_stopping_rounds", 50)
        self.model = xgb.XGBRegressor(
            **params,
            objective="reg:squarederror",
            random_state=self.cfg.project.random_seed,
            n_jobs=0,
            early_stopping_rounds=early,
        )
        self.model.fit(
            tr[self.feature_cols], tr["_target"],
            eval_set=[(va[self.feature_cols], va["_target"])],
            verbose=False,
        )

        # Per-state residual std (for prediction intervals).
        pred_level = self.model.predict(feats[self.feature_cols])
        feats = feats.assign(_resid=feats["total"].to_numpy() - pred_level)
        self.resid_std = feats.groupby("state")["_resid"].std().to_dict()
        logger.info("XGBoost trained (level target): %d rows, best_iter=%s",
                    len(tr), getattr(self.model, "best_iteration", "n/a"))
        return self

    def forecast(self, state: str, history: pd.Series, horizon: int) -> ForecastResult:
        if self.model is None:
            raise RuntimeError("XGBForecaster.fit must be called before forecast.")

        freq = pd.infer_freq(history.index) or "W-SUN"
        offset = pd.tseries.frequencies.to_offset(freq)
        work = pd.DataFrame(
            {
                "state": state,
                "date": pd.DatetimeIndex(history.index),
                "total": history.to_numpy("float64"),
                "category": self._category.get(state, "NA"),
            }
        )
        code = self.state_codes.get(state, 0)
        preds = []
        for _ in range(horizon):
            next_date = work["date"].iloc[-1] + offset
            work = pd.concat(
                [work, pd.DataFrame([{"state": state, "date": next_date,
                                      "total": np.nan, "category": work["category"].iloc[0]}])],
                ignore_index=True,
            )
            feats = make_features(work, self.cfg, dropna=False)
            last = feats.iloc[[-1]]
            x = last[self.feature_cols].copy()
            x["state_code"] = code  # ensure global mapping, not local cat code
            yhat = max(float(self.model.predict(x)[0]), 0.0)
            work.iloc[-1, work.columns.get_loc("total")] = yhat
            preds.append(yhat)

        yhat = np.asarray(preds, dtype="float64")
        future = self._future_index(history, horizon)
        std = float(self.resid_std.get(state, np.nanstd(np.diff(history.to_numpy()))))
        lower, upper = self._residual_interval(yhat, std if np.isfinite(std) else 0.0)
        return ForecastResult(future, yhat, lower, upper)
