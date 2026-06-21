"""The training pipeline: validate -> select -> refit -> forecast -> persist.

Flow
----
1. Load + clean + build the gap-free weekly panel.
2. **Validation** on a leakage-free holdout (the last ``horizon`` weeks):
   every model forecasts that window; we score each per state.
   * Global models (XGBoost, LSTM) are fit ONCE on the truncated panel.
   * Per-series models (SARIMA, Prophet, seasonal_naive) are fit per state.
3. **Selection**: per state, pick the model with the lowest sMAPE.
4. **Refit** on the FULL history and produce the genuine future
   ``horizon``-week forecast using each state's champion model.
5. **Persist** forecasts, the full comparison table, and run metadata.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from forecasting.config import Config, get_config
from forecasting.data import clean, load_raw, build_panel, to_series
from forecasting.data.preprocess import list_states
from forecasting.evaluation import evaluate
from forecasting.logging_config import get_logger
from forecasting.models import build_model
from forecasting.pipeline.registry import Registry

logger = get_logger(__name__)


def _fit_global_models(panel: pd.DataFrame, enabled: list[str], cfg: Config) -> dict:
    models = {}
    for name in enabled:
        m = build_model(name, cfg)
        if m.is_global:
            t0 = time.time()
            m.fit(panel)
            logger.info("Fit global model '%s' in %.1fs", name, time.time() - t0)
            models[name] = m
    return models


def _forecast_one(name, cfg, state, history, horizon, global_models):
    """Produce a forecast for (state, model), branching on global vs per-series."""
    model = global_models.get(name)
    if model is not None:                      # global
        return model.forecast(state, history, horizon)
    return build_model(name, cfg).fit_forecast(history, horizon)  # per-series


def run_training(
    cfg: Config | None = None,
    states: list[str] | None = None,
) -> dict:
    cfg = cfg or get_config()
    t_start = time.time()
    horizon = int(cfg.split.horizon)
    enabled = list(cfg.models.enabled)
    metric = cfg.models.selection_metric

    # 1) Data ----------------------------------------------------------
    panel = build_panel(clean(load_raw(cfg), cfg), cfg)
    all_states = list_states(panel)
    states = states or cfg.states_for_run or all_states
    states = [s for s in states if s in set(all_states)]
    logger.info("Training on %d/%d states, horizon=%d weeks", len(states), len(all_states), horizon)

    grid = np.sort(panel["date"].unique())
    val_dates = pd.DatetimeIndex(grid[-horizon:])
    cutoff = pd.Timestamp(grid[-horizon - 1])
    train_panel = panel[panel["date"] <= cutoff]

    # 2) Validation ----------------------------------------------------
    val_global = _fit_global_models(train_panel, enabled, cfg)
    rows = []
    for i, state in enumerate(states, 1):
        series = to_series(panel, state)
        train_series = series[series.index <= cutoff]
        val_actual = series.reindex(val_dates).to_numpy("float64")
        for name in enabled:
            try:
                res = _forecast_one(name, cfg, state, train_series, horizon, val_global)
                m = evaluate(val_actual, res.yhat)
            except Exception as exc:  # a model failing on one state must not kill the run
                logger.warning("VAL %s/%s failed: %s", state, name, exc)
                m = {k: np.nan for k in ("mae", "rmse", "mape", "smape")}
            rows.append({"state": state, "model": name, **m})
        if i % 10 == 0 or i == len(states):
            logger.info("Validation progress: %d/%d states", i, len(states))

    comparison = pd.DataFrame(rows)

    # 3) Selection -----------------------------------------------------
    valid = comparison.dropna(subset=[metric])
    best_idx = valid.groupby("state")[metric].idxmin()
    best = valid.loc[best_idx, ["state", "model", metric]].set_index("state")
    best_model_by_state = best["model"].to_dict()
    comparison["is_best"] = [
        best_model_by_state.get(s) == m for s, m in zip(comparison["state"], comparison["model"])
    ]

    # 4) Refit on FULL history + future forecast -----------------------
    full_global = _fit_global_models(panel, enabled, cfg)
    forecast_frames = []
    for state in states:
        series = to_series(panel, state)
        champ = best_model_by_state.get(state, "seasonal_naive")
        try:
            res = _forecast_one(champ, cfg, state, series, horizon, full_global)
        except Exception as exc:
            logger.warning("FINAL %s/%s failed (%s) -> seasonal_naive fallback", state, champ, exc)
            champ = "seasonal_naive"
            res = build_model(champ, cfg).fit_forecast(series, horizon)
        forecast_frames.append(res.to_frame(state, champ))

    forecasts = pd.concat(forecast_frames, ignore_index=True)

    # 5) Persist -------------------------------------------------------
    champ_counts = pd.Series(best_model_by_state).value_counts().to_dict()

    def _state_meta(s: str) -> dict:
        champ = best_model_by_state.get(s)
        entry = {"best_model": champ}
        match = valid[(valid["state"] == s) & (valid["model"] == champ)]
        if not match.empty:
            metrics = match[["mae", "rmse", "mape", "smape"]].iloc[0]
            entry.update({k: float(v) for k, v in metrics.items()})
        return entry

    per_state_meta = {s: _state_meta(s) for s in states}
    meta = {
        "project": cfg.project.name,
        "horizon_weeks": horizon,
        "selection_metric": metric,
        "models_evaluated": enabled,
        "n_states": len(states),
        "data_start": str(pd.Timestamp(grid[0]).date()),
        "last_actual_date": str(pd.Timestamp(grid[-1]).date()),
        "forecast_start": str(forecasts["date"].min().date()),
        "forecast_end": str(forecasts["date"].max().date()),
        "champion_counts": champ_counts,
        "validation_cutoff": str(cutoff.date()),
        "mean_best_smape": float(best[metric].mean()),
        "per_state": per_state_meta,
        "training_seconds": round(time.time() - t_start, 1),
    }

    Registry(cfg).save(forecasts, comparison, meta)
    logger.info(
        "DONE in %.1fs | champions: %s | mean best %s=%.2f",
        meta["training_seconds"], champ_counts, metric, meta["mean_best_smape"],
    )
    return meta
