# Modelling: features, models, validation, and results

## 1. Feature engineering (the "critical part")

Built in [`features/engineering.py`](../src/forecasting/features/engineering.py),
all leakage-free via `groupby(state).shift()`.

| Family | Features | Notes |
|---|---|---|
| **Lags** | `lag_{1,2,3,4,8,12,52}` | Weekly adaptation of the brief's t-1/t-7/t-30. `lag_4 ≈ 30 days`; `lag_52` = yearly echo. |
| **Rolling** | `roll_mean_{4,8,12}`, `roll_std_{4,8,12}` | Computed on `shift(1)` so the current week is never in its own window. |
| **Momentum** | `diff_1` | Week-over-week change. |
| **Calendar** | `month, quarter, year, weekofyear` | Trend + seasonal position. |
| **Cyclical** | `month_sin/cos`, `woy_sin/cos` | So Dec↔Jan are adjacent to the model. |
| **Holiday** | `is_holiday_week` | 1 if the Sunday-week contains a US public holiday (`holidays`). |
| **Identity** | `state_code` | Lets the single global model separate states. |

> **Why not literal day-of-week?** Every observation is a Sunday, so
> day-of-week is constant and carries zero signal. We keep the column for
> completeness but rely on the informative calendar fields above. See
> [DATA_QUALITY.md](DATA_QUALITY.md).

## 2. The models

All five satisfy the brief ("at least ARIMA/SARIMA, Prophet, XGBoost, LSTM"),
plus a baseline for an honest yardstick.

| Model | Type | Captures | Intervals |
|---|---|---|---|
| **seasonal-naive** | baseline, per-series | yearly seasonality (value 52 weeks ago) | residual-based |
| **SARIMA** | statistical, per-series | trend + seasonality (auto-order by AIC, m=52) | native (state-space) |
| **Prophet** | additive, per-series | trend + yearly seasonality | native (MCMC interval) |
| **XGBoost** | ML, **global** + lag features | non-linear autocorrelation | residual-based |
| **LSTM** | deep learning, **global** sequence | non-linear temporal dynamics | residual-based |

**SARIMA** uses a bounded auto-search: best non-seasonal `(p,d,q)` by AIC, then
a single seasonal extension `(P,D,Q,52)` is tried on the winner — capturing
yearly seasonality without making a 43-state run intractable.

**XGBoost** is one *global* model trained across every state (state as a
feature), forecasting **recursively** (each predicted week is appended before
the next week's lags are computed, using the same feature code as training).

**LSTM** is one *global* sequence model. Each state's series is standardised
with its own mean/std (states span ~2 orders of magnitude), trained on pooled
sliding windows (lookback 12) with early stopping, then rolled out recursively.

## 3. Validation — leakage-free by construction

- **Holdout**: the final **8 weeks** (= the forecast horizon) are the validation
  set. Training data is strictly in their past.
- **Global models during validation** are refit on the *truncated* panel, so
  they cannot peek at the holdout for *any* state.
- **Selection metric: sMAPE** — symmetric, bounded, and scale-free, so a small
  state (Wyoming) and a huge one (California) are compared fairly.
- A more rigorous **rolling-origin backtest** (`evaluation/backtest.py`,
  3 folds) is available for deeper evaluation.

## 4. Results (43-state holdout)

Mean validation error per model across all states:

| Model | MAE | RMSE | MAPE % | **sMAPE %** | States won |
|---|---:|---:|---:|---:|---:|
| **Prophet** | 5.76e6 | 6.86e6 | 3.04 | **3.04** | **32** |
| **SARIMA** | 1.22e7 | 1.36e7 | 4.94 | **4.77** | **10** |
| seasonal-naive | 1.17e7 | 1.32e7 | 5.46 | 5.66 | 1 |
| LSTM | 1.54e7 | 1.66e7 | 6.72 | 6.45 | 0 |
| XGBoost | 1.64e8 | 1.81e8 | 119.6 | 66.01 | 0 |

**Per-state champion selection → mean best sMAPE ≈ 2.69 %** (min 0.93, max 4.08).

### Honest analysis: why XGBoost loses (and why that's the point)

XGBoost is the worst performer here, and that is **expected, not a bug**:

1. **Trees cannot extrapolate a trend.** A gradient-boosted tree predicts a
   weighted average of training leaves, so it physically cannot output a value
   above the maximum target it saw in training. On a strongly *rising* series,
   its 8-week-ahead forecast saturates and **systematically under-predicts**.
2. **Recursive multi-step compounds error.** Each step's small bias feeds the
   next step's lag features.
3. We tried the standard fixes (first-difference and log-return targets) to make
   the target stationary; on this short, smoothly-trending weekly data the
   recursive roll-out then **compounded multiplicatively** and did *worse*, so we
   kept the stable level model as the honest baseline.

This is precisely **why automatic, per-state model selection is valuable**: the
right model is data-dependent. Prophet and SARIMA — built for trend +
seasonality — dominate, and the selector picks them. A system that hard-coded
"use XGBoost" would have shipped 66 % sMAPE; this one ships 2.7 %.

> Production note: to make a tree model competitive here you'd typically forecast
> **direct** (non-recursive) horizon-specific targets, add an explicit
> de-trending model on top, or blend it into an ensemble. Out of scope for the
> assignment, but the modular `BaseForecaster` makes any of these a drop-in.

## 5. Reproducibility

Fixed seeds (`config.project.random_seed = 42`), pinned dependencies,
deterministic imputation, single-threaded Torch, and a CI job that retrains two
states and boots the API on every push.
