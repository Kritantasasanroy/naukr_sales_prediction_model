# Architecture

## Design philosophy

The system is built around one production reality: **forecasting is trained
offline and served online.** Training is heavy, occasional, and batch; serving
is light, frequent, and latency-sensitive. Mixing them produces fragile
services. So the codebase has a hard seam — the **registry** — between a
training pipeline that *writes* and an API that only *reads*.

```
data → clean → features → train/select → REGISTRY → API → client
        └──────────── offline (batch) ────────────┘   └─ online ─┘
```

## Components

| Layer | Module | Responsibility |
|---|---|---|
| Config | `config.py` | Typed access to `config.yaml`; the single source of tunables. |
| Logging | `logging_config.py` | Uniform, level-controlled logging across pipeline + API. |
| Data | `data/loader.py` | Read workbook, **recover corrupted dates**, validate weekly grid. |
| Data | `data/preprocess.py` | Reindex to full grid, impute gaps, expose per-state series. |
| Features | `features/engineering.py` | Lags, rolling stats, calendar, holiday-week flag (leakage-free). |
| Models | `models/*.py` | 5 forecasters behind one `BaseForecaster` interface. |
| Evaluation | `evaluation/metrics.py` | MAE, RMSE, MAPE, sMAPE. |
| Evaluation | `evaluation/backtest.py` | Holdout + rolling-origin splitters (no leakage). |
| Pipeline | `pipeline/train.py` | Validate → select → refit → forecast → persist. |
| Pipeline | `pipeline/registry.py` | The read/write contract for artifacts. |
| Serving | `api/main.py`, `api/schemas.py` | FastAPI app + pydantic I/O contracts. |

## The model interface

Two model families share `BaseForecaster`, and the pipeline branches on
`is_global`:

- **Per-series** (`is_global = False`): `SeasonalNaive`, `SarimaForecaster`,
  `ProphetForecaster`. Fit independently on one state's history via
  `fit_forecast(history, horizon)`.
- **Global** (`is_global = True`): `XGBForecaster`, `LSTMForecaster`. Fit once
  across the **entire** panel (`fit(panel)`), then queried per state
  (`forecast(state, history, horizon)`). Global models borrow strength across
  all 43 states and standardise/encode state identity internally.

This abstraction is why adding a model is a ~80-line file plus one registry
entry — nothing else changes.

## Data flow (training)

1. **Load & clean** — `loader.clean()` recovers dates and asserts the weekly
   grid (see [DATA_QUALITY.md](DATA_QUALITY.md)).
2. **Panel** — `preprocess.build_panel()` yields a gap-free `43 × 188` panel.
3. **Validation** — reserve the last **8 weeks** as a holdout. Global models are
   refit on the *truncated* panel so validation never sees the future. Every
   model forecasts the holdout; we score per state.
4. **Selection** — per state, pick the model with the lowest **sMAPE**.
5. **Refit & forecast** — refit each state's champion on the **full** history
   and produce the genuine future 8-week forecast (with intervals).
6. **Persist** — write `forecasts.parquet`, `model_comparison.csv`,
   `registry.json`.

## Data flow (serving)

On startup the API loads the registry into memory once (FastAPI `lifespan`).
Each request is an in-memory lookup → pydantic-validated JSON. No model
inference, no file I/O, no pandas heavy lifting on the hot path. If the registry
is missing, `/health` reports `degraded` and forecast routes return `503` with a
clear "run `make train`" message rather than crashing.

## Failure isolation

- A model that throws on one state logs a warning and yields NaN metrics; it is
  simply skipped during selection — one bad fit never kills a 43-state run.
- The final forecast step falls back to `seasonal_naive` if a champion refit
  fails, so every state always gets a forecast.

## Extensibility

- **New model**: implement `BaseForecaster`, add it to the `models` registry and
  `config.yaml: models.enabled`.
- **New feature**: add it in `features/engineering.py`; it flows to XGBoost
  automatically via the `feature_columns` registry.
- **New horizon / cadence**: change `config.yaml: split.horizon` / `data.freq`.
- **Online (on-demand) inference**: the global model objects are reusable; a
  `/forecast?refit=true` route could call them live — the interface already
  supports it.
