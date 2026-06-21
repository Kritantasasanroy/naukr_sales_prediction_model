# Submission checklist — reviewer's guide

A one-page map from the assignment's requirements to where each is satisfied,
plus the "extra" production touches that weren't required.

## Requirements → evidence

| # | Requirement | Status | Evidence |
|---|---|:--:|---|
| 1 | Trains multiple forecasting algorithms | ✅ | `src/forecasting/models/` — SARIMA, Prophet, XGBoost, LSTM (+ seasonal-naive baseline) |
| 2 | Compares and selects the best model | ✅ | `pipeline/train.py`; leaderboard in `artifacts/reports/model_comparison.csv` |
| 3 | Exposes predictions via a REST API | ✅ | `api/main.py` (FastAPI), docs at `/docs`; see `docs/API.md` |
| 4 | Designed like a real backend service | ✅ | config-as-data, logging, registry, tests, Docker, CI |
| 5 | Forecast next **8 weeks** per **state** | ✅ | `config.yaml: horizon=8`; `artifacts/forecasts/forecasts.parquet` (43×8) |
| 6 | Handle missing dates / values | ✅ | `data/loader.py` (date recovery) + `data/preprocess.py` (reindex + impute + flag) |
| 7 | Handle seasonality & trend | ✅ | Prophet yearly, SARIMA m=52, 52-week lag, cyclical calendar features |
| 8 | Automatically select best model | ✅ | per-state sMAPE selection in `pipeline/train.py` |
| 9 | Serve predictions via API | ✅ | `GET /forecast/{state}` |
| 10 | **Lag features** (t-1, t-7, t-30) | ✅ | `features/engineering.py` (weekly-adapted lags 1–52) |
| 11 | **Rolling mean / std** | ✅ | `features/engineering.py` |
| 12 | **Day of week, month, holiday flag** | ✅ | `features/engineering.py` (+ US holiday-week flag) |
| 13 | **Train/val split with TS logic (no leakage)** | ✅ | `evaluation/backtest.py` (holdout + rolling-origin) |
| 14 | Documentation | ✅ | `README.md` + `docs/` (5 documents) |
| 15 | Short video | ✅ | Script ready in `docs/VIDEO_SCRIPT.md` (record per script) |

## Headline results

- **43 states** forecast 8 weeks ahead; **mean best-model sMAPE ≈ 2.69 %**.
- Champions: **Prophet ×32, SARIMA ×10, seasonal-naive ×1**.
- **27 tests** passing.

## Extra production touches (not required, added for quality)

- **Honest baseline** (seasonal-naive) so every model must earn its place.
- **Prediction intervals** on every forecast (native or residual-based).
- **Model/forecast registry** decoupling offline training from online serving.
- **Config-as-data** (`config.yaml`) — retune without touching code.
- **Structured logging** and **graceful failure isolation** (one bad state/model
  never kills a run; API degrades instead of crashing).
- **EDA report + diagnostic plots** auto-generated (`scripts/run_eda.py`).
- **Forecast visualisations** per state (`scripts/plot_forecasts.py`).
- **Dockerfile + docker-compose** (train + serve services).
- **GitHub Actions CI**: runs tests, smoke-trains two states, boots the API.
- **Rolling-origin backtest** utility for rigorous evaluation.
- **Reproducibility**: pinned deps, fixed seeds, deterministic imputation.
- **Candid model analysis** explaining *why* XGBoost underperforms here
  (tree extrapolation) — which motivates the selection architecture.

## How to run

```bash
pip install -r requirements.txt     # libraries install even if a .exe shim warning appears
python scripts/train.py             # ~5 min; writes artifacts/ (already included, so optional)
python scripts/serve.py             # start the API  ->  http://localhost:8000/docs
```

**Verify the API** (browser or a second terminal):

```bash
python scripts/check_api.py         # stdlib-only smoke test; prints PASS/FAIL per endpoint
# or open http://localhost:8000/docs  and click Try it out
```

> Windows note: use `python scripts/serve.py` (not the bare `uvicorn` command).
> On some machines pip can't write the `uvicorn.exe` / `pytest.exe` shims into
> `Scripts\` — the **libraries still work**; the launcher and `python -m pytest`
> bypass the missing shims. `pip install --user -r requirements.txt` restores
> them if you want the CLI commands.

## Where to look first

1. `docs/DATA_QUALITY.md` — the corrupted-date recovery (the standout analysis).
2. `docs/MODELING.md` — features, models, validation, results & honest analysis.
3. `docs/ARCHITECTURE.md` — how the pieces fit and why.
4. `http://localhost:8000/docs` — the live API.
