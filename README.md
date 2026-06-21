# State Beverage Sales — End-to-End Time-Series Forecasting System

> Forecasts the **next 8 weeks** of beverage sales for **each US state**, trains
> and compares **four+ model families**, automatically selects the best model
> **per state**, and serves the results through a production-style **REST API**.

Built for the Data Science assignment *"End-to-End Time Series Forecasting
System with API"*. It is structured like a real backend service: clean
package layout, configuration-as-data, leakage-free validation, an offline
training pipeline that writes a model **registry**, and a thin, fast serving
layer that reads it.

---

## TL;DR results

| Metric | Value |
|---|---|
| States forecast | **43** |
| Forecast horizon | **8 weeks** (weekly cadence) |
| Models compared per state | seasonal-naive · SARIMA · Prophet · XGBoost · LSTM |
| Selection metric | **sMAPE** (scale-free, fair across states) |
| **Mean best-model sMAPE** | **≈ 2.7 %** |
| Champion mix | Prophet ×32 · SARIMA ×10 · seasonal-naive ×1 |
| Tests | **27 passing** (`pytest`) |

The single most important finding lives in **[docs/DATA_QUALITY.md](docs/DATA_QUALITY.md)**:
the `Date` column was silently corrupted by Excel (day/month swap), and
recovering it is what makes the whole problem well-posed.

---

## Architecture at a glance

```
                 ┌──────────────────────── OFFLINE (training) ────────────────────────┐
  Data.xlsx ──►  load + clean (date recovery)  ──►  weekly panel (43 × 188, gap-free)
                                                            │
                                          feature engineering (lags, rolling, calendar, holidays)
                                                            │
                 ┌──────────────────────────────────────────┼───────────────────────┐
                 │   leakage-free holdout (last 8 weeks)     │                       │
                 ▼                                           ▼                       │
        per-series models                          global models                    │
   (SARIMA, Prophet, naive)                     (XGBoost, LSTM)                       │
                 └───────────────► validate ◄──────────────┘                         │
                                       │                                             │
                          select best model PER STATE (sMAPE)                        │
                                       │                                             │
                          refit champion on full history ──► 8-week forecast         │
                                       │                                             │
                              ┌────────▼─────────┐                                   │
                              │   REGISTRY       │  forecasts.parquet                │
                              │  (artifacts/)    │  model_comparison.csv             │
                              └────────┬─────────┘  registry.json                    │
                 └──────────────────────┼──────────────────────────────────────────┘
                                        │
                 ┌──────────────────────▼───────── ONLINE (serving) ────────────────┐
                 │            FastAPI  (reads registry, no ML on hot path)           │
                 │   /health  /states  /forecast/{state}  /models/best  /metadata    │
                 └───────────────────────────────────────────────────────────────────┘
```

Why this split? It mirrors how forecasting runs in production: **train offline,
serve online.** The API has no heavy modelling dependencies on the request
path — it answers from a precomputed, versioned registry in milliseconds.

---

## Quickstart

```bash
# 1) Install (CPU-only Torch is fine)
pip install -r requirements.txt

# 2) Train: clean data, compare models, select best per state, write registry
python scripts/train.py                 # ~5 min for all 43 states on a laptop CPU
#   make train       (equivalent)

# 3) Serve the REST API  (launcher works even if `uvicorn` isn't on PATH)
python scripts/serve.py
#   make serve       (equivalent)
#   uvicorn forecasting.api.main:app --port 8000   (if PYTHONPATH=src and uvicorn on PATH)
#   -> open http://localhost:8000/docs  for interactive Swagger UI

# 4) (optional) EDA + forecast plots
python scripts/run_eda.py
python scripts/plot_forecasts.py
```

### Verify it's working

The server runs in the foreground, so check it from a **browser** or a
**second terminal**.

**Easiest — browser:** open **http://localhost:8000/docs** (interactive Swagger
UI; click any endpoint → *Try it out* → *Execute*). Or hit a URL directly:
`http://localhost:8000/health`, `http://localhost:8000/forecast/California`.

**One-command smoke check (second terminal, stdlib only):**
```bash
python scripts/check_api.py                 # or --port 9000 to match your server
# -> hits /health, /states, /forecast, /models/best, /metadata and prints PASS/FAIL
```

**Or curl / PowerShell:**
```bash
curl http://localhost:8000/health
curl "http://localhost:8000/forecast/California?horizon=4"
```
```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod "http://localhost:8000/forecast/Texas?horizon=4"
```

> **Windows note.** Run the `python ...` lines directly (they are what the
> Makefile wraps). Use **`python scripts/serve.py`** to start the API — it works
> even when pip couldn't install the `uvicorn.exe` console script (a known
> Windows `Scripts\` permissions quirk; the library still works). If `pip
> install` warns about failing to write a `.exe`, the *libraries* installed
> fine — only the optional CLI shims didn't; re-running with `pip install --user
> -r requirements.txt` writes them to a user-writable location.

### Docker

```bash
docker compose run --rm trainer    # generate artifacts into ./artifacts
docker compose up api              # serve on http://localhost:8000
```

---

## What the system does (mapped to the brief)

| Requirement | Where it lives |
|---|---|
| Trains multiple forecasting algorithms | `src/forecasting/models/` (SARIMA, Prophet, XGBoost, LSTM, + baseline) |
| Compares & selects the best model | `pipeline/train.py` → per-state sMAPE selection |
| Exposes predictions via a REST API | `api/main.py` (FastAPI + OpenAPI docs) |
| Designed like a real backend service | config-as-data, logging, registry, tests, Docker, CI |
| Forecast next 8 weeks per state | `config.yaml: split.horizon = 8`; output in `artifacts/forecasts` |
| Handle missing dates / values | `data/loader.py` (date recovery) + `data/preprocess.py` (reindex + impute) |
| Handle seasonality & trend | Prophet yearly, SARIMA m=52, 52-week lags, cyclical calendar features |
| Auto-select best model | `pipeline/train.py` |
| Lag features (t-1, t-7, t-30) | `features/engineering.py` (weekly-adapted lags 1–52) |
| Rolling mean / std | `features/engineering.py` |
| Day-of-week, month, holiday flag | `features/engineering.py` (+ US holiday-week flag) |
| Leakage-free train/val split | `evaluation/backtest.py` (holdout + rolling-origin) |

---

## Project layout

```
.
├── config.yaml                 # single source of truth for all tunables
├── requirements.txt
├── Dockerfile / docker-compose.yml / Makefile
├── data/raw/Data.xlsx          # source workbook
├── src/forecasting/
│   ├── config.py               # typed YAML config access
│   ├── logging_config.py
│   ├── data/                   # loader (date recovery) + preprocess (panel)
│   ├── features/               # lag / rolling / calendar / holiday features
│   ├── models/                 # base + 5 forecasters behind one interface
│   ├── evaluation/             # metrics + leakage-free splitters
│   ├── pipeline/               # train orchestration + registry
│   └── api/                    # FastAPI app + pydantic schemas
├── scripts/                    # train.py, serve.py, check_api.py, run_eda.py, plot_forecasts.py
├── tests/                      # 27 tests (data, features, metrics, models, api)
├── artifacts/                  # generated: registry, forecasts, reports, plots
└── docs/                       # DATA_QUALITY, ARCHITECTURE, MODELING, API, VIDEO_SCRIPT
```

---

## Documentation index

- **[docs/DATA_QUALITY.md](docs/DATA_QUALITY.md)** — the corrupted-date detective story and the recovery proof.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — components, data flow, design decisions.
- **[docs/MODELING.md](docs/MODELING.md)** — the five models, features, validation, results & honest analysis.
- **[docs/API.md](docs/API.md)** — every endpoint with example requests/responses.
- **[SUBMISSION.md](SUBMISSION.md)** — reviewer's checklist mapping requirements → evidence.

---

## Engineering choices worth calling out

- **Config-as-data.** Every knob (lags, model grids, horizon, selection metric)
  lives in `config.yaml`; no code edits to retune.
- **One model interface, two execution modes.** Per-series models fit per
  state; global models (XGBoost, LSTM) fit once across the whole panel and are
  queried per state — more data-efficient and realistic.
- **Honest baselines.** A seasonal-naive model competes on equal footing; a
  model that can't beat "same week last year" should never ship.
- **Leakage is designed out.** Lags/rollings are built with `groupby(state).shift()`;
  validation reserves the final 8 weeks; global models are refit on the
  truncated panel during validation.
- **Prediction intervals everywhere.** Native (SARIMA, Prophet) or
  residual-based (naive, XGBoost, LSTM) — forecasts ship with uncertainty.
- **Reproducible.** Fixed seeds, pinned deps, deterministic imputation, CI that
  trains two states and boots the API.
