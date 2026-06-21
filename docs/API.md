# REST API reference

FastAPI app: [`forecasting.api.main:app`](../src/forecasting/api/main.py).
Interactive docs (auto-generated) at **`/docs`** (Swagger) and **`/redoc`**.

```bash
python scripts/serve.py                 # robust launcher (no PATH/PYTHONPATH setup)
# or, if uvicorn is on PATH and PYTHONPATH=src:
# uvicorn forecasting.api.main:app --reload --port 8000
```

The API serves **precomputed** forecasts from the registry — fast, stateless,
and free of ML dependencies on the request path. Run `make train` first to
populate the registry.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness + whether the registry is loaded. |
| GET | `/metadata` | Run metadata: horizon, champions, data range, mean sMAPE. |
| GET | `/states` | List of all forecastable states. |
| GET | `/forecast/{state}` | 8-week forecast (+ interval) for one state. |
| GET | `/models/best/{state}` | Champion model + its validation metrics. |
| GET | `/models/compare` | Full per-state, per-model validation leaderboard. |
| GET | `/` | Redirects to `/docs`. |

State names are **case-insensitive** (`california` == `California`).

---

### `GET /health`
```json
{ "status": "ok", "model_registry_loaded": true, "n_states": 43,
  "last_actual_date": "2023-05-07" }
```
Returns `status: "degraded"` (HTTP 200) if no registry is loaded yet.

### `GET /forecast/{state}?horizon=<1..8>`
`horizon` is optional (defaults to all 8 weeks); out-of-range values get a `422`.

```bash
curl "http://localhost:8000/forecast/California?horizon=2"
```
```json
{
  "state": "California",
  "model": "prophet",
  "horizon": 2,
  "unit": "weekly_sales",
  "generated_at": "2026-06-19T21:07:41Z",
  "forecast": [
    { "date": "2023-05-14", "yhat": 860458065.4,
      "yhat_lower": 807103149.1, "yhat_upper": 923685291.7 },
    { "date": "2023-05-21", "yhat": 864406481.5,
      "yhat_lower": 809963676.6, "yhat_upper": 923140946.5 }
  ]
}
```

### `GET /models/best/{state}`
```json
{ "state": "Texas", "best_model": "prophet",
  "mae": 23148741.6, "rmse": 27809245.5, "mape": 2.53, "smape": 2.56 }
```

### `GET /models/compare?state=California`
Returns one row per model with `mae/rmse/mape/smape` and an `is_best` flag.
Omit `state` for the full 43×5 leaderboard.

### `GET /metadata`
```json
{ "project": "state-beverage-forecaster", "horizon_weeks": 8,
  "selection_metric": "smape", "n_states": 43,
  "data_start": "2019-10-06", "last_actual_date": "2023-05-07",
  "forecast_start": "2023-05-14", "forecast_end": "2023-07-02",
  "champion_counts": { "prophet": 32, "sarima": 10, "seasonal_naive": 1 },
  "mean_best_smape": 2.69, "generated_at": "..." }
```

## Error handling

| Status | When |
|---|---|
| `404` | Unknown state (message points to `/states`). |
| `422` | Invalid query param (e.g. `horizon=99`) — pydantic validation. |
| `503` | Registry not trained yet — message tells you to run `make train`. |

## Notes

- All `yhat*` values are clipped at 0 (sales cannot be negative).
- `yhat_lower/upper` form a ~90 % prediction interval (native for SARIMA/Prophet,
  residual-based for the others).
- Schemas are defined in [`api/schemas.py`](../src/forecasting/api/schemas.py)
  and double as the OpenAPI contract.
