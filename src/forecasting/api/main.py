"""FastAPI application — the serving layer.

Design: the API is a thin, fast READ layer over the registry produced by the
training pipeline (offline-train / online-serve). It loads the forecast
table and metadata once at startup and answers requests from memory, so it
carries none of the heavy modelling dependencies on the hot path.

Run locally:    uvicorn forecasting.api.main:app --reload
Interactive docs at /docs (Swagger) and /redoc.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.responses import RedirectResponse

from forecasting.config import get_config
from forecasting.logging_config import get_logger
from forecasting.pipeline.registry import Registry
from forecasting.api import schemas

logger = get_logger(__name__)
cfg = get_config()

# In-memory state populated at startup.
STATE: dict = {"registry": None, "forecasts": None, "meta": None, "comparison": None}


def _load_registry() -> None:
    reg = Registry.load(cfg)
    if reg.exists():
        STATE["registry"] = reg
        STATE["forecasts"] = reg.forecasts()
        STATE["meta"] = reg.metadata()
        try:
            STATE["comparison"] = reg.comparison()
        except FileNotFoundError:
            STATE["comparison"] = None
        logger.info("Loaded registry: %d states", STATE["meta"].get("n_states"))
    else:
        logger.warning("No registry found — API will report unhealthy until `make train` runs.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_registry()
    yield
    STATE.clear()


app = FastAPI(
    title=cfg.api.title,
    version=cfg.api.version,
    description=(
        "Forecasts the next weeks of beverage sales for each US state. "
        "Each state is served by the model auto-selected as best on a "
        "leakage-free time-series holdout (SARIMA, Prophet, XGBoost, or LSTM)."
    ),
    lifespan=lifespan,
)


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #
def _require_registry():
    if STATE["forecasts"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model registry not loaded. Run `make train` to generate forecasts.",
        )


def _resolve_state(state: str) -> str:
    """Case-insensitive state lookup; 404 with suggestions on miss."""
    fc = STATE["forecasts"]
    known = {s.lower(): s for s in fc["state"].unique()}
    key = state.strip().lower()
    if key not in known:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown state '{state}'. See /states for the full list.",
        )
    return known[key]


# --------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=schemas.HealthResponse, tags=["system"])
def health():
    meta = STATE["meta"] or {}
    return schemas.HealthResponse(
        status="ok" if STATE["forecasts"] is not None else "degraded",
        model_registry_loaded=STATE["forecasts"] is not None,
        n_states=meta.get("n_states"),
        last_actual_date=meta.get("last_actual_date"),
    )


@app.get("/metadata", response_model=schemas.MetadataResponse, tags=["system"])
def metadata():
    _require_registry()
    return STATE["meta"]


@app.get("/states", response_model=schemas.StatesResponse, tags=["forecast"])
def states():
    _require_registry()
    s = sorted(STATE["forecasts"]["state"].unique().tolist())
    return schemas.StatesResponse(n_states=len(s), states=s)


@app.get("/forecast/{state}", response_model=schemas.ForecastResponse, tags=["forecast"])
def forecast(
    state: str = Path(..., description="US state name (case-insensitive)."),
    horizon: int = Query(
        None, ge=1, le=cfg.split.horizon,
        description=f"Weeks to return (1..{cfg.split.horizon}). Defaults to all.",
    ),
):
    """Return the champion-model forecast for one state."""
    _require_registry()
    resolved = _resolve_state(state)
    df = STATE["forecasts"]
    rows = df[df["state"] == resolved].sort_values("date")
    if horizon:
        rows = rows.head(horizon)
    points = [
        schemas.ForecastPoint(
            date=pd.Timestamp(r.date).date(),
            yhat=float(r.yhat),
            yhat_lower=None if pd.isna(r.yhat_lower) else float(r.yhat_lower),
            yhat_upper=None if pd.isna(r.yhat_upper) else float(r.yhat_upper),
        )
        for r in rows.itertuples()
    ]
    return schemas.ForecastResponse(
        state=resolved,
        model=str(rows["model"].iloc[0]),
        horizon=len(points),
        generated_at=(STATE["meta"] or {}).get("generated_at"),
        forecast=points,
    )


@app.get("/models/best/{state}", response_model=schemas.StateMetrics, tags=["models"])
def best_model(state: str = Path(..., description="US state name (case-insensitive).")):
    """Champion model + its validation metrics for one state."""
    _require_registry()
    resolved = _resolve_state(state)
    per_state = (STATE["meta"] or {}).get("per_state", {})
    entry = per_state.get(resolved, {})
    return schemas.StateMetrics(state=resolved, **{k: entry.get(k) for k in
                                                   ("best_model", "mae", "rmse", "mape", "smape")})


@app.get("/models/compare", response_model=list[schemas.ModelComparisonRow], tags=["models"])
def compare(
    state: str = Query(None, description="Optional: filter to one state (case-insensitive)."),
):
    """Full per-state, per-model validation leaderboard."""
    _require_registry()
    comp = STATE["comparison"]
    if comp is None:
        raise HTTPException(status_code=503, detail="Comparison table unavailable.")
    if state:
        resolved = _resolve_state(state)
        comp = comp[comp["state"] == resolved]
    comp = comp.where(pd.notnull(comp), None)
    return comp.to_dict(orient="records")
