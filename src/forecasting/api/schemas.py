"""Pydantic request/response models for the REST API.

These double as the OpenAPI contract (auto-rendered at ``/docs``) and as the
runtime validation layer — bad input is rejected with a clear 422 before it
ever reaches business logic.
"""
from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    model_registry_loaded: bool
    n_states: int | None = None
    last_actual_date: str | None = None


class ForecastPoint(BaseModel):
    date: date
    yhat: float = Field(description="Point forecast (sales).")
    yhat_lower: float | None = Field(None, description="Lower bound of the prediction interval.")
    yhat_upper: float | None = Field(None, description="Upper bound of the prediction interval.")


class ForecastResponse(BaseModel):
    state: str
    model: str = Field(description="The champion model auto-selected for this state.")
    horizon: int
    unit: str = "weekly_sales"
    generated_at: str | None = None
    forecast: list[ForecastPoint]


class StateMetrics(BaseModel):
    state: str
    best_model: str | None = None
    mae: float | None = None
    rmse: float | None = None
    mape: float | None = None
    smape: float | None = None


class ModelComparisonRow(BaseModel):
    state: str
    model: str
    mae: float | None = None
    rmse: float | None = None
    mape: float | None = None
    smape: float | None = None
    is_best: bool | None = None


class StatesResponse(BaseModel):
    n_states: int
    states: list[str]


class MetadataResponse(BaseModel):
    project: str
    horizon_weeks: int
    selection_metric: str
    models_evaluated: list[str]
    n_states: int
    data_start: str
    last_actual_date: str
    forecast_start: str
    forecast_end: str
    champion_counts: dict[str, int]
    mean_best_smape: float
    generated_at: str
