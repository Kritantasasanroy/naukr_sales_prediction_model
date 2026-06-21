"""API tests using FastAPI's TestClient.

We inject a small synthetic registry into the app's in-memory state so the
tests are hermetic — they do not depend on a prior training run.
"""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from forecasting.api import main as api_main


@pytest.fixture
def client(monkeypatch):
    dates = pd.date_range("2023-05-14", periods=8, freq="W-SUN")
    forecasts = pd.DataFrame(
        {
            "state": ["California"] * 8 + ["Texas"] * 8,
            "model": ["prophet"] * 8 + ["xgboost"] * 8,
            "date": list(dates) * 2,
            "yhat": list(range(100, 108)) + list(range(200, 208)),
            "yhat_lower": list(range(90, 98)) + list(range(190, 198)),
            "yhat_upper": list(range(110, 118)) + list(range(210, 218)),
        }
    )
    comparison = pd.DataFrame(
        {
            "state": ["California", "California", "Texas", "Texas"],
            "model": ["prophet", "sarima", "xgboost", "prophet"],
            "mae": [1.0, 2.0, 3.0, 4.0],
            "rmse": [1.0, 2.0, 3.0, 4.0],
            "mape": [1.0, 2.0, 3.0, 4.0],
            "smape": [1.0, 2.0, 3.0, 4.0],
            "is_best": [True, False, True, False],
        }
    )
    meta = {
        "project": "test", "horizon_weeks": 8, "selection_metric": "smape",
        "models_evaluated": ["prophet", "xgboost"], "n_states": 2,
        "data_start": "2019-10-06", "last_actual_date": "2023-05-07",
        "forecast_start": "2023-05-14", "forecast_end": "2023-07-02",
        "champion_counts": {"prophet": 1, "xgboost": 1}, "mean_best_smape": 2.0,
        "generated_at": "2026-06-20T00:00:00Z",
        "per_state": {
            "California": {"best_model": "prophet", "mae": 1.0, "rmse": 1.0, "mape": 1.0, "smape": 1.0},
            "Texas": {"best_model": "xgboost", "mae": 3.0, "rmse": 3.0, "mape": 3.0, "smape": 3.0},
        },
    }

    def fake_load():
        api_main.STATE.update(
            {"registry": object(), "forecasts": forecasts, "meta": meta, "comparison": comparison}
        )

    monkeypatch.setattr(api_main, "_load_registry", fake_load)
    with TestClient(api_main.app) as c:
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_registry_loaded"] is True
    assert body["n_states"] == 2


def test_states_list(client):
    r = client.get("/states")
    assert r.status_code == 200
    assert r.json()["states"] == ["California", "Texas"]


def test_forecast_case_insensitive(client):
    r = client.get("/forecast/california")
    assert r.status_code == 200
    body = r.json()
    assert body["state"] == "California"
    assert body["model"] == "prophet"
    assert len(body["forecast"]) == 8
    assert body["forecast"][0]["yhat"] == 100


def test_forecast_horizon_truncates(client):
    r = client.get("/forecast/Texas?horizon=3")
    assert r.status_code == 200
    assert len(r.json()["forecast"]) == 3


def test_forecast_unknown_state_404(client):
    r = client.get("/forecast/Atlantis")
    assert r.status_code == 404


def test_horizon_out_of_range_422(client):
    assert client.get("/forecast/Texas?horizon=99").status_code == 422


def test_best_model_endpoint(client):
    r = client.get("/models/best/texas")
    assert r.status_code == 200
    assert r.json()["best_model"] == "xgboost"


def test_compare_filtered(client):
    r = client.get("/models/compare?state=California")
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) == 2 and all(row["state"] == "California" for row in rows)


def test_metadata_endpoint(client):
    r = client.get("/metadata")
    assert r.status_code == 200
    assert r.json()["n_states"] == 2
