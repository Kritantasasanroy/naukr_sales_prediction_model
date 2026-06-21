"""Shared pytest fixtures.

``pyproject.toml`` already puts ``src`` on the path (``pythonpath = ["src"]``),
so tests import ``forecasting`` directly without an editable install.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_panel() -> pd.DataFrame:
    """A small, clean weekly panel for 2 states (trend + yearly seasonality)."""
    dates = pd.date_range("2020-01-05", periods=120, freq="W-SUN")
    frames = []
    rng = np.random.default_rng(0)
    for i, state in enumerate(["StateA", "StateB"]):
        t = np.arange(len(dates))
        level = (i + 1) * 1_000_000
        series = (
            level
            + 5_000 * t
            + 200_000 * np.sin(2 * np.pi * t / 52)
            + rng.normal(0, 30_000, len(dates))
        )
        frames.append(
            pd.DataFrame(
                {
                    "state": state,
                    "date": dates,
                    "total": np.clip(series, 0, None),
                    "category": "Beverages",
                    "imputed": False,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
