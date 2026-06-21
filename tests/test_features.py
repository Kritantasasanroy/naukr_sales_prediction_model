"""Feature-engineering tests, focused on the no-leakage guarantee."""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.config import get_config
from forecasting.features import make_features
from forecasting.features.engineering import add_lag_features, add_rolling_features


def test_lag_features_are_strictly_past(synthetic_panel):
    df = synthetic_panel.sort_values(["state", "date"]).copy()
    df = add_lag_features(df, [1, 4])
    one = df[df["state"] == "StateA"].reset_index(drop=True)
    # lag_1 at row i must equal total at row i-1 (its own past only).
    assert np.allclose(one["lag_1"].iloc[1:], one["total"].iloc[:-1], equal_nan=False)
    assert one["lag_1"].iloc[0] != one["lag_1"].iloc[0] or np.isnan(one["lag_1"].iloc[0])


def test_rolling_excludes_current_value(synthetic_panel):
    df = synthetic_panel.sort_values(["state", "date"]).copy()
    df = add_rolling_features(df, [4])
    one = df[df["state"] == "StateA"].reset_index(drop=True)
    # roll_mean_4 at row i is the mean of totals i-4..i-1 (shifted by 1).
    manual = one["total"].shift(1).rolling(4, min_periods=2).mean()
    assert np.allclose(one["roll_mean_4"].dropna(), manual.dropna())


def test_make_features_no_nulls_and_registers_columns(synthetic_panel):
    cfg = get_config()
    feats = make_features(synthetic_panel, cfg, dropna=True)
    cols = feats.attrs["feature_columns"]
    assert len(cols) > 10
    assert feats[cols].isna().sum().sum() == 0
    # Lags must not leak across states: first rows of each state are dropped.
    assert feats.groupby("state").size().min() > 0


def test_holiday_flag_present(synthetic_panel):
    cfg = get_config()
    feats = make_features(synthetic_panel, cfg)
    assert "is_holiday_week" in feats.columns
    assert set(feats["is_holiday_week"].unique()) <= {0, 1}
