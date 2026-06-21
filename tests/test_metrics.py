"""Tests for error metrics and time-series splitters."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecasting.evaluation import (
    mae, rmse, mape, smape, evaluate,
    train_val_split, rolling_origin_splits,
)


def test_metrics_known_values():
    yt = [100.0, 200.0, 300.0]
    yp = [110.0, 190.0, 330.0]
    assert mae(yt, yp) == pytest.approx((10 + 10 + 30) / 3)
    assert rmse(yt, yp) == pytest.approx(np.sqrt((100 + 100 + 900) / 3))
    assert mape(yt, yp) == pytest.approx(np.mean([10 / 100, 10 / 200, 30 / 300]) * 100)


def test_perfect_forecast_is_zero_error():
    y = [1.0, 2.0, 3.0]
    assert mae(y, y) == 0 and rmse(y, y) == 0 and smape(y, y) == 0


def test_smape_is_symmetric_and_bounded():
    a, b = [100.0], [50.0]
    assert smape(a, b) == pytest.approx(smape(b, a))
    assert 0 <= smape([1.0], [1000.0]) <= 200


def test_evaluate_returns_all_metrics():
    out = evaluate([1.0, 2.0], [1.0, 2.0])
    assert set(out) == {"mae", "rmse", "mape", "smape"}


def test_train_val_split_reserves_tail():
    idx = pd.date_range("2020-01-05", periods=50, freq="W-SUN")
    sp = train_val_split(idx, horizon=8)
    assert len(sp.val_index) == 8
    assert sp.val_index[0] > sp.train_end  # validation strictly after train


def test_rolling_origin_no_leakage():
    idx = pd.date_range("2020-01-05", periods=60, freq="W-SUN")
    splits = rolling_origin_splits(idx, horizon=8, n_folds=3, step=8)
    assert len(splits) == 3
    for sp in splits:
        # Each fold's validation window starts strictly after its train end.
        assert sp.val_index[0] > sp.train_end
        assert len(sp.val_index) == 8
