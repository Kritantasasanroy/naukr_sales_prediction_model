"""Leakage-free time-series validation.

Two splitters:

* :func:`train_val_split` — the simple holdout the pipeline uses by default:
  reserve the final ``horizon`` weeks for validation. Training data is
  always strictly in the past of the validation data, so there is no
  temporal leakage.

* :func:`rolling_origin_splits` — the more rigorous evaluation used by
  ``train --backtest``: slide the origin forward ``n_folds`` times, each
  time forecasting the next ``horizon`` weeks. This estimates how the
  models generalise across multiple recent windows, not just the last one.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Split:
    train_end: pd.Timestamp     # last timestamp in train (inclusive)
    val_index: pd.DatetimeIndex  # the horizon timestamps to score


def train_val_split(index: pd.DatetimeIndex, horizon: int) -> Split:
    """Reserve the final ``horizon`` observations as validation."""
    if len(index) <= horizon + 2:
        raise ValueError(
            f"Series too short ({len(index)}) for horizon {horizon}."
        )
    index = pd.DatetimeIndex(index).sort_values()
    return Split(train_end=index[-horizon - 1], val_index=index[-horizon:])


def rolling_origin_splits(
    index: pd.DatetimeIndex, horizon: int, n_folds: int, step: int | None = None
) -> list[Split]:
    """Generate expanding-window rolling-origin folds (oldest -> newest).

    Fold *k* trains on everything up to ``end - (n_folds-1-k)*step`` and
    validates the following ``horizon`` weeks.
    """
    index = pd.DatetimeIndex(index).sort_values()
    step = step or horizon
    splits: list[Split] = []
    n = len(index)
    for k in range(n_folds):
        val_stop = n - (n_folds - 1 - k) * step
        val_start = val_stop - horizon
        if val_start <= 2:  # need a minimal training history
            continue
        splits.append(
            Split(
                train_end=index[val_start - 1],
                val_index=index[val_start:val_stop],
            )
        )
    if not splits:
        raise ValueError("Series too short for the requested backtest folds.")
    return splits
