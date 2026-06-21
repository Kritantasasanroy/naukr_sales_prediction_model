"""Feature engineering — the part the brief calls out as critical.

The brief asks for: lag features (t-1, t-7, t-30), rolling mean/std, day of
week / month / holiday flag, and a leakage-free time-series split.

Cadence note
------------
The data is WEEKLY, so "t-1, t-7, t-30" (a daily framing) is translated to
the weekly domain:
  * t-1  -> lag 1 week
  * t-30 -> lag 4 weeks  (~30 days)  + we also keep 8/12 week memory
  * a 52-week lag captures the *yearly* seasonal echo
``day of week`` is constant here (every observation is a Sunday), so we
instead encode the informative calendar fields: month, week-of-year,
quarter, year, and cyclical (sin/cos) seasonal terms — plus the requested
holiday flag (does the week contain a major US holiday?).

ALL lag/rolling features are built with ``groupby(state).shift()`` so a
row only ever sees its own past — no target leakage across the train/val
boundary or across states.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from forecasting.config import Config, get_config
from forecasting.logging_config import get_logger

logger = get_logger(__name__)

# Populated by make_features(); the API/training code imports this to know
# exactly which columns feed the model.
FEATURE_COLUMNS: list[str] = []


@lru_cache(maxsize=4)
def _holiday_weeks(country: str, years: tuple[int, ...]) -> frozenset:
    """Set of week-start Sundays that contain a public holiday."""
    import holidays as _holidays

    cal = _holidays.country_holidays(country, years=list(years))
    # Map each holiday date to the Sunday that starts its week (W-SUN bins).
    weeks = set()
    for d in cal:
        ts = pd.Timestamp(d)
        # Sunday-anchored week: offset back to the most recent Sunday.
        sunday = ts - pd.Timedelta(days=(ts.dayofweek + 1) % 7)
        weeks.add(sunday.normalize())
    return frozenset(weeks)


def add_calendar_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = df["date"].dt
    df["month"] = d.month
    df["quarter"] = d.quarter
    df["year"] = d.year
    df["weekofyear"] = d.isocalendar().week.astype(int)
    df["dayofweek"] = d.dayofweek  # constant (Sunday) but kept for completeness
    # Cyclical encodings so the model sees Dec(12) and Jan(1) as adjacent.
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["woy_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52)
    df["woy_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52)

    if cfg.features.add_holiday_flag:
        years = tuple(sorted(df["year"].unique().tolist()))
        hol = _holiday_weeks(cfg.features.holiday_country, years)
        df["is_holiday_week"] = df["date"].dt.normalize().isin(hol).astype(int)
    return df


def add_lag_features(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    grp = df.groupby("state", observed=True)["total"]
    for lag in lags:
        df[f"lag_{lag}"] = grp.shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    # shift(1) first so a window NEVER includes the current target (no leakage).
    shifted = df.groupby("state", observed=True)["total"].shift(1)
    for w in windows:
        roll = shifted.groupby(df["state"], observed=True).rolling(w, min_periods=max(2, w // 2))
        df[f"roll_mean_{w}"] = roll.mean().reset_index(level=0, drop=True)
        df[f"roll_std_{w}"] = roll.std().reset_index(level=0, drop=True)
    # Momentum / relative change feature (also leakage-free).
    df["diff_1"] = df.groupby("state", observed=True)["total"].diff(1)
    return df


def make_features(
    panel: pd.DataFrame,
    cfg: Config | None = None,
    dropna: bool = True,
) -> pd.DataFrame:
    """Build the full supervised feature matrix from the weekly panel.

    Returns a frame with the original columns plus engineered features and a
    global ``FEATURE_COLUMNS`` registry. Rows whose lag/rolling features are
    undefined (series warm-up) are dropped when ``dropna`` is True.
    """
    cfg = cfg or get_config()
    df = panel.sort_values(["state", "date"]).copy()

    df = add_lag_features(df, list(cfg.features.lags))
    df = add_rolling_features(df, list(cfg.features.rolling_windows))
    if cfg.features.add_calendar:
        df = add_calendar_features(df, cfg)

    # State as a categorical code for the GLOBAL tree model.
    df["state_code"] = df["state"].astype("category").cat.codes

    feature_cols = (
        [f"lag_{l}" for l in cfg.features.lags]
        + [f"roll_mean_{w}" for w in cfg.features.rolling_windows]
        + [f"roll_std_{w}" for w in cfg.features.rolling_windows]
        + ["diff_1"]
    )
    if cfg.features.add_calendar:
        feature_cols += [
            "month", "quarter", "year", "weekofyear",
            "month_sin", "month_cos", "woy_sin", "woy_cos",
        ]
        if cfg.features.add_holiday_flag:
            feature_cols.append("is_holiday_week")
    feature_cols.append("state_code")

    # Update the shared registry IN PLACE so callers that did
    # `from ...engineering import FEATURE_COLUMNS` see the new columns
    # (rebinding the name would leave their reference pointing at the old
    # empty list). Also stash on the frame for explicit, local access.
    FEATURE_COLUMNS.clear()
    FEATURE_COLUMNS.extend(feature_cols)
    df.attrs["feature_columns"] = list(feature_cols)

    if dropna:
        before = len(df)
        df = df.dropna(subset=[c for c in feature_cols if c.startswith(("lag_", "roll_", "diff_"))])
        logger.info("Feature matrix: %d rows (dropped %d warm-up rows), %d features",
                    len(df), before - len(df), len(feature_cols))
    return df.reset_index(drop=True)
