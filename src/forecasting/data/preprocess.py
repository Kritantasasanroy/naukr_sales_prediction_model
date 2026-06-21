"""Turn the tidy panel into per-state, gap-free weekly series.

Even though the supplied data happens to be complete, a production system
must *not assume that*. ``build_panel`` reindexes every state onto the full
weekly grid and imputes any holes so downstream models always receive a
regular, gap-free series (a hard requirement for SARIMA/Prophet/LSTM).
"""
from __future__ import annotations

import pandas as pd

from forecasting.config import Config, get_config
from forecasting.logging_config import get_logger

logger = get_logger(__name__)


def _full_grid(start: pd.Timestamp, end: pd.Timestamp, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq=freq)


def build_panel(clean_df: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Reindex each state to the full weekly grid and impute missing values.

    Missing-value policy (documented & deterministic):
      * forward-fill (carry last known sales), then back-fill the head,
      * a boolean ``imputed`` column flags any synthesised observation so it
        can be excluded from honest error metrics if desired.
    """
    cfg = cfg or get_config()
    freq = cfg.data.freq
    start, end = clean_df["date"].min(), clean_df["date"].max()
    grid = _full_grid(start, end, freq)

    frames = []
    n_imputed = 0
    for state, g in clean_df.groupby("state", observed=True):
        s = (
            g.set_index("date")
            .reindex(grid)
            .rename_axis("date")
            .reset_index()
        )
        s["state"] = state
        s["category"] = g["category"].iloc[0]
        s["imputed"] = s["total"].isna()
        n_imputed += int(s["imputed"].sum())
        # Deterministic imputation: ffill then bfill (handles leading gap).
        s["total"] = s["total"].ffill().bfill()
        frames.append(s)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel[["state", "date", "total", "category", "imputed"]]
    panel = panel.sort_values(["state", "date"]).reset_index(drop=True)
    if n_imputed:
        logger.info("Imputed %d missing (state, week) cells via ffill/bfill", n_imputed)
    else:
        logger.info("Panel is complete: no missing weeks to impute")
    return panel


def to_series(panel: pd.DataFrame, state: str) -> pd.Series:
    """Extract a single state's target as a clean, date-indexed Series."""
    g = panel.loc[panel["state"] == state].sort_values("date")
    if g.empty:
        raise KeyError(f"Unknown state: {state!r}")
    s = pd.Series(g["total"].to_numpy(), index=pd.DatetimeIndex(g["date"]), name=state)
    return s


def list_states(panel: pd.DataFrame) -> list[str]:
    return sorted(panel["state"].unique().tolist())
