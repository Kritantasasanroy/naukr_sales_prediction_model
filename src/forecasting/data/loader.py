"""Load and clean the raw sales workbook.

THE CORE DATA-QUALITY PROBLEM
-----------------------------
The ``Date`` column in ``Data.xlsx`` is corrupted in a very specific,
recoverable way. The source dates are weekly and written as text in
``DD-MM-YYYY`` format. When the file passed through Excel, every value
whose day-of-month was <= 12 was *silently auto-converted* to a real date
serial under a US ``MM-DD-YYYY`` interpretation — which swaps day and
month. Values with day >= 13 could not be parsed as ``MM-DD`` and were
left as text.

Evidence (verified on the data, see docs/DATA_QUALITY.md):
  * Text cells:     day component is ALWAYS in [13, 31]  (never auto-parsed)
  * Datetime cells: BOTH day and month components are ALWAYS in [1, 12]
  * After swapping day<->month on the datetime cells, all 188 unique
    dates land on a **Sunday** with **exactly 7-day** spacing.

So the recovery rule is unambiguous:
  * ``str``      -> parse as ``%d-%m-%Y``
  * ``datetime`` -> swap day and month (undo Excel's US misparse)

This module is deliberately strict: if the recovered series does not snap
to a clean weekly grid we raise, rather than silently forecasting on
garbage timestamps.
"""
from __future__ import annotations

from datetime import datetime, date
from pathlib import Path

import pandas as pd

from forecasting.config import Config, get_config
from forecasting.logging_config import get_logger

logger = get_logger(__name__)


def _recover_date(value) -> pd.Timestamp:
    """Recover the true date from one possibly-corrupted cell.

    See module docstring for the full rationale.
    """
    if isinstance(value, (datetime, date, pd.Timestamp)):
        ts = pd.Timestamp(value)
        # Excel parsed text "DD-MM-YYYY" as "MM-DD-YYYY": day<->month swapped.
        return pd.Timestamp(year=ts.year, month=ts.day, day=ts.month)
    # Text cell, e.g. "31-10-2021" -> genuine DD-MM-YYYY.
    return pd.to_datetime(str(value).strip(), format="%d-%m-%Y")


def load_raw(cfg: Config | None = None) -> pd.DataFrame:
    """Read the raw workbook with no transformation (audit / EDA use)."""
    cfg = cfg or get_config()
    path = cfg.resolve(cfg.data.raw_path)
    if not Path(path).exists():
        raise FileNotFoundError(f"Raw data not found: {path}")
    df = pd.read_excel(path, sheet_name=cfg.data.sheet)
    logger.info("Loaded raw workbook %s -> shape %s", path.name, df.shape)
    return df


def clean(df: pd.DataFrame | None = None, cfg: Config | None = None) -> pd.DataFrame:
    """Return a tidy, validated weekly panel.

    Steps: recover dates, normalise dtypes, drop exact duplicates, sort,
    and assert the weekly grid. Output columns: ``state, date, total,
    category``.
    """
    cfg = cfg or get_config()
    if df is None:
        df = load_raw(cfg)
    df = df.copy()

    dcol, scol = cfg.data.date_col, cfg.data.state_col
    tcol, ccol = cfg.data.target_col, cfg.data.category_col

    # 1) Recover the corrupted dates.
    df["date"] = df[dcol].map(_recover_date)

    # 2) Normalise the rest.
    out = pd.DataFrame(
        {
            "state": df[scol].astype("string").str.strip(),
            "date": pd.to_datetime(df["date"]),
            "total": pd.to_numeric(df[tcol], errors="coerce"),
            "category": df[ccol].astype("string").str.strip(),
        }
    )

    # 3) Data-quality guards.
    n_before = len(out)
    out = out.dropna(subset=["state", "date", "total"])
    if (dropped := n_before - len(out)) > 0:
        logger.warning("Dropped %d rows with null state/date/total", dropped)

    dup = out.duplicated(["state", "date"]).sum()
    if dup:
        logger.warning("Aggregating %d duplicate (state, date) rows by sum", dup)
        out = (
            out.groupby(["state", "date"], as_index=False)
            .agg(total=("total", "sum"), category=("category", "first"))
        )

    out = out.sort_values(["state", "date"]).reset_index(drop=True)
    _assert_weekly_grid(out)
    logger.info(
        "Cleaned panel: %d rows | %d states | %s -> %s",
        len(out), out["state"].nunique(),
        out["date"].min().date(), out["date"].max().date(),
    )
    return out


def _assert_weekly_grid(df: pd.DataFrame) -> None:
    """Fail loudly if the recovered dates are not a clean weekly grid."""
    uniq = pd.Index(sorted(df["date"].unique()))
    weekdays = pd.DatetimeIndex(uniq).dayofweek.unique().tolist()
    if weekdays != [6]:  # 6 == Sunday
        raise ValueError(
            f"Date recovery failed: expected all Sundays, got weekdays {weekdays}. "
            "The day/month swap assumption may be wrong for this file."
        )
    gaps = pd.Series(uniq).diff().dropna().dt.days.unique().tolist()
    if gaps and gaps != [7]:
        # A non-7 gap means missing weeks — recoverable, but worth surfacing.
        logger.warning("Non-uniform week gaps detected: %s (will be reindexed)", gaps)
