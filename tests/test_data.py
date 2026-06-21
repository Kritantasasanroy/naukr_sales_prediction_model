"""Tests for the data layer — especially the date-recovery logic."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from forecasting.data.loader import _recover_date, clean


def test_recover_date_text_is_day_month_year():
    # "31-10-2021" can only be DD-MM-YYYY -> 31 Oct 2021.
    assert _recover_date("31-10-2021") == pd.Timestamp("2021-10-31")


def test_recover_date_swaps_excel_datetime():
    # Text "01-12-2019" truly means 1 Dec 2019 (DD-MM-YYYY). Excel read it as
    # US MM-DD -> Jan 12 -> stored datetime(2019, 1, 12). Recovery swaps
    # day<->month to restore the real date, 1 Dec 2019.
    corrupted = datetime(2019, 1, 12)
    assert _recover_date(corrupted) == pd.Timestamp("2019-12-01")


def test_clean_produces_sunday_weekly_grid():
    # Two text + two corrupted-datetime rows that should all land on Sundays.
    raw = pd.DataFrame(
        {
            "State": ["X", "X", "X", "X"],
            "Date": [
                datetime(2019, 6, 10),   # corrupted: swap day<->month -> 6 Oct 2019 (Sunday)
                "13-10-2019",            # text DD-MM -> 13 Oct 2019 (Sunday)
                "20-10-2019",            # text -> 20 Oct 2019 (Sunday)
                "27-10-2019",            # text -> 27 Oct 2019 (Sunday)
            ],
            "Total": [1.0, 2.0, 3.0, 4.0],
            "Category": ["Beverages"] * 4,
        }
    )
    out = clean(raw)
    # All recovered dates must be Sundays (weekday 6).
    assert set(pd.DatetimeIndex(out["date"]).dayofweek) == {6}


def test_clean_rejects_non_weekly_when_assumption_breaks():
    # A genuinely non-Sunday date must trip the guard.
    raw = pd.DataFrame(
        {
            "State": ["X"],
            "Date": ["15-10-2019"],  # 15 Oct 2019 is a Tuesday
            "Total": [1.0],
            "Category": ["Beverages"],
        }
    )
    with pytest.raises(ValueError):
        clean(raw)


def test_clean_on_real_file_is_complete():
    """Integration check against the actual workbook (43 states x 188 weeks)."""
    out = clean()
    assert out.isna().sum().sum() == 0
    assert out.duplicated(["state", "date"]).sum() == 0
    counts = out.groupby("state")["date"].count()
    assert counts.min() == counts.max() == 188
    assert out["state"].nunique() == 43
