"""Exploratory data analysis: generates diagnostic plots + a markdown report.

Outputs (regenerated each run):
    artifacts/plots/*.png
    artifacts/reports/EDA.md

The report is intentionally human-readable so it can be skimmed by a
reviewer without running anything.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from forecasting.config import get_config  # noqa: E402
from forecasting.data import load_raw, clean, build_panel  # noqa: E402
from forecasting.logging_config import get_logger  # noqa: E402

logger = get_logger("eda")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def _fmt_b(x, _=None):
    return f"{x / 1e9:.2f}B"


def main() -> None:
    cfg = get_config()
    plots = cfg.resolve("artifacts/plots")
    reports = cfg.resolve("artifacts/reports")
    plots.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    raw = load_raw(cfg)
    panel = build_panel(clean(raw, cfg), cfg)

    # ---- aggregate trend -------------------------------------------------
    agg = panel.groupby("date")["total"].sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(agg.index, agg.values, lw=1.6)
    ax.set_title("Total weekly beverage sales — all states")
    ax.yaxis.set_major_formatter(_fmt_b)
    ax.set_xlabel("Week"); ax.set_ylabel("Sales")
    fig.tight_layout(); fig.savefig(plots / "01_total_trend.png"); plt.close(fig)

    # ---- top states ------------------------------------------------------
    top = panel.groupby("state")["total"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    top.head(15).iloc[::-1].plot.barh(ax=ax)
    ax.set_title("Top 15 states by cumulative sales")
    ax.xaxis.set_major_formatter(_fmt_b); ax.set_xlabel("Cumulative sales")
    fig.tight_layout(); fig.savefig(plots / "02_top_states.png"); plt.close(fig)

    # ---- example state series --------------------------------------------
    examples = top.head(4).index.tolist()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, st in zip(axes.ravel(), examples):
        g = panel[panel["state"] == st]
        ax.plot(g["date"], g["total"], lw=1.2)
        ax.set_title(st); ax.yaxis.set_major_formatter(_fmt_b)
    fig.suptitle("Weekly sales — four largest states")
    fig.tight_layout(); fig.savefig(plots / "03_example_states.png"); plt.close(fig)

    # ---- seasonality (month-of-year profile) -----------------------------
    panel["month"] = panel["date"].dt.month
    monthly = panel.groupby("month")["total"].mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    monthly.plot.bar(ax=ax)
    ax.set_title("Average weekly sales by calendar month (seasonality)")
    ax.yaxis.set_major_formatter(_fmt_b); ax.set_xlabel("Month")
    fig.tight_layout(); fig.savefig(plots / "04_seasonality_month.png"); plt.close(fig)

    # ---- write the report ------------------------------------------------
    lines = [
        "# Exploratory Data Analysis\n",
        f"- **Rows**: {len(panel):,}  ",
        f"- **States**: {panel['state'].nunique()}  ",
        f"- **Categories**: {', '.join(sorted(panel['category'].unique()))}  ",
        f"- **Date range**: {panel['date'].min().date()} → {panel['date'].max().date()} "
        f"({panel['date'].nunique()} weekly observations)  ",
        f"- **Cadence**: weekly, Sunday-anchored (`W-SUN`)  ",
        f"- **Missing weeks imputed**: {int(panel['imputed'].sum())}  ",
        f"- **Target (Total) range**: {panel['total'].min():,.0f} → {panel['total'].max():,.0f}\n",
        "## Key observations\n",
        "1. The raw `Date` column was corrupted by Excel (day/month swap on "
        "values with day ≤ 12). After recovery, the series is a clean weekly "
        "grid — see `docs/DATA_QUALITY.md`.",
        "2. Strong upward **trend** plus a repeating intra-year **seasonal** "
        "pattern (see `04_seasonality_month.png`), which motivates the "
        "seasonal models (SARIMA m=52, Prophet yearly) and 52-week lags.",
        "3. State magnitudes span ~2 orders of magnitude, so we select models "
        "by **sMAPE** (scale-free) and standardise per state for the LSTM.\n",
        "## Figures\n",
        "| File | Description |",
        "|------|-------------|",
        "| `plots/01_total_trend.png` | Aggregate weekly sales over time |",
        "| `plots/02_top_states.png` | Largest states by cumulative sales |",
        "| `plots/03_example_states.png` | Per-state series (4 largest) |",
        "| `plots/04_seasonality_month.png` | Month-of-year seasonal profile |",
    ]
    (reports / "EDA.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("EDA complete -> %s and %s", plots, reports / "EDA.md")
    print(f"EDA written: {reports / 'EDA.md'} (+4 plots in {plots})")


if __name__ == "__main__":
    main()
