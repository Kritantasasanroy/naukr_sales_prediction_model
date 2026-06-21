"""Plot champion forecasts (history + 8-week forecast + interval) per state.

Reads the registry produced by training, so run ``scripts/train.py`` first.
Saves one PNG per requested state plus a model-selection summary chart.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from forecasting.config import get_config  # noqa: E402
from forecasting.data import load_raw, clean, build_panel, to_series  # noqa: E402
from forecasting.pipeline.registry import Registry  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def _fmt_b(x, _=None):
    return f"{x / 1e9:.2f}B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="*", default=None,
                    help="States to plot (default: the 6 largest).")
    ap.add_argument("--history-weeks", type=int, default=78,
                    help="Weeks of history to show as context.")
    args = ap.parse_args()

    cfg = get_config()
    reg = Registry.load(cfg)
    if not reg.exists():
        raise SystemExit("No registry found. Run `python scripts/train.py` first.")

    fc = reg.forecasts()
    panel = build_panel(clean(load_raw(cfg), cfg), cfg)
    out = cfg.resolve("artifacts/plots"); out.mkdir(parents=True, exist_ok=True)

    states = args.states or (
        panel.groupby("state")["total"].sum().sort_values(ascending=False).head(6).index.tolist()
    )

    for st in states:
        hist = to_series(panel, st).iloc[-args.history_weeks:]
        f = fc[fc["state"] == st].sort_values("date")
        if f.empty:
            continue
        model = f["model"].iloc[0]
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(hist.index, hist.values, label="history", lw=1.5)
        ax.plot(f["date"], f["yhat"], "o-", color="C3", label=f"forecast ({model})", lw=1.6)
        if f["yhat_lower"].notna().any():
            ax.fill_between(f["date"], f["yhat_lower"], f["yhat_upper"],
                            color="C3", alpha=0.18, label="prediction interval")
        ax.axvline(hist.index[-1], color="gray", ls="--", lw=1)
        ax.set_title(f"{st} — 8-week forecast (champion: {model})")
        ax.yaxis.set_major_formatter(_fmt_b); ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(out / f"forecast_{st.replace(' ', '_')}.png"); plt.close(fig)

    # Champion-model distribution across states.
    champ = fc.drop_duplicates("state")["model"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    champ.plot.bar(ax=ax, color="C0")
    ax.set_title("Champion model selected per state (count)")
    ax.set_ylabel("# states"); ax.set_xlabel("model")
    fig.tight_layout(); fig.savefig(out / "00_champion_distribution.png"); plt.close(fig)

    print(f"Saved {len(states)} forecast plots + champion summary to {out}")


if __name__ == "__main__":
    main()
