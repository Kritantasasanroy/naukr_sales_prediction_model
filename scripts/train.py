"""CLI entry point for the training pipeline.

Examples
--------
    python scripts/train.py                       # all states, default config
    python scripts/train.py --states California Texas
    python scripts/train.py --config config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``src`` importable when run as a plain script (no install required).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecasting.config import get_config  # noqa: E402
from forecasting.pipeline.train import run_training  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Train, select, and persist forecasts.")
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--states", nargs="*", default=None, help="Subset of states (default: all)")
    args = ap.parse_args()

    cfg = get_config(args.config)
    meta = run_training(cfg=cfg, states=args.states)

    print("\n==================== TRAINING SUMMARY ====================")
    print(f"States trained        : {meta['n_states']}")
    print(f"Selection metric      : {meta['selection_metric']}")
    print(f"Mean best sMAPE       : {meta['mean_best_smape']:.2f}%")
    print(f"Champion model counts : {meta['champion_counts']}")
    print(f"Last actual week      : {meta['last_actual_date']}")
    print(f"Forecast window       : {meta['forecast_start']} -> {meta['forecast_end']}")
    print(f"Elapsed               : {meta['training_seconds']}s")
    print("=========================================================\n")


if __name__ == "__main__":
    main()
