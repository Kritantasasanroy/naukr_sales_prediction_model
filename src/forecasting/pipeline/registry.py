"""The model/forecast registry — the contract between training and serving.

Training writes three artifacts; the API only ever *reads* them, so the
serving path has no heavy ML dependencies at request time (offline
train / online serve, the standard production split):

* ``forecasts.parquet``     — final future forecast (best model per state).
* ``model_comparison.csv``  — every model's validation metrics per state.
* ``registry.json``         — run metadata + per-state champion + metrics.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from forecasting.config import Config, get_config
from forecasting.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Registry:
    cfg: Config

    @classmethod
    def load(cls, cfg: Config | None = None) -> "Registry":
        return cls(cfg or get_config())

    # -- paths ----------------------------------------------------------
    @property
    def registry_path(self) -> Path:
        return self.cfg.resolve(self.cfg.registry.registry_path)

    @property
    def forecasts_path(self) -> Path:
        return self.cfg.resolve(self.cfg.registry.forecasts_path)

    @property
    def metrics_path(self) -> Path:
        return self.cfg.resolve(self.cfg.registry.metrics_path)

    # -- write ----------------------------------------------------------
    def save(self, forecasts: pd.DataFrame, comparison: pd.DataFrame, meta: dict) -> None:
        for p in (self.forecasts_path, self.metrics_path, self.registry_path):
            p.parent.mkdir(parents=True, exist_ok=True)
        forecasts.to_parquet(self.forecasts_path, index=False)
        comparison.to_csv(self.metrics_path, index=False)
        meta = {**meta, "generated_at": datetime.now(timezone.utc).isoformat()}
        self.registry_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        logger.info("Registry written to %s", self.registry_path.parent)

    # -- read (used by the API) ----------------------------------------
    def metadata(self) -> dict:
        if not self.registry_path.exists():
            raise FileNotFoundError(
                f"No registry at {self.registry_path}. Run `make train` first."
            )
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def forecasts(self) -> pd.DataFrame:
        if not self.forecasts_path.exists():
            raise FileNotFoundError(
                f"No forecasts at {self.forecasts_path}. Run `make train` first."
            )
        return pd.read_parquet(self.forecasts_path)

    def comparison(self) -> pd.DataFrame:
        return pd.read_csv(self.metrics_path)

    def exists(self) -> bool:
        return self.registry_path.exists() and self.forecasts_path.exists()
