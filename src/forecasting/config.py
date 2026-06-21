"""Typed access to ``config.yaml``.

A single :class:`Config` object is loaded once and threaded through the
pipeline. We expose attribute-style access (``cfg.data.raw_path``) while
keeping the YAML as the single source of truth so operators never have to
edit Python to retune the system.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Repository root = two levels up from this file (src/forecasting/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class _Section(dict):
    """A dict that also supports attribute access and nested resolution."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc
        return _Section(value) if isinstance(value, dict) else value


@dataclass
class Config:
    """Wrapper around the parsed YAML config with path helpers."""

    raw: dict
    path: Path

    def __getattr__(self, item: str) -> Any:
        # Delegate unknown attributes to the top-level YAML sections.
        raw = object.__getattribute__(self, "raw")
        if item in raw:
            value = raw[item]
            return _Section(value) if isinstance(value, dict) else value
        raise AttributeError(item)

    # -- path helpers ---------------------------------------------------
    def resolve(self, relative: str | os.PathLike) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(relative)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def states_for_run(self) -> list[str] | None:
        """Optional STATES env override (comma-separated) for partial runs."""
        env = os.environ.get("FORECAST_STATES", "").strip()
        return [s.strip() for s in env.split(",") if s.strip()] or None


@lru_cache(maxsize=1)
def get_config(path: str | os.PathLike | None = None) -> Config:
    """Load (and cache) the configuration.

    Resolution order: explicit ``path`` arg > ``FORECAST_CONFIG`` env var >
    the bundled ``config.yaml``.
    """
    cfg_path = Path(
        path or os.environ.get("FORECAST_CONFIG", DEFAULT_CONFIG_PATH)
    ).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw, path=cfg_path)
