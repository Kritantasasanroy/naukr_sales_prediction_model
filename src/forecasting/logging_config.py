"""Project-wide logging setup.

A single ``get_logger`` keeps formatting consistent between the training
pipeline, the API, and the test suite. Level is controlled by the
``LOG_LEVEL`` environment variable (default INFO).
"""
from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False
_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(_FMT, datefmt="%H:%M:%S"))
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers[:] = [handler]
    # Quiet the noisy third-party libraries used for forecasting.
    for noisy in ("cmdstanpy", "prophet", "matplotlib", "torch"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for ``name``."""
    _configure_root()
    return logging.getLogger(name)
