"""Conversion of field units to SI."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..api.typing import ArrayLike
from .validation import check_option

__all__ = ["FLOW_UNITS", "TIME_UNITS", "to_si"]

TIME_UNITS = ("s", "min", "h", "day")
FLOW_UNITS = ("m3/s", "m3/h", "m3/day", "L/s", "L/min")

_FACTORS = {
    # time, to s
    "s": 1.0,
    "min": 60.0,
    "h": 3600.0,
    "day": 86400.0,
    # length, to m
    "m": 1.0,
    "cm": 0.01,
    "km": 1000.0,
    "ft": 0.3048,
    # discharge, to m3/s
    "m3/s": 1.0,
    "m3/h": 1 / 3600,
    "m3/day": 1 / 86400,
    "L/s": 1e-3,
    "L/min": 1e-3 / 60,
    # transmissivity, to m2/s
    "m2/s": 1.0,
    "m2/day": 1 / 86400,
    # resistivity, to ohm.m
    "ohm.m": 1.0,
}


def to_si(value: ArrayLike, unit: str) -> Any:
    """Convert to seconds, metres, m3/s, m2/s or ohm.m.

    Examples
    --------
    >>> from watex.utils.units import to_si
    >>> to_si(7.2, "m3/h")
    0.002
    """
    check_option(unit, _FACTORS, "unit")
    out = np.asarray(value, dtype=float) * _FACTORS[unit]
    return out.item() if out.ndim == 0 else out
