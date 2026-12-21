"""Theis solution for a confined aquifer, in SI units."""

from __future__ import annotations

import numpy as np
from scipy.special import exp1

from ..api.typing import NDArray

# Largest ``u`` for the straight line of Cooper and Jacob. The error
# in the slope is then under 1 percent.
SMALL_U = 0.01
_EULER = 0.5772156649


def drawdown(
    time: NDArray, rate: float, transmissivity: float, storage: float
) -> NDArray:
    """Return the drawdown. ``storage`` is ``r**2 * S`` (m2)."""
    u = storage / (4 * transmissivity * time)
    return rate / (4 * np.pi * transmissivity) * exp1(u)


def slope(
    time: NDArray, rate: float, transmissivity: float, storage: float
) -> NDArray:
    """Return the drawdown gained for each unit of ``log(time)``."""
    u = storage / (4 * transmissivity * time)
    return rate / (4 * np.pi * transmissivity) * np.exp(-u)


def from_line(
    level: float, rise: float, rate: float
) -> tuple[float, float]:
    """Return the logarithms of T and ``r**2 * S`` of a line.

    The line is ``level + rise * log(time)``.
    """
    transmissivity = rate / (4 * np.pi * rise)
    storage = np.log(4 * transmissivity) - _EULER - level / rise
    return float(np.log(transmissivity)), float(storage)
