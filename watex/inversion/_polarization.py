"""The polarization as a size that adds up along the current."""

from __future__ import annotations

import numpy as np

from ..api.typing import NDArray


def to_size(values: NDArray | float, kind: str) -> NDArray:
    """Return a positive size that adds up along the current.

    It is the change of the logarithm of the resistivity: its
    imaginary part for a phase, and that between a steady current and
    its first instant for a chargeability.
    """
    if kind == "phase":
        return -np.asarray(values) / 1000
    return -np.log1p(-np.minimum(values, 999) / 1000)


def from_size(size: NDArray, kind: str) -> NDArray:
    """Return a chargeability (mV/V) or a phase (mrad)."""
    if kind == "phase":
        return -1000 * size
    return -1000 * np.expm1(-size)
