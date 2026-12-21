"""Ohmic area as WATex 0.3.3 computes it."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...api.typing import NDArray


def ohmic_area(
    ab2: NDArray, resistivity: NDArray, start: float
) -> float:
    """Return the area between two polynomials fitted to the curve."""
    curve = pd.Series(resistivity).groupby(np.asarray(ab2)).mean()
    x, y = curve.index.to_numpy(), curve.to_numpy()
    first = int(np.argmin(np.abs(x - start)))
    gap = _smooth(x[first:], y[first:]) - _smooth(x, y)
    grid = np.linspace(x[first], x[-1], 1000)
    above = np.flatnonzero(gap(grid) >= 0)
    if not above.size:
        return 0.0
    integral = gap.integ()
    pieces = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1)
    return float(
        sum(
            max(integral(grid[p[-1]]) - integral(grid[p[0]]), 0.0)
            for p in pieces
        )
    )


def _smooth(x: NDArray, y: NDArray) -> np.poly1d:
    inside, left, right = y[1:-1], y[:-2], y[2:]
    turns = ((inside < left) & (inside < right)) | (
        (inside > left) & (inside > right)
    )
    return np.poly1d(np.polyfit(x, y, int(turns.sum()) + 1))
