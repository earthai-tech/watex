from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..api.typing import NDArray


class Line(NamedTuple):
    """Straight line ``level + slope * x`` and its covariance."""

    level: float
    slope: float
    covariance: NDArray


def fit_line(x: NDArray, y: NDArray) -> Line:
    """Fit a line by least squares. Needs three points or more."""
    matrix = np.column_stack([np.ones(len(x)), x])
    inverse = np.linalg.inv(matrix.T @ matrix)
    level, slope = inverse @ matrix.T @ y
    residual = y - level - slope * x
    variance = residual @ residual / (len(x) - 2)
    return Line(float(level), float(slope), variance * inverse)
