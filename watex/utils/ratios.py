"""Columns that keep one ratio, because one was calculated."""

from __future__ import annotations

import numpy as np
from scipy import stats

from ..api.typing import NDArray

# Fewer samples show nothing.
FEWEST = 6


def half_step(values: NDArray) -> float:
    """Return half of the last digit of a column."""
    known = values[np.isfinite(values)]
    for digits in range(7):
        if np.allclose(known, known.round(digits), rtol=0, atol=1e-9):
            return 0.5 * 10.0**-digits
    return 0.5e-6


def same_ratio(
    x: NDArray, y: NDArray, half_x: float, half_y: float, error: float
) -> tuple[float, int, float] | None:
    """Return the ratio that most samples share, and its chance."""
    good = (x > 2 * half_x) & (y > 2 * half_y)
    x, y = x[good], y[good]
    if len(x) < FEWEST:
        return None
    low = np.log((y - half_y) / (x + half_x)) - 1e-9
    high = np.log((y + half_y) / (x - half_x)) + 1e-9
    # The best ratio is at the start of an interval.
    inside = (low[:, None] <= low) & (low <= high[:, None])
    best = int(inside.sum(axis=0).argmax())
    rows = inside[:, best]
    count = int(rows.sum())
    if count < FEWEST:
        return None
    # Equal values say nothing: the samples must cover a range.
    if len(np.unique(x[rows])) < FEWEST - 1 or np.ptp(
        np.log(x[rows])
    ) < np.log(2):
        return None
    width = (high - low) / 2
    chance = 2 * stats.norm.cdf(width / (error * np.sqrt(2))) - 1
    several = np.ones(1)
    for p in chance:
        several = np.convolve(several, [1 - p, p])
    middle = (low[rows].max() + high[rows].min()) / 2
    return (
        float(np.exp(middle)),
        count,
        float(min(len(x) * several[count:].sum(), 1.0)),
    )
