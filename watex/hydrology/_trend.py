"""Trend and season of a few samples each year."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..api.typing import NDArray

# Months that are compared with each other.
QUARTERS = ("Dec-Feb", "Mar-May", "Jun-Aug", "Sep-Nov")


def quarter_of(dates: pd.Series) -> NDArray:
    """Count the quarters: 0, 4, 8 are December to February."""
    month = 12 * dates.dt.year.to_numpy() + dates.dt.month.to_numpy()
    return month // 3


@dataclass(frozen=True)
class Trend:
    """Change for each year, with its 90 percent interval."""

    slope: float
    low: float
    high: float
    p_value: float


def seasonal_trend(
    time: NDArray, values: NDArray, quarter: NDArray
) -> Trend | None:
    """Compare only values of the same season (Hirsch et al., 1982).

    ``time`` is in years and ``quarter`` counts the quarters since a
    first December. Neighbouring samples look like each other, and
    would make a false trend look sure. So each quarter gives one
    median, and the memory that remains between two quarters makes
    the interval wider. Return None if there are too few quarters.
    """
    from scipy.stats import norm

    every, place = np.unique(quarter, return_inverse=True)
    place = place.reshape(-1)
    t = np.bincount(place, time) / np.bincount(place)
    y = np.array(
        [np.median(values[place == k]) for k in range(len(every))]
    )
    slopes, score, variance = [], 0.0, 0.0
    for season in range(4):
        mine = every % 4 == season
        if mine.sum() < 3:
            continue
        i, j = np.triu_indices(mine.sum(), 1)
        change = y[mine][j] - y[mine][i]
        slopes.append(change / (t[mine][j] - t[mine][i]))
        score += np.sign(change).sum()
        variance += _variance(y[mine])
    if not slopes or variance <= 0:
        return None
    slopes = np.sort(np.concatenate(slopes))
    if len(slopes) < 6:
        return None
    slope = float(np.median(slopes))
    variance *= _memory(every, y - slope * t)
    z = (score - np.sign(score)) / np.sqrt(variance)
    wide = norm.ppf(0.95) * np.sqrt(variance)
    ends = np.array([-1.0, 1.0]) * wide / 2 + len(slopes) / 2
    low, high = np.interp(ends, np.arange(len(slopes)) + 0.5, slopes)
    return Trend(
        slope, float(low), float(high), float(2 * norm.sf(abs(z)))
    )


def _variance(y: NDArray) -> float:
    """Variance of Kendall's score, with equal values."""
    n = len(y)
    _, ties = np.unique(y, return_counts=True)
    total = n * (n - 1) * (2 * n + 5)
    total -= (ties * (ties - 1) * (2 * ties + 5)).sum()
    return total / 18


def _memory(quarter: NDArray, y: NDArray) -> float:
    """Return how much the memory of the series widens the errors."""
    y = y.copy()
    for season in range(4):
        mine = quarter % 4 == season
        if mine.any():
            y[mine] -= y[mine].mean()
    after = np.diff(quarter) == 1
    power = np.mean(y**2)
    if after.sum() < 6 or power <= 0:
        return 1.0
    r = float(np.mean(y[1:][after] * y[:-1][after]) / power)
    # Removing the seasons and the trend hides a part of the memory.
    r = min(max(r + 1 / (len(y) / 4), 0.0), 0.8)
    return (1 + r) / (1 - r)


def season_test(values: NDArray, quarter: NDArray) -> float:
    """Return the p-value of equal seasons (Kruskal and Wallis)."""
    from scipy.stats import kruskal

    every, place = np.unique(quarter, return_inverse=True)
    place = place.reshape(-1)
    medians = np.array(
        [np.median(values[place == k]) for k in range(len(every))]
    )
    groups = [medians[every % 4 == s] for s in range(4)]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2 or np.ptp(np.concatenate(groups)) == 0:
        return float("nan")
    return float(kruskal(*groups).pvalue)
