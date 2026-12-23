"""Values between the lines, with their uncertainty."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.spatial.distance import cdist

from ..api.typing import NDArray

# Part of the variance that changes from one point to the next.
_NUGGET = 0.02
# Distances of correlation that are tried, as parts of the site.
_RANGES = (0.1, 0.2, 0.4, 0.8, 1.6)


class Fit(NamedTuple):
    """How the ground changes away from the measurements."""

    reach: float
    variance: float
    rise: float
    error: NDArray


def covariance(one: NDArray, two: NDArray, reach: float) -> NDArray:
    return (1 - _NUGGET) * np.exp(-cdist(one, two) / reach)


def predict(
    places: NDArray, values: NDArray, wanted: NDArray, reach: float
) -> tuple[NDArray, NDArray]:
    """Return ordinary kriging and its variance, for a variance of 1.

    ``values`` has one column for each depth.
    """
    weights, left = _weights(places, wanted, reach)
    return weights @ values, left


def _weights(
    places: NDArray, wanted: NDArray, reach: float
) -> tuple[NDArray, NDArray]:
    known = covariance(places, places, reach)
    known[np.diag_indices(len(known))] += _NUGGET
    factor = cho_factor(known, lower=True)
    toward = covariance(places, wanted, reach)
    solved = cho_solve(factor, toward)
    ones = cho_solve(factor, np.ones(len(places)))
    total = ones.sum()
    # The mean is unknown, so the weights must have a sum of 1.
    lack = 1 - solved.sum(axis=0)
    weights = solved + np.outer(ones, lack / total)
    left = 1 - (toward * solved).sum(axis=0) + lack**2 / total
    return weights.T, np.maximum(left, 0)


def spread(places: NDArray, wanted: NDArray, reach: float) -> NDArray:
    """Return a matrix that turns random numbers into errors."""
    known = covariance(places, places, reach)
    known[np.diag_indices(len(known))] += _NUGGET
    factor = cho_factor(known, lower=True)
    toward = covariance(places, wanted, reach)
    solved = cho_solve(factor, toward)
    ones = cho_solve(factor, np.ones(len(places)))
    lack = 1 - solved.sum(axis=0)
    left = covariance(wanted, wanted, reach) - toward.T @ solved
    left += np.outer(lack, lack / ones.sum())
    # Rounding can make a very small variance negative.
    left[np.diag_indices(len(left))] += 1e-5
    return cholesky(left, lower=True, overwrite_a=True)


def learn(places: NDArray, values: NDArray, group: NDArray) -> Fit:
    """Hide each line, find it from the others, and learn from this.

    ``values`` has one column for each depth, NaN where a line does
    not reach. The result has the best distance of correlation, the
    variance that explains the errors, their correlation from one
    depth to the next, and the errors themselves.
    """
    size = np.linalg.norm(np.ptp(places, axis=0))
    best = None
    for part in _RANGES:
        error, left = _hide(places, values, group, part * size)
        good = np.isfinite(error)
        if not good.any():
            continue
        score = np.sqrt(np.mean(error[good] ** 2))
        if best is None or score < 0.99 * best[0]:
            variance = np.mean(error[good] ** 2 / left[good])
            best = score, part * size, variance, error
    _, reach, variance, error = best
    above, under = error[:, :-1], error[:, 1:]
    both = np.isfinite(above) & np.isfinite(under)
    rise = 0.9
    if both.sum() > 10:
        product = np.sum(above[both] * under[both])
        total = np.sqrt(
            np.sum(above[both] ** 2) * np.sum(under[both] ** 2)
        )
        rise = float(np.clip(product / total, 0, 0.99))
    return Fit(reach, float(variance), rise, error)


def _hide(
    places: NDArray, values: NDArray, group: NDArray, reach: float
) -> tuple[NDArray, NDArray]:
    error = np.full(values.shape, np.nan)
    left = np.full(values.shape, np.nan)
    for name in np.unique(group):
        hidden = group == name
        for rows, depths in same_rows(values):
            known, wanted = rows & ~hidden, rows & hidden
            if known.sum() < 3 or not wanted.any():
                continue
            found, size = predict(
                places[known],
                values[np.ix_(known, depths)],
                places[wanted],
                reach,
            )
            place = np.ix_(wanted, depths)
            error[place] = found - values[place]
            left[place] = size[:, None] + _NUGGET
    return error, left


def same_rows(values: NDArray) -> list[tuple[NDArray, NDArray]]:
    """Group the depths that are measured at the same places."""
    known = np.isfinite(values)
    kinds, which = np.unique(known, axis=1, return_inverse=True)
    which = np.ravel(which)
    return [
        (kinds[:, i], np.flatnonzero(which == i))
        for i in range(kinds.shape[1])
    ]
