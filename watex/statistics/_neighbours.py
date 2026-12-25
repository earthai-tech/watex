"""Stations close together look alike, and count for fewer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats

from ..api.typing import NDArray

_EARTH = 6_371_000.0
# Fewer stations than this cannot show whether they look alike.
_LEAST = 8


def distances(places: NDArray, *, degrees: bool = False) -> NDArray:
    """Return the distance between all the stations.

    ``degrees`` is for longitudes and latitudes: the result is in m.
    """
    if degrees:
        middle = np.nanmean(places[:, 1])
        scale = np.array([np.cos(np.radians(middle)), 1.0])
        places = np.radians(places) * scale * _EARTH
    apart = places[:, None, :] - places[None, :, :]
    return np.sqrt((apart**2).sum(axis=2))


def find_likeness(
    columns: Sequence[NDArray], groups: NDArray, apart: NDArray
) -> tuple[float, float]:
    """Return how neighbours look alike, and their usual distance.

    0 is not alike and 1 the same. It is the middle of all the
    quantities, because one alone says little with few stations. NaN
    if there are too few stations.
    """
    found = []
    for values in columns:
        good = np.isfinite(values) & np.isfinite(apart.diagonal())
        ranks = np.full(len(values), np.nan)
        ranks[good] = stats.rankdata(values[good])
        near = np.where(groups[:, None] == groups, apart, np.inf)
        near = np.where(near > 0, near, np.inf)
        near[~good] = np.inf
        near[:, ~good] = np.inf
        bias = 0.0
        for group in np.unique(groups[good]):
            here = good & (groups == group)
            ranks[here] -= ranks[here].mean()
            if here.sum() > 1:
                bias += here.sum() / (here.sum() - 1)
        with_near = np.isfinite(near.min(axis=1))
        power = np.mean(ranks[good] ** 2) if good.any() else 0.0
        if with_near.sum() < _LEAST or power == 0:
            continue
        nearest = near.argmin(axis=1)[with_near]
        alike = np.mean(ranks[with_near] * ranks[nearest]) / power
        # The middle of a small group hides a part of the likeness.
        found.append(
            (alike + bias / good.sum(), near.min(axis=1)[with_near])
        )
    if not found:
        return float("nan"), float("nan")
    likeness = float(np.median([f[0] for f in found]))
    usual = float(np.median(np.concatenate([f[1] for f in found])))
    return min(max(likeness, 0.0), 0.95), usual


def widening(
    likeness: float, usual: float, blocks: Sequence[NDArray]
) -> float:
    """Return how many times the variance is larger than it seems.

    ``blocks`` holds the distances within each group.
    """
    if not likeness > 0:
        return 1.0
    seen = true = 0.0
    for apart in blocks:
        n = len(apart)
        alike = likeness ** (apart / usual)
        share = alike.sum() / n**2
        # Stations that look alike also hide a part of the spread.
        spread = max(1 - share, 0.2) / (1 - 1 / n)
        true += share / spread
        seen += 1 / n
    return max(true / seen, 1.0)


def widen(p_value: float, factor: float) -> float:
    """Return the p-value with the larger variance."""
    if factor == 1:
        return p_value
    z = stats.norm.isf(p_value / 2) / np.sqrt(factor)
    return float(2 * stats.norm.sf(z))


def narrow(alpha: float, factor: float) -> float:
    """Return the level that gives the wider interval."""
    if factor == 1:
        return alpha
    return float(
        2 * stats.norm.sf(stats.norm.isf(alpha / 2) * factor**0.5)
    )
