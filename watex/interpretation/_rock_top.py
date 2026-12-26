"""Depth of the good rock under a site, with its uncertainty.

The sections say where the resistivity rises. The rule that turns this
into a depth was learned on simulated quarries, where the true depth is
known: see ``docs/scripts/learn_rock_top.py``. Everything is a ratio,
so the rule holds for a small and a large site.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.spatial.distance import cdist
from scipy.stats import truncnorm

from ..api.typing import NDArray
from ._block import GroundBlock

# Parts of the rise of the resistivity whose depth is read.
_PARTS = (0.35, 0.5, 0.65)
# Doubt on the depth of a borehole, as a part of this depth.
_HOLE = 0.05
# How much the learned doubt counts, in number of boreholes.
_TRUST = 8.0
_ROUNDS = 40
# How much shorter the correlation is in an unusual ground.
_FASTER = 10.0


class Rule(NamedTuple):
    """What the simulated quarries taught."""

    weights: tuple[float, ...]
    # Lowest and highest value of each reading in these quarries.
    low: tuple[float, ...]
    high: tuple[float, ...]
    # Variance that is common to a site, and that of each place.
    common: float
    local: float
    # Distance of correlation, as a part of the size of the site.
    reach: float
    # How the doubt grows between the lines.
    between: float


class Reading(NamedTuple):
    """What the sections say about each column of the block."""

    # The logarithm of a first depth, to correct.
    depth: NDArray
    # One row for each column, one column for each weight.
    clues: NDArray
    # Doubt on the resistivity, from the distance to the lines.
    doubt: NDArray


class Holes(NamedTuple):
    """The boreholes, at their columns of the block."""

    column: NDArray
    top: NDArray
    bottom: NDArray


def read_columns(block: GroundBlock) -> tuple[NDArray, Reading]:
    """Return the columns that are known, and their readings."""
    rho = np.log(block.values["resistivity"])
    layers = len(block.depth)
    known = np.isfinite(rho[: layers // 2]).all(axis=0)
    rho = rho[:, known]
    error = block.error["resistivity"][:, known]
    high = np.nanpercentile(rho, 95)
    low = np.nanpercentile(rho, 10)
    depth, clues = [], []
    for column in rho.T:
        column = column[np.isfinite(column)]
        # A resistive soil lies over the lowest value.
        start = int(np.argmin(column[: 3 * layers // 4]))
        part, z = column[start:], block.depth[start:]
        least = part[0]
        # The rock can be at the surface in the whole column.
        bare = least > low + 0.7 * (high - low)
        found = [
            block.depth[0] / 2
            if bare
            else _cross(z, part, least + p * (high - least))
            for p in _PARTS
        ]
        rise = found[1]
        if not bare and len(part) > 1:
            i = int(np.argmax(np.diff(part)))
            rise = (z[i] + z[i + 1]) / 2
        middle = np.log(found[1])
        depth.append(middle)
        clues.append(
            (
                1.0,
                np.log(found[0]) - middle,
                np.log(found[2]) - middle,
                np.log(rise) - middle,
                high - least,
                column[: layers // 2].mean() - least,
                middle - np.log(block.depth[-1]),
                float(found[2] >= z[len(part) - 1]),
            )
        )
    doubt = np.nanmean(error[: layers // 2], axis=0)
    return known, Reading(np.array(depth), np.array(clues), doubt)


def _cross(depth: NDArray, values: NDArray, limit: float) -> float:
    """Return the first depth where the values reach a limit."""
    inside = np.flatnonzero(values >= limit)
    if not inside.size:
        return float(depth[len(values) - 1])
    i = int(inside[0])
    if i == 0:
        return float(depth[0])
    part = (limit - values[i - 1]) / (values[i] - values[i - 1])
    return float(depth[i - 1] + part * (depth[i] - depth[i - 1]))


def is_strange(reading: Reading, rule: Rule) -> float:
    """Return the part of the columns unlike the learned quarries."""
    low, high = np.array(rule.low), np.array(rule.high)
    out = (reading.clues < low) | (reading.clues > high)
    return float(out.any(axis=1).mean())


def guess(reading: Reading, rule: Rule) -> NDArray:
    """Return the logarithm of the depth, before any borehole."""
    clues = np.clip(reading.clues, rule.low, rule.high)
    return reading.depth + clues @ np.array(rule.weights)


def covariance(
    place: NDArray, reading: Reading, rule: Rule, size: float
) -> NDArray:
    """Return the covariance of the errors of :func:`guess`.

    In a ground unlike the lesson, such as a fractured rock, the
    errors change faster from place to place, so a borehole says less
    about its neighbors.
    """
    grow = np.sqrt(1 + rule.between * reading.doubt**2)
    reach = rule.reach / (1 + _FASTER * is_strange(reading, rule))
    away = cdist(place, place) / (reach * size)
    return rule.common + rule.local * np.exp(-away) * np.outer(
        grow, grow
    )


def draw_tops(
    middle: NDArray,
    spread: NDArray,
    holes: Holes | None,
    count: int,
    random: np.random.Generator,
) -> NDArray:
    """Return possible depths of the rock, one row for each.

    They agree with the boreholes. A borehole that met no good rock
    says that it is deeper than its bottom. When the boreholes are far
    from what the sections said, the doubt grows everywhere.
    """
    n = len(middle)
    factor = cholesky(spread + 1e-6 * np.eye(n), lower=True)
    noise = random.standard_normal((count, n)) @ factor.T
    if holes is None or not len(holes.column):
        scale = np.sqrt(_TRUST / random.chisquare(_TRUST, count))
        return np.exp(middle + scale[:, None] * noise)
    at = holes.column
    met = np.isfinite(holes.top)
    known = spread[np.ix_(at, at)] + _HOLE**2 * np.eye(len(at))
    gap = np.where(
        met,
        np.log(np.where(met, holes.top, 1.0)),
        np.log(np.where(met, 1.0, holes.bottom)),
    )
    gap = gap - middle[at]
    misfit = 0.0
    if met.any():
        some = cho_factor(known[np.ix_(met, met)], lower=True)
        misfit = float(gap[met] @ cho_solve(some, gap[met]))
    free = _TRUST + met.sum()
    scale = np.sqrt((_TRUST + misfit) / random.chisquare(free, count))
    wanted = np.tile(gap, (count, 1))
    if not met.all():
        wanted = _deeper(known, wanted, met, scale, random)
    noise = scale[:, None] * noise
    shake = (
        _HOLE
        * scale[:, None]
        * random.standard_normal((count, len(at)))
    )
    lack = wanted - noise[:, at] - shake
    solved = cho_solve(cho_factor(known, lower=True), lack.T)
    return np.exp(middle + noise + (spread[:, at] @ solved).T)


def _deeper(
    known: NDArray,
    wanted: NDArray,
    met: NDArray,
    scale: NDArray,
    random: np.random.Generator,
) -> NDArray:
    """Draw the depths under the boreholes that met no good rock."""
    least = wanted.copy()
    inverse = np.linalg.inv(known)
    wanted[:, ~met] += 0.1
    for _ in range(_ROUNDS):
        for i in np.flatnonzero(~met):
            part = inverse[i, i]
            others = wanted @ inverse[i] - wanted[:, i] * part
            middle, size = -others / part, scale / np.sqrt(part)
            wanted[:, i] = truncnorm.rvs(
                (least[:, i] - middle) / size,
                np.inf,
                loc=middle,
                scale=size,
                random_state=random,
            )
    return wanted
