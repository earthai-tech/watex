"""Curves of soundings and profiles, for the steps of ``_points``."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..io._erp import COORDINATES
from ._work import Work

_PLACE = {"sounding": "ab2", "profile": "station"}
# From a median of differences to a standard deviation.
_MAD = 1.4826
# Neighbours on each side that say what a value should be.
_SIDE = 3
#: A fit needs this many values. With fewer, nothing is a spike.
LEAST = 5


def read_curve(work: Work) -> tuple[NDArray, NDArray, NDArray]:
    """Return the rows in use from left to right, x and log(rho).

    x is log(AB/2) for a sounding, because its curve is drawn and
    read on logarithmic axes, and the station for a profile.
    """
    place = work.table[_PLACE[work.kind]].to_numpy(dtype=float)
    rows = np.flatnonzero(work.use)
    rows = rows[np.argsort(place[rows], kind="stable")]
    x = place[rows]
    if work.kind == "sounding":
        x = np.log(x)
    rho = work.table["resistivity"].to_numpy(dtype=float)
    return rows, x, np.log(rho[rows])


def write_curve(work: Work, rows: NDArray, log: NDArray) -> None:
    values = work.table["resistivity"].to_numpy(dtype=float).copy()
    values[rows] = np.exp(log)
    work.table["resistivity"] = values


def largest_change(change: NDArray) -> str:
    """Write the largest change of a logarithm in percent."""
    most = np.abs(np.expm1(change)).max(initial=0.0)
    return f"{100 * most:.1f}"


# Segments of a sounding -------------------------------------------


def find_segments(
    work: Work, rows: NDArray
) -> tuple[NDArray, NDArray]:
    """Return each MN/2, and the number of the one of each row."""
    if work.kind == "profile":
        return np.array([np.nan]), np.zeros(len(rows), dtype=int)
    mn2 = work.table["mn2"].to_numpy(dtype=float)[rows]
    ab2 = work.table["ab2"].to_numpy(dtype=float)[rows]
    known = np.isfinite(mn2)
    # In a Wenner array, MN changes at each point by design.
    if not known.all() or np.allclose(mn2, ab2 / 3, rtol=0.02):
        return np.array([np.nan]), np.zeros(len(rows), dtype=int)
    names, segment = np.unique(mn2, return_inverse=True)
    return names, segment.ravel()


def _gap(
    x: NDArray, y: NDArray, left: NDArray, right: NDArray
) -> tuple[float, bool]:
    """Return how much ``right`` is over ``left``, and if they meet.

    They meet if they share an AB/2. If not, each one is continued to
    the middle of the hole with the slope of its two nearest values.
    """
    shared = np.intersect1d(x[left], x[right])
    if shared.size:
        gaps = [
            y[right][x[right] == at].mean()
            - y[left][x[left] == at].mean()
            for at in shared
        ]
        return float(np.median(gaps)), True
    ends = x[left].max(), x[right].min()
    if ends[0] > ends[1]:
        # One is inside the other: compare it with a line.
        at = np.unique(x[right])
        values = np.interp(at, *mean_at(x[left], y[left]))
        inside = (at > x[left].min()) & (at < x[left].max())
        gaps = mean_at(x[right], y[right])[1] - values
        if inside.any():
            return float(np.median(gaps[inside])), True
        return float(np.median(gaps)), False
    middle = sum(ends) / 2
    a, b = mean_at(x[left], y[left]), mean_at(x[right], y[right])
    lines = (a[0][-2:], a[1][-2:]), (b[0][:2], b[1][:2])
    values = []
    for (px, py), at in zip(lines, (-1, 0), strict=True):
        slope = np.diff(py)[0] / np.diff(px)[0] if len(px) > 1 else 0
        values.append(py[at] + slope * (middle - px[at]))
    return float(values[1] - values[0]), False


def mean_at(x: NDArray, y: NDArray) -> tuple[NDArray, NDArray]:
    """Return one value for each place."""
    places, group = np.unique(x, return_inverse=True)
    group = group.ravel()
    return places, np.bincount(group, y) / np.bincount(group)


def find_shifts(
    x: NDArray, y: NDArray, segment: NDArray, least: float = 0.0
) -> tuple[NDArray, int]:
    """Return the shift of each segment, and the holes between them.

    The mean of the shifts is zero over the values, as in
    ``VerticalSounding``: nothing tells which segment is right. A
    jump under ``least`` percent stays.
    """
    count = segment.max() + 1
    order = sorted(
        range(count), key=lambda k: np.median(x[segment == k])
    )
    shift, holes = np.zeros(count), 0
    for before, after in pairwise(order):
        gap, meet = _gap(x, y, segment == before, segment == after)
        if abs(gap) < np.log1p(least / 100):
            gap = 0.0
        shift[after] = shift[before] + gap
        holes += not meet
    return shift - shift[segment].mean(), holes


def shift_of_each(
    work: Work, rows: NDArray, x: NDArray, y: NDArray
) -> NDArray:
    """Return the shift of each value of the curve."""
    _, segment = find_segments(work, rows)
    return find_shifts(x, y, segment)[0][segment]


# Curves -----------------------------------------------------------


def _expect_profile(x: NDArray, y: NDArray) -> NDArray:
    """Return the median of the nearest stations, with the station."""
    n = len(y)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.median(y[max(i - _SIDE, 0) : i + _SIDE + 1])
    return out


def expect_sounding(x: NDArray, y: NDArray) -> NDArray:
    """Return what the neighbours of each value say at its place.

    Each pair of neighbours gives a line, and the median of these
    lines is the answer, so one wrong neighbour does not change it.
    """
    out = np.empty(len(y))
    for i, at in enumerate(x):
        near = np.argsort(np.abs(x - at), kind="stable")
        near = near[near != i]
        left = near[x[near] < at][:_SIDE]
        right = near[x[near] > at][:_SIDE]
        same = near[x[near] == at]
        if len(left) < 2 or len(right) < 2:
            left = right = near[: 2 * _SIDE - 1]
        found = [
            y[a] + (y[b] - y[a]) * (at - x[a]) / (x[b] - x[a])
            for a in left
            for b in right
            if x[a] < x[b]
        ]
        out[i] = np.median([*found, *y[same]])
    return out


def _beyond(
    x: NDArray, y: NDArray, guess: NDArray, peaks: bool
) -> NDArray:
    """Return how far each value is over or under what is likely.

    A value between its two neighbours, or between one of them and
    ``guess``, is on a slope and not a spike. This keeps the sides
    of an anomaly. With ``peaks``, a value that goes on where one
    side was already going is good too. This keeps the lowest value
    of a fracture, which is the place to drill. The two ends have
    neighbours on one side only: their differences count for half.
    """
    places, group = np.unique(x, return_inverse=True)
    group = group.ravel()
    middle = np.array([np.median(y[x == at]) for at in places])
    sides = np.full((5, len(y)), np.nan)
    sides[0] = guess
    inner = group > 0
    sides[1, inner] = middle[group[inner] - 1]
    inner = group < len(places) - 1
    sides[2, inner] = middle[group[inner] + 1]
    if peaks:
        for row, way in ((3, -1), (4, 1)):
            far = group + 2 * way
            inner = (far >= 0) & (far < len(places))
            near, far = group[inner] + way, far[inner]
            slope = (middle[near] - middle[far]) / (
                places[near] - places[far]
            )
            ahead = places[group[inner]] - places[near]
            sides[row, inner] = middle[near] + slope * ahead
    low, high = np.nanmin(sides, axis=0), np.nanmax(sides, axis=0)
    over = np.maximum(y - high, 0) + np.minimum(y - low, 0)
    ends = (group == 0) | (group == len(places) - 1)
    return np.where(ends, over / 2, over)


def _bends(x: NDArray, y: NDArray) -> NDArray:
    """Return each value less the line between its two neighbours.

    Where the points are few, the curve itself turns between distant
    neighbours. The two nearest ones say more about the noise.
    """
    x, y = mean_at(x, y)
    if len(x) < 3:
        return np.zeros(1)
    part = (x[1:-1] - x[:-2]) / (x[2:] - x[:-2])
    return y[1:-1] - y[:-2] - part * (y[2:] - y[:-2])


def _spread(values: NDArray) -> float:
    return float(_MAD * np.median(np.abs(values)))


def find_spikes(
    work: Work,
    rows: NDArray,
    x: NDArray,
    y: NDArray,
    limit: float,
    least: float,
    side: str,
) -> tuple[NDArray, NDArray]:
    """Return the spikes, and what each should be.

    The worst goes first. Then the others are compared again without
    it, because a spike also spoils what is expected near it.
    """
    left = np.arange(len(y))
    expected = np.full(len(y), np.nan)
    while len(left) >= LEAST:
        shift = shift_of_each(work, rows[left], x[left], y[left])
        values = y[left] - shift
        if work.kind == "profile":
            guess = _expect_profile(x[left], values)
        else:
            guess = expect_sounding(x[left], values)
        rest = values - guess
        noise = min(_spread(rest), _spread(_bends(x[left], values)))
        over = _beyond(x[left], values, guess, work.kind == "profile")
        size = {"both": np.abs(over), "high": over, "low": -over}[side]
        worst = int(np.argmax(size))
        if size[worst] <= max(limit * noise, np.log1p(least / 100)):
            break
        expected[left[worst]] = guess[worst] + shift[worst]
        left = np.delete(left, worst)
    lost = np.isfinite(expected)
    if lost.any():
        # Between two good neighbours a line is nearer than a median.
        shift = shift_of_each(work, rows[left], x[left], y[left])
        curve = mean_at(x[left], y[left] - shift)
        _, segment = find_segments(work, rows)
        inside = (x > x[left].min()) & (x < x[left].max())
        for i in np.flatnonzero(lost & inside):
            own = shift[segment[left] == segment[i]]
            if own.size:
                expected[i] = np.interp(x[i], *curve) + own[0]
    return lost, expected


def smooth_curve(x: NDArray, y: NDArray, points: int) -> NDArray:
    """Fit a parabola on the nearest values of each one.

    The weights fall to zero at the edge (Cleveland, 1979).
    """
    out = np.empty(len(y))
    for i, at in enumerate(x):
        away = np.abs(x - at)
        order = np.sort(away)
        width = order[points] if len(y) > points else 1.1 * order[-1]
        t = away / width
        weight = np.sqrt(np.where(t < 1, (1 - t**3) ** 3, 0).clip(0))
        side = (x - at) / width
        terms = np.column_stack([np.ones_like(side), side, side**2])
        out[i] = np.linalg.lstsq(
            terms * weight[:, None], y * weight, rcond=1e-8
        )[0][0]
    return out


def rows_between(work: Work, at: NDArray) -> pd.DataFrame:
    """Return new rows of a profile, read between the stations."""
    from scipy.interpolate import PchipInterpolator

    rows, x, y = read_curve(work)
    used = work.table.iloc[rows]
    out = pd.DataFrame({"station": at})
    curve = PchipInterpolator(*mean_at(x, y))
    out["resistivity"] = np.exp(curve(at))
    for name in COORDINATES:
        if name in used:
            column = mean_at(x, used[name].to_numpy(dtype=float))
            out[name] = np.interp(at, *column)
    # Current, voltage and the like were not measured there.
    return out.assign(use=True)


def usual_step(x: NDArray) -> float:
    """Return the usual distance between two stations."""
    places = np.unique(x)
    if len(places) < 3:
        raise ValidationError("This needs at least three stations.")
    return float(np.median(np.diff(places)))


def replace_rows(work: Work, new: pd.DataFrame) -> None:
    """Put new rows in the place of those in use."""
    names, lost = work.table.columns, work.table[~work.use]
    if len(lost):
        new = pd.concat([new, lost], ignore_index=True)
    new = new.reindex(columns=names)
    place = _PLACE[work.kind]
    work.table = new.sort_values(place, kind="stable")


def running_level(x: NDArray, y: NDArray, length: float) -> NDArray:
    """Return the slow change of a profile.

    At each place it is the line with the median slope of the values
    over ``length``, then a mean over half of it.
    """
    from scipy.stats import theilslopes

    # A long profile is slow at each station, and does not need it.
    places = np.unique(x)
    if len(places) > 200:
        places = places[
            np.linspace(0, len(places) - 1, 200).astype(int)
        ]
    level = np.empty(len(places))
    for i, at in enumerate(places):
        away = np.abs(x - at)
        width = max(length / 2, np.sort(away)[min(LEAST, len(x)) - 1])
        near = away <= width
        slope = theilslopes(y[near], x[near])[0]
        level[i] = np.median(y[near] - slope * (x[near] - at))
    near = np.abs(np.subtract.outer(places, places)) <= length / 4
    return np.interp(x, places, near @ level / near.sum(axis=1))
