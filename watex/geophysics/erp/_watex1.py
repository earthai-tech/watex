"""The computation of WATex 0.3.3, kept for published results.

It gives the same numbers, so models trained on tables made with 0.3.3
can still be used. Do not improve it: known defects are part of it.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import argrelextrema

from ...api.typing import NDArray

# Stations on each side of the drilling station.
_REACH = 3
_CHUNK = 7


def find_zone(resistivity: NDArray, station: int) -> tuple[int, int]:
    """Return three stations on each side, whatever the curve does."""
    last = len(resistivity) - 1
    return max(station - _REACH, 0), min(station + _REACH, last)


def pseudo_fracturing_index(
    resistivity: NDArray, position: NDArray, station: int
) -> float:
    """Return ``sfi`` from a polynomial, modulo sqrt(2)."""
    turns = sum(
        len(argrelextrema(resistivity, compare)[0])
        for compare in (np.less, np.greater)
    )
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        curve = np.poly1d(np.polyfit(position, resistivity, turns + 1))
        shoulder = min(
            resistivity[: station + 1].max(),
            resistivity[station:].max(),
        )
        roots = np.abs((curve - shoulder).r)
        after = roots[roots > position[station]]
        if not after.size:
            return float("nan")
        power = np.ptp(position)
        magnitude = np.ptp(resistivity)
        width = abs(position.min() - after[0]) / power
        depth = abs(resistivity.min() - shoulder) / magnitude
        return float(np.sqrt(width**2 + depth**2) % np.sqrt(2))


def anomaly_shape(zone: NDArray, station: int) -> str:
    """Return the shape from the medians and local extrema."""
    left, right = zone[: station + 1], zone[station:]
    start, end = left[0], right[-1]
    low_left, low_right = (
        len(argrelextrema(side, np.less)[0]) for side in (left, right)
    )
    high_left, high_right = (
        len(argrelextrema(side, np.greater)[0])
        for side in (left, right)
    )
    middle = np.median(zone)
    if (start >= middle) != (end >= middle):
        if not low_left and not low_right:
            return "C"
        if not low_left or not low_right:
            return "K"
    elif end > middle:
        if not low_left and not low_right:
            return "U"
        if sorted((low_left, low_right)) == [0, 1]:
            return "H"
        if low_left and low_right:
            return "W"
    elif start < middle and (high_left or high_right):
        return "M"
    return "V"


def anomaly_type(line: NDArray) -> str:
    """Return the type from the line cut in pieces of seven."""
    size = min(len(line), _CHUNK)
    if len(line) % (len(line) // size) == 0:
        pieces = np.split(line, len(line) // size)
    else:
        rest = len(line) % size
        pieces = np.split(
            line, np.arange(size, len(line) - rest, size)
        )
    wide = [_is_wide(piece) for piece in pieces]
    if all(wide):
        return "EC"
    if not any(wide):
        return "NC"
    changes = np.count_nonzero(np.diff(wide))
    alone = sum(wide) == 1 or len(wide) - sum(wide) == 1
    if (changes == 1 and not alone) or len(wide) == 2:
        return "CB2P"
    return "CP"


def _is_wide(piece: NDArray) -> bool:
    low = int(np.argmin(piece))
    left, right = piece[: low + 1], piece[low:]
    first = int(np.argmax(left))
    last = low + len(right) - 1 - int(np.argmax(right[::-1]))
    return last - first > 4
