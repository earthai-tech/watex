"""Parameters of one conductive anomaly on a profile.

The definitions follow Figures 4 and 5, and Tables 2 and 3, of Kouadio
et al. (2022), doi:10.1029/2021WR031623. The paper describes shapes and
types with drawings. The numbers below turn the drawings into rules.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ...api.typing import NDArray

# A dip or a bump smaller than this part of the depth is noise.
NOISE = 0.10
# A shoulder lower than this part of the other one is not a shoulder.
ONE_SIDED = 0.50
# Width near the bottom, divided by the width at half depth. It is 0.20
# for a straight V, 0.45 for a round U and 1 for a box.
POINTED = 0.32
FLAT = 0.70
# Two sides of a line differ when one is this many times the other.
CONTRAST = 2.0
# Shoulder divided by minimum, under which a wide anomaly is a plane.
SHALLOW = 1.5
# A zone is narrow up to this number of dipole lengths.
NARROW = 4


def find_zone(resistivity: NDArray, station: int) -> tuple[int, int]:
    """Return the first and last index of the anomaly of a station.

    From the station, each side climbs to its shoulder: the first peak
    that reaches the median of the line. A side that never reaches the
    median stops at its highest point.
    """
    background = float(np.median(resistivity))
    left = _shoulder(resistivity[station::-1], background)
    right = _shoulder(resistivity[station:], background)
    return station - left, station + right


def _shoulder(side: NDArray, background: float) -> int:
    # Going down by more than this leaves the anomaly for another one.
    floor = side[0] - NOISE * max(background - side[0], 0.0)
    peak = 0
    for i in range(1, len(side)):
        if side[i] > side[peak]:
            peak = i
            continue
        drop = side[peak] - side[i]
        depth = side[peak] - side[0]
        if side[peak] >= background and drop > NOISE * depth:
            break
        if side[i] < floor:
            break
    # On a flat shoulder, the highest station is only noise. Take the
    # first station that is as high, within the noise.
    enough = side[peak] - NOISE * (side[peak] - side[0])
    return int(np.argmax(side[: peak + 1] >= enough))


def pseudo_fracturing_index(
    resistivity: NDArray, position: NDArray
) -> float:
    """Return ``sfi`` from the geometry of the zone, from 0 to sqrt(2).

    The lower shoulder is projected on the other flank. ``sfi`` joins
    the width and the depth at that level, each divided by its maximum.
    """
    low = int(np.argmin(resistivity))
    depth = float(np.ptp(resistivity))
    if depth == 0 or low in (0, len(resistivity) - 1):
        return 0.0
    left = low - int(np.argmax(resistivity[low::-1]))
    right = low + int(np.argmax(resistivity[low:]))
    if resistivity[left] <= resistivity[right]:
        shoulder, flank = left, np.arange(low, len(resistivity))
    else:
        shoulder, flank = right, np.arange(low, -1, -1)
    level = resistivity[shoulder]
    crossing = _crossing(position[flank], resistivity[flank], level)
    width = abs(crossing - position[shoulder]) / np.ptp(position)
    return float(np.hypot(width, (level - resistivity[low]) / depth))


def _crossing(x: NDArray, y: NDArray, level: float) -> float:
    """Return where ``y`` first reaches ``level``, from its start."""
    i = int(np.argmax(y >= level))
    if i == 0:
        return float(x[0] if y[0] >= level else x[-1])
    part = (level - y[i - 1]) / (y[i] - y[i - 1])
    return float(x[i - 1] + part * (x[i] - x[i - 1]))


def anomaly_shape(
    line: NDArray, position: NDArray, zone: tuple[int, int]
) -> str:
    """Return the shape: W, U, V, H, C, K or M (Table 2, Figure 4a).

    - ``C``: a step, with one shoulder only. ``K``: a step with several
      minima.
    - ``M``: a dip on a high, lower ground on both sides.
    - ``W``: several minima between two shoulders.
    - ``V``: one pointed minimum. ``U``: a round one. ``H``: a flat
      bottom between steep sides.
    """
    first, last = zone
    values, x = line[first : last + 1], position[first : last + 1]
    lowest, depth = values.min(), np.ptp(values)
    if depth == 0:
        return "C"
    level = (values - lowest) / depth
    if min(level[0], level[-1]) < ONE_SIDED:
        # The low side is a plane. Follow it beyond its first bump.
        side = line[last:] if level[-1] < level[0] else line[first::-1]
        side = (side - lowest) / depth
        end = np.flatnonzero(side >= ONE_SIDED)
        side = side[1 : end[0]] if end.size else side[1:]
        if level[-1] >= level[0]:
            level = level[::-1]
        level = np.concatenate([level, side])
        return "K" if _count_minima(level) > 1 else "C"
    before = _next_low(line[first::-1])
    after = _next_low(line[last:])
    if max(before, after) < lowest:
        return "M"
    if _count_minima(level) > 1:
        return "W"
    low = int(np.argmin(values))
    bottom, half = (
        _crossing(x[low:], level[low:], at)
        - _crossing(x[low::-1], level[low::-1], at)
        for at in (0.1, 0.5)
    )
    ratio = bottom / half
    if ratio < POINTED:
        return "V"
    return "U" if ratio < FLAT else "H"


def _count_minima(level: NDArray) -> int:
    # High walls at both ends, so a minimum at an end is counted.
    walls = np.concatenate([[2.0], level, [2.0]])
    return len(find_peaks(-walls, prominence=NOISE)[0])


def _next_low(side: NDArray) -> float:
    """Return the first low after a shoulder, or inf at a line end."""
    if len(side) == 1:
        return np.inf
    rising = np.flatnonzero(np.diff(side) > 0)
    return float(side[rising[0]] if rising.size else side[-1])


def anomaly_type(
    line: NDArray,
    position: NDArray,
    station: int,
    zone: tuple[int, int],
    dipole: float,
) -> str:
    """Return the type: EC, CB2P, NC or CP (Table 3, Figure 4b).

    - ``CB2P``: contact between two planes. One side of the line is at
      least twice as resistive as the other.
    - ``NC``: narrow zone, up to four dipole lengths.
    - ``EC``: extensive zone, wider than that.
    - ``CP``: conductive plane, as wide but shallow.
    """
    left, right = line[: station + 1], line[station:]
    if min(len(left), len(right)) > 1:
        sides = np.median(left), np.median(right)
        if max(sides) >= CONTRAST * min(sides):
            return "CB2P"
    first, last = zone
    if position[last] - position[first] <= NARROW * dipole:
        return "NC"
    shoulder = min(line[first], line[last])
    return "CP" if shoulder < SHALLOW * line[station] else "EC"
