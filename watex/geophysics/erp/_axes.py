"""Axes: lows or highs that continue from one line to the next."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

# A larger distance than this many steps is a hole in the line.
_HOLE = 2.5
# One very strong peak must not make an axis alone.
_CAP = 2.0


@dataclass
class Peaks:
    """Peaks of one line, sorted by station."""

    station: np.ndarray
    strength: np.ndarray
    at_end: np.ndarray


@dataclass
class Axis:
    """Peaks that follow each other: one (line, peak) for each."""

    places: list[tuple[int, int]]
    strength: float


def smooth_line(
    station: np.ndarray, values: np.ndarray, width: float
) -> np.ndarray:
    """Smooth a line, but not across its holes."""
    steps = np.diff(station)
    step = float(np.median(steps))
    holes = np.flatnonzero(steps > _HOLE * step) + 1
    parts = []
    for part in np.split(values, holes):
        # One bad reading must not become an anomaly.
        clean = median_filter(part, 3, mode="nearest")
        parts.append(
            gaussian_filter1d(clean, width / step, mode="nearest")
            if width
            else clean
        )
    return np.concatenate(parts)


def find_line_peaks(
    station: np.ndarray,
    values: np.ndarray,
    width: float,
    smallest: float,
) -> Peaks:
    """Smooth a line, and return its highs above its sides."""
    smooth = smooth_line(station, values, width)
    top, found = find_peaks(smooth, prominence=0)
    height = found["prominences"]
    last = len(smooth) - 1
    # A high at the end of a line is compared with its only side.
    ends = [
        (i, _height_of_end(line))
        for i, line in ((0, smooth), (last, smooth[::-1]))
    ]
    top = np.append(top, [i for i, _ in ends]).astype(int)
    height = np.append(height, [h for _, h in ends])
    order = np.argsort(top)
    top, height = top[order], height[order]
    kept = (height > 0) & (height >= smallest)
    top = top[kept]
    return Peaks(
        station[top],
        height[kept],
        (top <= 1) | (top >= last - 1),
    )


def _height_of_end(line: np.ndarray) -> float:
    """Return how far the line goes down from its first value."""
    higher = np.flatnonzero(line > line[0])
    until = higher[0] if higher.size else len(line)
    return float(line[0] - line[:until].min())


def strongest(
    lines: list[Peaks],
    position: np.ndarray,
    reach: float,
    step: float,
    used: list[np.ndarray] | None = None,
) -> Axis | None:
    """Return the chain of peaks with the largest total strength.

    ``reach`` is how far a chain may move along the lines, for each
    metre from one line to the next. One ``step`` is added, because a
    peak is only known to the nearest station.
    """
    best: Axis | None = None
    totals, origins = [], []
    for k, peaks in enumerate(lines):
        total = peaks.strength.copy()
        origin = np.full(len(total), -1)
        if used is not None:
            total[used[k]] = -np.inf
        if k and len(total) and len(totals[-1]):
            limit = reach * (position[k] - position[k - 1]) + step
            before = lines[k - 1].station
            near = (
                np.abs(peaks.station[:, None] - before[None]) <= limit
            )
            score = np.where(near, totals[-1][None], -np.inf)
            choice = score.argmax(axis=1)
            gain = score[np.arange(len(total)), choice]
            linked = gain > 0
            total[linked] += gain[linked]
            origin[linked] = choice[linked]
        totals.append(total)
        origins.append(origin)
        if len(total):
            top = int(total.argmax())
            if total[top] > (best.strength if best else 0):
                best = Axis([(k, top)], float(total[top]))
    if best is None:
        return None
    k, i = best.places[0]
    while origins[k][i] >= 0:
        k, i = k - 1, int(origins[k][i])
        best.places.append((k, i))
    best.places.reverse()
    return best


def find_axes(
    lines: list[tuple[np.ndarray, np.ndarray]],
    position: np.ndarray,
    *,
    width: float,
    smallest: float,
    reach: float,
    min_lines: int,
    n_random: int,
    random: np.random.Generator,
) -> tuple[list[Peaks], list[tuple[Axis, float]]]:
    """Return the peaks, and the axes with their chance.

    The strongest axis comes first. The chance compares it with the
    strongest axis of maps without any structure: each line keeps its
    values, but slides by a random distance, and what leaves at one
    end comes back at the other.
    """
    peaks = [find_line_peaks(s, v, width, smallest) for s, v in lines]
    every = np.concatenate([p.strength for p in peaks])
    limit = _CAP * float(np.median(every)) if every.size else 0.0
    slid = [
        [
            find_line_peaks(s, np.roll(v, k), width, smallest)
            for k in range(len(v))
        ]
        for s, v in lines
    ]
    for one in (*peaks, *(p for row in slid for p in row)):
        one.strength = np.minimum(one.strength, limit)

    step = float(np.median([np.median(np.diff(s)) for s, _ in lines]))
    by_chance = np.zeros(n_random)
    for i in range(n_random):
        axis = strongest(
            [row[random.integers(len(row))] for row in slid],
            position,
            reach,
            step,
        )
        by_chance[i] = axis.strength if axis else 0.0

    used = [np.zeros(len(p.station), dtype=bool) for p in peaks]
    found = []
    while (
        axis := strongest(peaks, position, reach, step, used)
    ) is not None:
        for k, i in axis.places:
            used[k][i] = True
        if len(axis.places) >= min_lines:
            as_strong = int((by_chance >= axis.strength).sum())
            found.append((axis, (as_strong + 1) / (n_random + 1)))
    return peaks, found
