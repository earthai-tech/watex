"""Parallel sections moved apart, and the axes around them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from matplotlib.ticker import MaxNLocator

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ._scene import Label, Stroke

ALIGN = ("map", "start", "middle", "end")
FRAMES = ("ruler", "box", "none")
AXES = "Axes"
_GREY = "#495057"
# What a wall hides behind it, for its height, seen from UP degrees.
_HIDDEN, UP = 1.3, 36.0
# Lines that turn more than this are not parallel (degrees).
_PARALLEL = 25


def choose_height(
    walls: Mapping[str, Any], spacing: float | None
) -> float:
    """Return a scale of heights that leaves room between lines."""
    long = max(np.ptp(w.x) for w in walls.values())
    high = max(w.bottom for w in walls.values())
    # Not so low that nothing can be read on a section.
    tall = max((spacing or 0) / _HIDDEN, 0.16 * long)
    return float(np.clip(round(tall / high, 1), 1, 10))


class Spread:
    """How the lines are moved for the figure.

    ``along`` is the direction of the lines, and ``across`` goes from
    one to the next.
    """

    def __init__(
        self,
        walls: Mapping[str, Any],
        spacing: float | str | None,
        align: str,
        tall: float,
    ) -> None:
        ways = np.array(
            [w.place[-1] - w.place[0] for w in walls.values()]
        )
        ways /= np.linalg.norm(ways, axis=1)[:, None]
        # A line can be measured in the other direction.
        ways *= np.where(ways @ ways[0] < 0, -1, 1)[:, None]
        along = ways.mean(axis=0)
        along /= np.linalg.norm(along)
        turned = np.degrees(np.arccos(np.clip(ways @ along, -1, 1)))
        self.parallel = bool((turned < _PARALLEL).all())
        if (
            spacing is not None or align != "map"
        ) and not self.parallel:
            raise ValidationError(
                "`spacing` and `align` need parallel lines. Choose "
                "some of them with `lines`."
            )
        self.along = along if along[0] >= 0 else -along
        self.across = np.array([-self.along[1], self.along[0]])
        self.names = sorted(
            walls, key=lambda n: self._middle(walls[n])[1]
        )
        middles = [self._middle(walls[n])[1] for n in self.names]
        self.offsets = np.array(middles) - middles[0]
        steps = np.diff(self.offsets)
        self.true = float(np.median(steps)) if len(steps) else 0.0
        self.spacing = None
        if spacing is not None and len(steps):
            self.spacing = (
                self._choose(tall) if spacing == "auto" else spacing
            )
            if np.isclose(self.spacing, self.true, rtol=0.02):
                self.spacing = None
        self.moved = self.spacing is not None or align != "map"
        self._shift = self._find_shift(walls, align)

    def _middle(self, wall: Any) -> NDArray:
        both = wall.place @ np.array([self.along, self.across]).T
        return (both.min(axis=0) + both.max(axis=0)) / 2

    def _choose(self, tall: float) -> float:
        """Return a round distance, so that no section is hidden.

        A little of the bottom can be hidden: sections are narrow
        there.
        """
        wanted = _HIDDEN * tall
        if self.true >= 0.85 * wanted:
            return self.true
        size = 10 ** np.floor(np.log10(wanted))
        steps = size * np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10])
        return float(steps[steps >= wanted - 1e-9][0])

    def _find_shift(
        self, walls: Mapping[str, Any], align: str
    ) -> dict[str, NDArray]:
        out, first = {}, None
        for i, name in enumerate(self.names):
            along = walls[name].place @ self.along
            low, high = along.min(), along.max()
            place = {
                "map": 0.0,
                "start": low,
                "middle": (low + high) / 2,
                "end": high,
            }[align]
            first = place if first is None else first
            move = (first - place) * self.along
            if self.spacing is not None:
                side = i * self.spacing - self.offsets[i]
                move = move + side * self.across
            out[name] = move
        return out

    def move(self, name: str, place: NDArray) -> NDArray:
        """Return the place of points of a line in the figure."""
        return place + self._shift[name]

    def nearest(self, walls: Mapping[str, Any], place: NDArray) -> str:
        """Return the line that is the nearest to a point."""
        return min(
            self.names,
            key=lambda n: np.linalg.norm(
                walls[n].place - place, axis=1
            ).min(),
        )

    @property
    def view(self) -> tuple[float, float]:
        """The angles that show parallel sections well."""
        normal = np.degrees(np.arctan2(*self.across[::-1]))
        some = [
            (normal + half + side + 180) % 360 - 180
            for half in (0, 180)
            for side in (-35, 35)
        ]
        return UP, float(min(some, key=lambda a: abs(a + 60)))

    @property
    def note(self) -> str:
        """Say what is not true in the figure."""
        if self.spacing is None:
            return ""
        return (
            f"Lines {_round(self.true)} m apart, drawn "
            f"{self.spacing:g} m apart. "
        )


def _round(value: float) -> str:
    digits = max(1 - int(np.floor(np.log10(max(value, 1e-6)))), 0)
    return f"{value:.{digits}f}"


def add_box(
    spread: Spread,
    walls: Mapping[str, Any],
    heights: tuple[float, float],
    scale: float,
    strokes: list[Stroke],
    labels: list[Label],
) -> None:
    """Draw a box around the sections, with coordinates."""
    along, across = (
        (spread.along, spread.across)
        if spread.parallel
        else (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    )
    axes = np.array([along, across])
    every = np.vstack([w.place for w in walls.values()]) @ axes.T
    low, high = every.min(axis=0), every.max(axis=0)
    size = float((high - low).max())
    room = 0.02 * size
    low, high = low - room, high + room
    bottom, top = heights
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
    ring = (low + square * (high - low)) @ axes
    floor = np.column_stack([ring, np.full(5, bottom)])
    strokes.append(Stroke(AXES, floor, _GREY, 0.8))
    for corner in ring[:4]:
        edge = np.array([[*corner, bottom], [*corner, top]])
        strokes.append(Stroke(AXES, edge, _GREY, 0.8))
    names = _name_axes(spread, axes)
    for axis in (0, 1):
        other = 1 - axis
        way = axes[axis]
        # Two edges have this direction. The one in front is used.
        starts = [
            np.where(np.arange(2) == axis, low, [e, e]) @ axes
            for e in (low[other], high[other])
        ]
        long = high[axis] - low[axis]
        title, kind = names[axis]
        gap = (high[other] - low[other]) * axes[other]
        for e, start in enumerate(starts):
            # The other edge is behind, or this one is not used.
            behind = gap if e == 0 else -gap
            out = -behind / np.linalg.norm(behind)
            found = _find_ticks(spread, kind, start, way, long, walls)
            for place, text in found:
                points = np.array([[*place, bottom]] * 2)
                points[1, :2] += behind
                labels.append(
                    Label(AXES, points.copy(), text, "axis", 7.0)
                )
                points[1, :2] = place + 0.4 * room * out
                strokes.append(Stroke(AXES, points, _GREY, 0.8))
            points = np.array(
                [[*(start + long / 2 * way), bottom]] * 2
            )
            points[1, :2] += behind
            labels.append(
                Label(AXES, points, title, "title", 8.0, True)
            )
    count = int(
        np.clip(round(20 * (top - bottom) * scale / size), 2, 7)
    )
    ticks = MaxNLocator(count, steps=[1, 2, 5, 10]).tick_values(
        bottom, top
    )
    for tick in ticks[(ticks >= bottom) & (ticks <= top)]:
        points = np.column_stack([ring[:4], np.full(4, tick)])
        labels.append(
            Label(AXES, points, f"{tick:g} m", "height", 7.0)
        )


def _name_axes(spread: Spread, axes: NDArray) -> list[tuple[str, str]]:
    """Choose the coordinate that changes most along each edge."""
    if spread.moved:
        return [
            ("Distance (m)", "distance"),
            ("Distance between lines (m)", "lines"),
        ]
    both = [("Easting (m)", "easting"), ("Northing (m)", "northing")]
    east = abs(axes[0, 0]) >= abs(axes[0, 1])
    return both if east else both[::-1]


def _find_ticks(
    spread: Spread,
    kind: str,
    start: NDArray,
    way: NDArray,
    long: float,
    walls: Mapping[str, Any],
) -> list[tuple[NDArray, str]]:
    """Return the place and the text of each tick of an edge."""
    if kind == "lines":
        out = []
        for name, offset in zip(
            spread.names, spread.offsets, strict=True
        ):
            middle = walls[name].place.mean(axis=0)
            place = start + ((middle - start) @ way) * way
            out.append((place, f"{offset:.0f}"))
        return out
    if kind == "distance":
        first = min((w.place @ way).min() for w in walls.values())
        value, slope = start @ way - first, 1.0
    else:
        k = 0 if kind == "easting" else 1
        value, slope = start[k], way[k]
    ends = sorted((value, value + slope * long))
    ticks = MaxNLocator(6, steps=[1, 2, 5, 10]).tick_values(*ends)
    ticks = ticks[(ticks >= ends[0]) & (ticks <= ends[1])]
    return [
        (start + (t - value) / slope * way, f"{t:.0f}") for t in ticks
    ]
