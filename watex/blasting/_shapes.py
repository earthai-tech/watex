"""Distances between the quarry and the shapes around it."""

from __future__ import annotations

import struct
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from matplotlib.path import Path as Outline

from ..api.typing import NDArray
from ..exceptions import ValidationError

_SHAPES = {1: "point", 2: "line", 3: "area"}


def read_corners(name: str, places: Any) -> NDArray:
    """Return the (easting, northing) of the corners, closed."""
    if isinstance(places, pd.DataFrame):
        missing = {"easting", "northing"} - set(places.columns)
        if missing:
            raise ValidationError(
                f"`{name}` needs the columns easting and northing (m)."
            )
        places = places[["easting", "northing"]]
    corners = np.asarray(places, float)
    if corners.ndim != 2 or corners.shape[1] != 2 or len(corners) < 3:
        raise ValidationError(
            f"`{name}` needs the easting and northing of three "
            "corners or more."
        )
    if not np.isfinite(corners).all():
        raise ValidationError(f"`{name}` has an empty corner.")
    if (corners[0] != corners[-1]).any():
        corners = np.vstack([corners, corners[:1]])
    return corners


def read_wkb(data: bytes) -> tuple[str, list[NDArray]]:
    """Read a shape of a map: its type, and its outlines.

    The holes of an area are left out.
    """
    shape, parts, _ = _read_shape(data, 0)
    return shape, parts


def _read_shape(
    data: bytes, at: int
) -> tuple[str, list[NDArray], int]:
    order = "<" if data[at] else ">"
    (code,) = struct.unpack_from(order + "I", data, at + 1)
    at += 5
    sides = 2 + (code // 1000 in (1, 2)) + 2 * (code // 1000 == 3)
    code %= 1000

    def count(at: int) -> tuple[int, int]:
        return struct.unpack_from(order + "I", data, at)[0], at + 4

    def points(n: int, at: int) -> tuple[NDArray, int]:
        found = np.frombuffer(data, order + "f8", n * sides, at)
        return found.reshape(n, sides)[:, :2].astype(float), (
            at + 8 * n * sides
        )

    if code == 1:
        line, at = points(1, at)
        return "point", [line], at
    if code == 2:
        n, at = count(at)
        line, at = points(n, at)
        return "line", [line], at
    if code == 3:
        rings, at = count(at)
        lines = []
        for _ in range(rings):
            n, at = count(at)
            line, at = points(n, at)
            lines.append(line)
        return "area", lines[:1], at
    if code not in (4, 5, 6, 7):
        raise ValidationError(f"Shape {code} is not known.")
    n, at = count(at)
    shape, parts = "point", []
    for _ in range(n):
        shape, more, at = _read_shape(data, at)
        parts += more
    return shape, parts, at


class Lines(NamedTuple):
    """All the shapes as straight lines, and the row of each one."""

    start: NDArray
    end: NDArray
    row: NDArray


def to_lines(outlines: list[list[NDArray]]) -> Lines:
    start, end, row = [], [], []
    for i, parts in enumerate(outlines):
        for part in parts:
            # A point is a line of no length.
            a, b = (
                (part, part)
                if len(part) == 1
                else (part[:-1], part[1:])
            )
            start.append(a)
            end.append(b)
            row.append(np.full(len(a), i))
    if not start:
        none = np.empty((0, 2))
        return Lines(none, none, np.empty(0, int))
    return Lines(*map(np.concatenate, (start, end, row)))


def _nearest_on(
    start: NDArray, end: NDArray, points: NDArray
) -> tuple[NDArray, NDArray]:
    """Return the distance of lines to points, and the place."""
    along = end - start
    size = np.maximum((along**2).sum(axis=1), 1e-12)
    gap = points[None] - start[:, None]
    part = np.clip(
        (gap * along[:, None]).sum(-1) / size[:, None], 0, 1
    )
    place = start[:, None] + part[..., None] * along[:, None]
    return np.linalg.norm(points[None] - place, axis=-1), place


def _cross(lines: Lines, corners: NDArray) -> NDArray:
    """Say which lines cross the border of the quarry."""

    def side(a, b, c):
        return np.sign(
            (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
            - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
        )

    a, b = lines.start[:, None], lines.end[:, None]
    c, d = corners[None, :-1], corners[None, 1:]
    return (
        (side(a, b, c) * side(a, b, d) < 0)
        & (side(c, d, a) * side(c, d, b) < 0)
    ).any(axis=1)


def measure(
    corners: NDArray, outlines: list[list[NDArray]], shapes: list[str]
) -> tuple[NDArray, NDArray]:
    """Return the distance of each shape and its nearest place."""
    count = len(outlines)
    distance = np.full(count, np.inf)
    place = np.full((count, 2), np.nan)
    lines = to_lines(outlines)
    border = Lines(corners[:-1], corners[1:], np.empty(0))
    inside = Outline(corners)
    for first in range(0, len(lines.row), 20_000):
        some = Lines(*(v[first : first + 20_000] for v in lines))
        # From the corners of the quarry to the lines, then from both
        # ends of the lines to the border.
        away, near = _nearest_on(some.start, some.end, border.start)
        best = away.argmin(axis=1)
        rows = np.arange(len(best))
        away, near = away[rows, best], near[rows, best]
        for tip in (some.start, some.end):
            other = _nearest_on(border.start, border.end, tip)[0].min(
                0
            )
            other[inside.contains_points(tip)] = 0
            closer = other < away
            away[closer], near[closer] = other[closer], tip[closer]
        away[_cross(some, corners)] = 0
        order = np.argsort(away, kind="stable")[::-1]
        closer = away[order] < distance[some.row[order]]
        order = order[closer]
        # The nearest one is written last.
        distance[some.row[order]] = away[order]
        place[some.row[order]] = near[order]
    for i, shape in enumerate(shapes):
        if shape == "area" and distance[i] > 0:
            for part in outlines[i]:
                if len(part) > 2 and Outline(part).contains_point(
                    corners[0]
                ):
                    distance[i], place[i] = 0, corners[0]
    return distance, place


def measure_ground(
    ground: NDArray, outlines: list[list[NDArray]], shapes: list[str]
) -> NDArray:
    """Return the distance from each place to the nearest shape."""
    from scipy.spatial import cKDTree

    lines = to_lines(outlines)
    if not len(lines.row):
        return np.full(len(ground), np.inf)
    # Marks every 4 m on the lines: the error is under 0.2 m at 10 m.
    length = np.linalg.norm(lines.end - lines.start, axis=1)
    count = np.maximum(np.ceil(length / 4).astype(int), 1) + 1
    which = np.repeat(np.arange(len(count)), count)
    step = np.arange(len(which)) - np.repeat(
        np.cumsum(count) - count, count
    )
    part = (step / (count[which] - 1))[:, None]
    marks = lines.start[which] * (1 - part) + lines.end[which] * part
    distance = cKDTree(marks).query(ground)[0]
    low, high = ground.min(axis=0), ground.max(axis=0)
    for parts, shape in zip(outlines, shapes, strict=True):
        for part in parts if shape == "area" else ():
            if (part.min(axis=0) < high).all() and (
                part.max(axis=0) > low
            ).all():
                distance[Outline(part).contains_points(ground)] = 0
    return distance
