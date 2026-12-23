"""Drawings in three dimensions, with matplotlib only."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage
from scipy.spatial import ConvexHull

from ..api.typing import ArrayLike, NDArray
from ..plotting import draw_scale, section_colors, section_levels
from ._block import UNITS, GroundBlock, edges

if TYPE_CHECKING:
    from mpl_toolkits.mplot3d import Axes3D

    from ._bodies import TargetBodies

_INK = "#222222"
# Points of the drawings: along a line, down, and for the bodies.
_ALONG, _DOWN, _FINE = 90, 36, 130
_SITE = "#111111"
_BODIES = ("#e8590c", "#1971c2", "#2f9e44", "#9c36b5", "#c2255c")
_LIGHT = np.array([-0.45, -0.6, 0.95])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
# The cube around a cell in six tetrahedra, along the same diagonal.
_CORNERS = np.array(
    [
        *((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1)),
        *((1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)),
    ]
)
_TETRAHEDRA = (
    *((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7)),
    *((0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)),
)


def _new(ax: Axes3D | None, view: tuple[float, float]) -> Axes3D:
    if ax is None:
        figure = plt.figure(figsize=(11, 7.4))
        ax = figure.add_subplot(projection="3d")
    ax.view_init(*view)
    return ax


def draw_block(
    block: GroundBlock,
    kind: str,
    ax: Axes3D | None,
    name: str,
    levels: ArrayLike | None,
    lines: Sequence[str] | None,
    cut: bool,
    height: float | None,
    view: tuple[float, float],
) -> Axes3D:
    """Draw the volume or the fence, with filled contours."""
    ax = _new(ax, view)
    if levels is None:
        shown = [s.values[name].ravel() for s in block.sheets.values()]
        levels = section_levels(
            np.concatenate(shown), log=name == "resistivity"
        )
    levels = np.asarray(levels, dtype=float)
    tint, norm = section_colors(levels)
    if kind == "fence":
        faces, values, light = _fence(block, name, lines)
    else:
        faces, values, light = _solid(ax, block, name, cut, view[1])
    faces, values, light = _contour(faces, values, light, levels, name)
    paint = tint(norm(values))
    paint[:, :3] *= light[:, None]
    _add(ax, faces, paint)
    solid = None
    if kind == "block" and cut:
        solid = _corner(block, view[1])
    _draw_lines(ax, block, lines, solid, kind == "fence")
    _finish(ax, block, height)
    _add_scale(ax, levels, UNITS[name])
    return ax


def _add(ax: Axes3D, faces: NDArray, paint: NDArray) -> None:
    ax.add_collection3d(
        # The thin edges close the gaps between the triangles.
        Poly3DCollection(
            faces, facecolors=paint, edgecolors=paint, linewidths=0.35
        )
    )


def _add_scale(ax: Axes3D, levels: NDArray, label: str) -> None:
    """Draw the scale of colors of a section under the view."""
    box = ax.get_position()
    # The numbers need some room to be read.
    wide = max(0.8 * box.width, 6 / ax.figure.get_figwidth())
    below = ax.figure.add_axes(
        [box.x0 + 0.1 * box.width, box.y0 + 0.08, wide, 0.09]
    )
    below.set_axis_off()
    draw_scale(below, levels, label)


def draw_bodies(
    found: TargetBodies,
    ax: Axes3D | None,
    fence: bool,
    height: float | None,
    view: tuple[float, float],
) -> Axes3D:
    """Draw each body as a smooth volume, under the ground."""
    ax = _new(ax, view)
    block = found.block_
    scale = _height(block) if height is None else height
    faces, paint = [], []
    chance = np.nan_to_num(found.chance_)
    for i in range(1, found.n_bodies_ + 1):
        # The other bodies are taken out, with a cell around this one.
        others = (found.label_ != i) & (found.label_ > 0)
        shape = np.where(others, 0, chance)
        near = _grow(found.label_ == i)
        some = _surface(
            *_refine(block, np.where(near, shape, 0), found),
            found.min_chance,
        )
        color = np.array(
            mcolors.to_rgb(_BODIES[(i - 1) % len(_BODIES)])
        )
        faces.append(some)
        paint.append(_shade(some, color, scale))
        ax.plot([], [], "s", color=color, label=_title(found, i))
    if faces and sum(map(len, faces)):
        _add(ax, np.vstack(faces), np.vstack(paint))
    _draw_box(ax, block)
    if fence:
        _draw_lines(ax, block)
    for i, site in found.sites_.iterrows():
        row = np.argmin(np.abs(block.northing - site["northing"]))
        column = np.argmin(np.abs(block.easting - site["easting"]))
        top = block.elevation[row, column]
        reach = 0.12 * np.ptp(_bottom_top(block))
        ax.plot(
            [site["easting"]] * 2,
            [site["northing"]] * 2,
            [top + reach, top - site["bottom"]],
            color=_SITE,
            linewidth=2.2,
            zorder=20,
            label="Best place to drill" if i == 1 else None,
        )
    if found.n_bodies_:
        ax.legend(
            loc="upper left",
            frameon=False,
            fontsize="small",
            bbox_to_anchor=(-0.05, 1.02),
        )
    _finish(ax, block, scale)
    return ax


def _title(found: TargetBodies, i: int) -> str:
    volume = found.bodies_["volume"][i]
    return f"Body {i}: {float(f'{volume:.2g}'):,.0f} m³"


def _bottom_top(block: GroundBlock) -> tuple[float, float]:
    inside = np.isfinite(block.distance)
    ground = block.elevation[inside]
    deep = block.depth[-1] + block.cell[1] / 2
    return float(ground.min() - deep), float(ground.max())


def _height(block: GroundBlock) -> float:
    low, high = _bottom_top(block)
    wide = max(np.ptp(block.easting), np.ptp(block.northing))
    size = 0.32 * wide / (high - low)
    return float(max(1, min(round(size), 10)))


def _finish(
    ax: Axes3D, block: GroundBlock, height: float | None
) -> None:
    scale = _height(block) if height is None else height
    low, high = _bottom_top(block)
    # Beside another view, nothing can go out of the axes.
    alone = len(ax.figure.axes) == 1
    side = block.cell[0]
    x, y = edges(block.easting, side), edges(block.northing, side)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(low, high))
    ax.set_box_aspect(
        (np.ptp(x), np.ptp(y), scale * (high - low)),
        zoom=1.25 if alone else 1.0,
    )
    ax.set_xlabel("Easting (m)", labelpad=6)
    ax.set_ylabel("Northing (m)", labelpad=6)
    times = "" if scale == 1 else f", {scale:g} times higher"
    ax.set_zlabel(f"Elevation (m){times}", labelpad=4)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize="x-small")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.set_major_locator(plt.MaxNLocator(4))
        axis.line.set_color("#888888")


def _draw_box(ax: Axes3D, block: GroundBlock) -> None:
    """Draw the ground surface and the edges of the block."""
    hull = _hull(block)
    faces, inside = _top(block, hull)
    faces = _split([faces, inside], 1, 0)[0]
    ax.add_collection3d(
        Poly3DCollection(
            faces, facecolors="#8d7b5f", edgecolors="none", alpha=0.13
        )
    )
    path = _follow(np.vstack([hull, hull[:1]]), block.cell[0])
    ground = _ground(block, path)
    deep = block.depth[-1] + block.cell[1] / 2
    for down in (0, deep):
        ax.plot(*path.T, ground - down, color="#9a9a9a", linewidth=0.8)
    for x, y in hull:
        z = _ground(block, np.array([[x, y]]))[0]
        ax.plot(
            [x, x],
            [y, y],
            [z, z - deep],
            color="#9a9a9a",
            linewidth=0.8,
        )


def _draw_lines(
    ax: Axes3D,
    block: GroundBlock,
    lines: Sequence[str] | None = None,
    removed: Callable[[NDArray], NDArray] | None = None,
    distances: bool = False,
) -> None:
    lift = 0.01 * np.ptp(_bottom_top(block))
    # The start of a line that begins in the corner has no name there.
    for name in lines or block.sheets:
        sheet = block.sheets[name]
        x = np.linspace(sheet.x[0], sheet.x[-1], 200)
        path = np.column_stack(
            [
                *(np.interp(x, sheet.x, v) for v in sheet.place.T),
                np.interp(x, sheet.x, sheet.elevation) + lift,
            ]
        )
        shown = np.ones(len(x), dtype=bool)
        if removed is not None:
            shown = removed(path[:, :2]) <= 0
            if not shown.any():
                continue
        seen = np.where(shown[:, None], path, np.nan)
        ax.plot(*seen.T, color=_INK, linewidth=1.3, zorder=15)
        if distances:
            _write_distances(ax, sheet.x, x, path, lift)
        first = 0 if shown[0] else len(x) - 1
        ax.text(
            *path[first, :2],
            path[first, 2] + 9 * lift,
            name,
            weight="bold",
            ha="center",
            zorder=25,
        )
    for name, (place, _) in block.soundings.items():
        z = _ground(block, np.atleast_2d(place))[0] + lift
        ax.plot(*place, z, "^", color="white", mec=_INK, zorder=16)
        ax.text(
            *(*place, z + 6 * lift), name, fontsize="small", zorder=25
        )


def _write_distances(
    ax: Axes3D, ends: NDArray, x: NDArray, path: NDArray, lift: float
) -> None:
    step = _nice(np.ptp(ends) / 5)
    for mark in np.arange(ends[0] + step, ends[-1] + 1e-6, step):
        east, north, up = (np.interp(mark, x, v) for v in path.T)
        ax.plot(
            *([east] * 2, [north] * 2, [up, up + 4 * lift]),
            color=_INK,
            linewidth=0.9,
            zorder=15,
        )
        ax.text(
            *(east, north, up + 6 * lift),
            f"{mark:g}",
            fontsize="xx-small",
            ha="center",
            zorder=25,
        )


def _corner(
    block: GroundBlock, around: float
) -> Callable[[NDArray], NDArray]:
    """Return a function, positive in the corner nearest to the eye."""
    hull = _hull(block)
    middle = (hull.min(axis=0) + hull.max(axis=0)) / 2
    angle = np.radians(around)
    eye = np.array([np.cos(angle), np.sin(angle)])
    side = np.where(eye >= 0, 1.0, -1.0)
    return lambda place: ((place - middle) * side).min(axis=-1)


def _nice(size: float) -> float:
    power = 10 ** np.floor(np.log10(size))
    steps = np.array([1, 2, 5, 10]) * power
    return float(steps[np.argmin(np.abs(np.log(steps / size)))])


def _hull(block: GroundBlock) -> NDArray:
    """Return the outline of the lines on the map."""
    places = [s.place for s in block.sheets.values()]
    places += [np.atleast_2d(p) for p, _ in block.soundings.values()]
    points = np.vstack(places)
    return points[ConvexHull(points).vertices]


def _within(place: NDArray, hull: NDArray) -> NDArray:
    """Return the distance to the outline, positive inside."""
    after = np.roll(hull, -1, axis=0) - hull
    after /= np.linalg.norm(after, axis=1)[:, None]
    inward = np.column_stack([-after[:, 1], after[:, 0]])
    gap = place[..., None, :] - hull
    return (gap * inward).sum(axis=-1).min(axis=-1)


def _follow(path: NDArray, step: float) -> NDArray:
    """Add points on a path, to follow the ground."""
    parts = []
    for start, end in itertools.pairwise(path):
        count = int(np.ceil(np.linalg.norm(end - start) / step)) + 1
        part = np.linspace(0, 1, max(count, 2))[:-1, None]
        parts.append(start + part * (end - start))
    return np.vstack([*parts, path[-1:]])


def _read(
    values: NDArray, axes: Sequence[NDArray], place: Sequence[NDArray]
) -> NDArray:
    """Read a grid between its cells, with a smooth curve."""
    rows = [
        np.interp(p, axis, np.arange(len(axis)))
        for axis, p in zip(
            axes, np.broadcast_arrays(*place), strict=True
        )
    ]
    return ndimage.map_coordinates(
        values, rows, order=3, mode="nearest"
    )


def _ground(block: GroundBlock, place: NDArray) -> NDArray:
    axes = block.northing, block.easting
    return _read(block.elevation, axes, (place[..., 1], place[..., 0]))


def _filled(values: NDArray) -> NDArray:
    """Give the nearest value to the cells that have none."""
    empty = ~np.isfinite(values)
    if not empty.any():
        return values
    nearest = ndimage.distance_transform_edt(
        empty, return_distances=False, return_indices=True
    )
    return values[tuple(nearest)]


def _triangles(points: NDArray) -> NDArray:
    """Cut a net of points in triangles."""
    a, b = points[:-1, :-1], points[:-1, 1:]
    c, d = points[1:, 1:], points[1:, :-1]
    size = points.shape[-1]
    both = np.stack([a, b, c, a, c, d], axis=2)
    return both.reshape(-1, 3, size)


def _split(
    parts: list[NDArray], which: int, level: float, both: bool = False
) -> list[NDArray]:
    """Cut the triangles where a value crosses a level.

    ``parts`` are arrays with one row for each triangle and one
    column for each corner. Only the side above the level is kept,
    or both sides.
    """
    value = parts[which]
    above = value >= level
    count = above.sum(axis=1)
    kept = [p[(count == 3) | (both & (count == 0))] for p in parts]
    pieces = [kept]
    for alone, is_up in ((1, True), (2, False)):
        rows = np.flatnonzero(count == alone)
        if not rows.size:
            continue
        # The corner that is alone on its side comes first.
        first = np.argmax(above[rows] == is_up, axis=1)
        turn = (first[:, None] + np.arange(3)) % 3
        some = [p[rows[:, None], turn] for p in parts]
        v = some[which]
        t = (level - v[:, :1]) / (v[:, 1:] - v[:, :1])
        ends = []
        for p in some:
            w = t.reshape(*t.shape, *[1] * (p.ndim - 2))
            ends.append(p[:, :1] + w * (p[:, 1:] - p[:, :1]))
        if both or is_up:
            pieces.append(
                [
                    np.concatenate([p[:, :1], e], axis=1)
                    for p, e in zip(some, ends, strict=True)
                ]
            )
        if both or not is_up:
            for a, b, c in ((0, 1, 2), (0, 2, 3)):
                pieces.append(
                    [
                        np.concatenate(
                            [e[:, :1], p[:, 1:], e[:, 1:]], 1
                        )[:, [a, b, c]]
                        for p, e in zip(some, ends, strict=True)
                    ]
                )
    return [np.concatenate(p) for p in zip(*pieces, strict=True)]


def _contour(
    faces: NDArray,
    values: NDArray,
    light: NDArray,
    levels: NDArray,
    name: str,
) -> tuple[NDArray, NDArray, NDArray]:
    """Cut the triangles, so that each one has only one color."""
    log = name == "resistivity"
    parts = [faces, values, light]
    for level in np.log(levels) if log else levels:
        parts = _split(parts, 1, level, both=True)
    faces, values, light = parts
    middle = values.mean(axis=1)
    return faces, np.exp(middle) if log else middle, light[:, 0]


def _wall(path: NDArray, ground: NDArray, depth: NDArray) -> NDArray:
    """Return the points of a surface under a path."""
    return np.stack(
        [
            np.broadcast_to(path[:, 0], (len(depth), len(path))),
            np.broadcast_to(path[:, 1], (len(depth), len(path))),
            ground - depth[:, None],
        ],
        axis=-1,
    )


def _fence(
    block: GroundBlock, name: str, lines: Sequence[str] | None
) -> tuple[NDArray, NDArray, NDArray]:
    half = block.cell[1] / 2
    log = name == "resistivity"
    faces, values = [], []
    for line in lines or block.sheets:
        sheet = block.sheets[line]
        known = sheet.values[name].T
        some = _filled(np.log(known) if log else known)
        x = np.linspace(sheet.x[0], sheet.x[-1], _ALONG)
        depth = np.linspace(0, block.depth[-1] + half, _DOWN)
        path = np.column_stack(
            [np.interp(x, sheet.x, sheet.place[:, i]) for i in (0, 1)]
        )
        ground = np.interp(x, sheet.x, sheet.elevation)
        net = (block.depth, sheet.x), (depth[:, None], x[None])
        shown = _read(some, *net)
        # The limit of the measurements, without steps.
        inside = np.isfinite(known).astype(float)
        inside = ndimage.gaussian_filter(inside, 1, mode="nearest")
        parts = _split(
            [
                _triangles(_wall(path, ground, depth)),
                _triangles(shown[..., None])[..., 0],
                _triangles(_read(inside, *net)[..., None])[..., 0],
            ],
            2,
            0.5,
        )
        faces.append(parts[0])
        values.append(parts[1])
    faces, values = np.concatenate(faces), np.concatenate(values)
    return faces, values, np.ones(values.shape)


def _top(block: GroundBlock, hull: NDArray) -> tuple[NDArray, NDArray]:
    """Return the ground surface, and the distance to its limit."""
    low, high = hull.min(axis=0), hull.max(axis=0)
    x, y = (np.linspace(low[i], high[i], _ALONG) for i in (0, 1))
    place = np.stack(np.meshgrid(x, y), axis=-1)
    z = _ground(block, place)
    faces = _triangles(np.concatenate([place, z[..., None]], axis=-1))
    return faces, _within(faces[..., :2], hull)


def _solid(
    ax: Axes3D,
    block: GroundBlock,
    name: str,
    cut: bool,
    around: float,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the outside of the block, seen from the eye."""
    values = block.values[name]
    values = np.log(values) if name == "resistivity" else values
    values = np.stack([_filled(layer) for layer in _down(values)])
    axes = block.depth, block.northing, block.easting

    def read(place: NDArray) -> NDArray:
        depth = _ground(block, place) - place[..., 2]
        return _read(
            values, axes, (depth, place[..., 1], place[..., 0])
        )

    hull = _hull(block)
    corner_at = _corner(block, around)
    angle = np.radians(around)
    eye = np.array([np.cos(angle), np.sin(angle)])
    middle = (hull.min(axis=0) + hull.max(axis=0)) / 2
    side = np.where(eye >= 0, 1.0, -1.0)
    faces, inside = _top(block, hull)
    parts = [faces, inside]
    if cut:
        # Positive outside of the corner that is taken out.
        away = -corner_at(faces[..., :2])
        parts = _split([*parts, away], 2, 0)
    faces = _split(parts, 1, 0)[0]
    found = [(faces, 1.0)]
    deep = block.depth[-1] + block.cell[1] / 2
    depth = np.linspace(0, deep, _DOWN)
    step = np.max(np.ptp(hull, axis=0)) / _ALONG

    def stand(path: NDArray, light: float, corner: bool) -> None:
        path = _follow(path, step)
        ground = _ground(block, path)
        some = [_triangles(_wall(path, ground, depth))]
        if corner and cut:
            some.append(-corner_at(some[0][..., :2]))
            some = _split(some, 1, 0)
        if len(some[0]):
            found.append((some[0], light))
        keep = np.ones(len(path), dtype=bool)
        if corner and cut:
            keep = corner_at(path) <= 1e-6
        for down in (0, deep):
            z = np.where(keep, ground - down, np.nan)
            ax.plot(*path.T, z, color=_INK, linewidth=0.8, zorder=14)
        for i in (0, -1):
            if keep[i]:
                ax.plot(
                    *([v, v] for v in path[i]),
                    [ground[i], ground[i] - deep],
                    color=_INK,
                    linewidth=0.8,
                    zorder=14,
                )

    for start, end in zip(
        hull, np.roll(hull, -1, axis=0), strict=True
    ):
        out = np.array([end[1] - start[1], start[0] - end[0]])
        if out @ eye > 0:
            stand(np.array([start, end]), 0.95, True)
    if cut:
        for axis in (0, 1):
            # From the middle of the block to its outline.
            way = np.zeros(2)
            way[axis] = side[axis]
            reach = np.max(np.ptp(hull, axis=0))
            some = middle + np.linspace(0, reach, 2000)[:, None] * way
            last = some[_within(some, hull) >= 0][-1]
            stand(np.array([middle, last]), (0.9, 0.97)[axis], False)
    faces = np.concatenate([f for f, _ in found])
    light = np.concatenate([np.full((len(f), 3), v) for f, v in found])
    return faces, read(faces), light


def _down(values: NDArray) -> NDArray:
    """Copy the last known layer to those that have no value."""
    out = values.copy()
    for k in range(1, len(out)):
        if not np.isfinite(out[k]).any():
            out[k] = out[k - 1]
    return out


def _refine(
    block: GroundBlock, chance: NDArray, found: TargetBodies
) -> tuple[list[NDArray], NDArray, NDArray]:
    """Return a finer grid of the chance, with clean limits."""
    side, height = block.cell
    hull = _hull(block)
    low, high = hull.min(axis=0), hull.max(axis=0)
    long = np.max(high - low)
    x, y = (
        np.linspace(
            low[i], high[i], int(_FINE * (high[i] - low[i]) / long) + 2
        )
        for i in (0, 1)
    )
    deep = block.depth[-1] + height / 2
    depth = np.linspace(0, deep, 3 * len(block.depth) + 1)
    # The outside of the lines has the values of their limit.
    known = np.where(np.isfinite(block.distance), chance, np.nan)
    known = np.stack([_filled(layer) for layer in known])
    known = ndimage.gaussian_filter(known, 0.7, mode="nearest")
    axes = block.depth, block.northing, block.easting
    k, i, j = np.meshgrid(depth, y, x, indexing="ij")
    fine = _read(known, axes, (k, i, j))
    # The chance goes to 0 in one cell at the limits.
    inside = _within(np.stack([j[0], i[0]], axis=-1), hull) / side
    fine = np.minimum(fine, found.min_chance + inside)
    if found.depth is not None:
        for limit, sign in zip(found.depth, (1, -1), strict=True):
            if limit is not None and 0 < limit < deep:
                edge = sign * (depth - limit) / height
                fine = np.minimum(
                    fine, found.min_chance + edge[:, None, None]
                )
    place = np.stack([j[0], i[0]], axis=-1)
    return [depth, y, x], fine, _ground(block, place)


def _grow(inside: NDArray) -> NDArray:
    return ndimage.binary_dilation(inside, np.ones((3, 3, 3)))


def _surface(
    axes: list[NDArray], values: NDArray, ground: NDArray, level: float
) -> NDArray:
    """Return triangles around the cells over a level.

    Each cube between eight centers is cut in six tetrahedra. The
    surface crosses a tetrahedron as one triangle or two.
    """
    field = np.pad(values, 1)
    # The surface closes at the limits, not one cell after them.
    depth, y, x = (_pad(axis) for axis in axes)
    ground = np.pad(ground, 1, mode="edge")
    shape = np.array(field.shape) - 1
    start = np.stack(
        np.meshgrid(*map(np.arange, shape), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    every = start[:, None] + _CORNERS
    known = field[tuple(np.moveaxis(every, -1, 0))]
    crossed = (known.min(axis=1) < level) & (
        known.max(axis=1) >= level
    )
    every, known = every[crossed], known[crossed]
    k, i, j = np.moveaxis(every, -1, 0)
    place = np.stack([x[j], y[i], ground[i, j] - depth[k]], axis=-1)
    out = []
    for four in _TETRAHEDRA:
        p, v = place[:, four], known[:, four]
        order = np.argsort(-v, axis=1)
        v = np.take_along_axis(v, order, axis=1)
        p = np.take_along_axis(p, order[..., None], axis=1)
        above = (v >= level).sum(axis=1)

        def cross(rows: NDArray, a: int, b: int, p=p, v=v) -> NDArray:
            part = (v[rows, a] - level) / (v[rows, a] - v[rows, b])
            return p[rows, a] + part[:, None] * (
                p[rows, b] - p[rows, a]
            )

        for count, triangles in (
            (1, [((0, 1), (0, 2), (0, 3))]),
            (3, [((0, 3), (1, 3), (2, 3))]),
            (
                2,
                [
                    ((0, 2), (0, 3), (1, 3)),
                    ((0, 2), (1, 3), (1, 2)),
                ],
            ),
        ):
            rows = np.flatnonzero(above == count)
            for three in triangles:
                out.append(
                    np.stack(
                        [cross(rows, a, b) for a, b in three], axis=1
                    )
                )
    return np.vstack(out)


def _pad(axis: NDArray) -> NDArray:
    gap = 1e-3 * np.ptp(axis)
    return np.concatenate([[axis[0] - gap], axis, [axis[-1] + gap]])


def _shade(faces: NDArray, color: NDArray, scale: float) -> NDArray:
    """Light the triangles, so that the shape can be read."""
    seen = faces * np.array([1, 1, scale])
    across = np.cross(seen[:, 1] - seen[:, 0], seen[:, 2] - seen[:, 0])
    size = np.linalg.norm(across, axis=1)
    across /= np.where(size > 0, size, 1)[:, None]
    # The side of a triangle is not known, but the light is above.
    light = np.abs(across @ _LIGHT)
    light = 0.35 + 0.65 * light
    return np.column_stack(
        [
            np.clip(light[:, None] * color + 0.08, 0, 1),
            np.ones(len(faces)),
        ]
    )
