"""A quarry in three dimensions: its rock, and its pit."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib import colors as mcolors
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter

from ..api.typing import NDArray
from ._draw import _add, _draw_lines, _finish, _new, _shade

if TYPE_CHECKING:
    import pandas as pd
    from mpl_toolkits.mplot3d import Axes3D

    from ._quarry import QuarryEstimate

_GROUND, _SOIL, _ROCK = "#9fb07c", "#d9a866", "#7f8896"
_DRILLED, _PLANNED = "#15458f", "#c92a2a"
# Points of the drawing along the longer side.
_FINE = 90


def draw_quarry(
    quarry: QuarryEstimate,
    ax: Axes3D | None,
    kind: str,
    surface: str,
    holes: pd.DataFrame | None,
    height: float | None,
    view: tuple[float, float],
) -> Axes3D:
    """Draw the rock under a clear ground, or the pit dug in it."""
    ax = _new(ax, view)
    # The ground is drawn first, and the boreholes last.
    ax.computed_zorder = False
    block = quarry.block_
    x, y, known, (ground, top, pit) = _refine(
        quarry, quarry._find_top(surface)
    )
    deep = max(float(np.nanmax(quarry.pit_)), block.cell[1])
    if holes is not None and len(holes):
        deep = max(deep, float(holes["length"].max()))
    low = float(ground[known].min()) - 1.15 * deep
    if height is None:
        tall = float(ground[known].max()) - low
        wide = max(np.ptp(x), np.ptp(y))
        height = float(np.clip(round(0.3 * wide / tall), 1, 10))
    paint = _colors(kind)
    if kind == "rock":
        rock = known & (pit > top)
        sheets = [(ground, known, paint["Ground"], 0.22)]
        if rock.any():
            # Beside the rock, both sides meet in one point.
            near = distance_transform_edt(
                ~rock, return_distances=False, return_indices=True
            )
            under = ground - pit[tuple(near)]
            over = np.where(rock, ground - top, under)
            close = _touch(rock)
            sheets += [
                (over, close, paint["Good rock in the pit"], 1.0),
                (under, close, paint["Good rock in the pit"], 1.0),
            ]
    else:
        color = np.where(
            (pit > top)[..., None],
            paint["Good rock"],
            np.where(
                (pit > 0.02 * deep)[..., None],
                paint["Cover"],
                paint["Ground"],
            ),
        )
        sheets = [(ground - pit, known, color, 1.0)]
    solid = []
    for level, some, color, alpha in sheets:
        faces, tint = _sheet(x, y, level, some, color, height)
        tint[:, 3] = alpha
        if alpha < 1:
            _add(ax, faces, tint)
        else:
            solid.append((faces, tint))
    if solid:
        _add(
            ax, *(np.vstack(part) for part in zip(*solid, strict=True))
        )
    for name, color in paint.items():
        ax.plot([], [], "s", color=color, label=name)
    _draw_lines(ax, block)
    ax.plot([], [], color="#222222", lw=1.3, label="Lines")
    _draw_holes(ax, quarry, holes)
    alone = len(ax.figure.axes) == 1
    # Alone, the axes are larger than the figure.
    place = (
        {
            "loc": "upper left",
            "bbox_to_anchor": (0.01, 0.99),
            "bbox_transform": ax.figure.transFigure,
        }
        if alone
        else {
            "loc": "upper center",
            "bbox_to_anchor": (0.5, 0.02),
            "ncols": 3,
        }
    )
    ax.legend(frameon=False, fontsize="small", **place)
    _finish(ax, block, height, low)
    return ax


def _colors(kind: str) -> dict[str, NDArray]:
    names = (
        {"Ground": _GROUND, "Good rock in the pit": _ROCK}
        if kind == "rock"
        else {"Ground": _GROUND, "Cover": _SOIL, "Good rock": _ROCK}
    )
    return {n: np.array(mcolors.to_rgb(c)) for n, c in names.items()}


def _touch(inside: NDArray) -> NDArray:
    """Add the points beside the zone, to close its sides."""
    return distance_transform_edt(~inside) < 1.5


def _refine(
    quarry: QuarryEstimate, top: NDArray
) -> tuple[NDArray, NDArray, NDArray, tuple[NDArray, ...]]:
    """Return the maps on a finer grid, for smooth sides."""
    block = quarry.block_
    axes = block.northing, block.easting
    known = np.isfinite(quarry.pit_)
    step = max(np.ptp(axes[0]), np.ptp(axes[1])) / _FINE
    step = min(step, block.cell[0])
    y, x = (
        np.linspace(a[0], a[-1], max(round(np.ptp(a) / step) + 1, 2))
        for a in axes
    )
    place = np.stack(np.meshgrid(y, x, indexing="ij"), axis=-1)
    near = distance_transform_edt(
        ~known, return_distances=False, return_indices=True
    )
    maps = tuple(
        RegularGridInterpolator(axes, values[tuple(near)])(place)
        for values in (block.elevation, top, quarry.pit_)
    )
    # The steps of the cells are not steps of the ground.
    blur = 0.8 * block.cell[0] / step
    maps = *maps[:2], gaussian_filter(maps[2], blur, mode="nearest")
    inside = RegularGridInterpolator(axes, known.astype(float))(place)
    return x, y, inside > 0.5, maps


def _sheet(
    x: NDArray,
    y: NDArray,
    level: NDArray,
    some: NDArray,
    color: NDArray,
    height: float,
) -> tuple[NDArray, NDArray]:
    """Return the triangles of a surface, and their colors."""
    points = np.stack([*np.meshgrid(x, y), level], axis=-1)
    corners = [
        *(points[:-1, :-1], points[:-1, 1:]),
        *(points[1:, 1:], points[1:, :-1]),
    ]
    whole = some[:-1, :-1] & some[:-1, 1:]
    whole &= some[1:, 1:] & some[1:, :-1]
    a, b, c, d = (corner[whole] for corner in corners)
    faces = np.concatenate(
        [np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)]
    )
    if color.ndim == 3:
        color = np.concatenate([color[:-1, :-1][whole]] * 2)
    return faces, _shade(faces, color, height)


def _draw_holes(
    ax: Axes3D, quarry: QuarryEstimate, holes: pd.DataFrame | None
) -> None:
    """Draw the boreholes, with a larger line in the rock."""
    block = quarry.block_
    rows = []
    drilled = quarry._site.holes
    if drilled is not None:
        place = quarry._site.place[drilled.column]
        end = np.where(
            np.isfinite(drilled.bottom),
            drilled.bottom,
            np.maximum(quarry.floor, drilled.top),
        )
        rows += [
            (*p, t, e, _DRILLED, "Boreholes")
            for p, t, e in zip(place, drilled.top, end, strict=True)
        ]
    if holes is not None:
        rows += [
            (h.easting, h.northing, np.nan, h.length)
            + (_PLANNED, "Boreholes to drill")
            for h in holes.itertuples()
        ]
    named = set()
    for x, y, top, end, color, name in rows:
        i = int(np.argmin(np.abs(block.northing - y)))
        j = int(np.argmin(np.abs(block.easting - x)))
        ground = block.elevation[i, j]
        style = {"color": color, "zorder": 20}
        ax.plot(
            *([x, x], [y, y], [ground, ground - end]),
            linewidth=1.6,
            label=None if name in named else name,
            **style,
        )
        named.add(name)
        ax.plot([x], [y], [ground], "o", markersize=5, **style)
        if np.isfinite(top) and end > top:
            ax.plot(
                *([x, x], [y, y], [ground - top, ground - end]),
                linewidth=4,
                **style,
            )
