"""Drawings in three dimensions, with matplotlib only."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import binary_dilation

from ..api.typing import ArrayLike, NDArray
from ..plotting import section_colors, section_levels
from ._block import UNITS, GroundBlock, corners, edges

if TYPE_CHECKING:
    from mpl_toolkits.mplot3d import Axes3D

    from ._bodies import TargetBodies

_INK = "#222222"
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
        figure = plt.figure(figsize=(9.5, 6.4))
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
    """Draw the volume or the fence."""
    ax = _new(ax, view)
    if levels is None:
        shown = [s.values[name].ravel() for s in block.sheets.values()]
        levels = section_levels(
            np.concatenate(shown), log=name == "resistivity"
        )
    tint, norm = section_colors(levels)
    if kind == "fence":
        faces, values = _fence(block, name, lines)
        paint = tint(norm(values))
    else:
        solid = np.isfinite(block.values[name])
        if cut:
            solid = solid & ~_front(block, view[1])
        faces, values, turned = _skin(block, block.values[name], solid)
        paint = tint(norm(values))
        # The three directions of the faces have their own light.
        paint[:, :3] *= np.array([1.0, 0.86, 0.94])[turned][:, None]
    ax.add_collection3d(
        Poly3DCollection(
            faces, facecolors=paint, edgecolors=paint, linewidths=0.5
        )
    )
    _draw_lines(ax, block)
    _finish(ax, block, height)
    ends = np.asarray(levels, dtype=float)
    shown = ends[:: 2 if len(ends) > 9 else 1]
    # A scale needs limits that end: the outer colors are arrows.
    inner = mcolors.ListedColormap(tint.colors[1:-1]).with_extremes(
        under=tint.colors[0], over=tint.colors[-1]
    )
    limits = mcolors.BoundaryNorm(ends, len(ends) - 1)
    bar = ax.figure.colorbar(
        ScalarMappable(limits, inner),
        ax=ax,
        shrink=0.55,
        pad=0.17,
        extend="both",
        ticks=shown,
        spacing="uniform",
        label=UNITS[name],
    )
    bar.ax.set_yticklabels([_number(v) for v in shown])
    return ax


def _number(value: float) -> str:
    """Write three digits, and never a power of ten."""
    return f"{float(f'{value:.3g}'):,.10g}"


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
            block, np.where(near, shape, 0), found.min_chance
        )
        color = np.array(
            mcolors.to_rgb(_BODIES[(i - 1) % len(_BODIES)])
        )
        faces.append(some)
        paint.append(_shade(some, color, scale))
        ax.plot([], [], "s", color=color, label=_title(found, i))
    if faces and sum(map(len, faces)):
        paint = np.vstack(paint)
        ax.add_collection3d(
            Poly3DCollection(
                np.vstack(faces),
                facecolors=paint,
                edgecolors=paint,
                linewidths=0.5,
            )
        )
    _draw_ground(ax, block, alpha=0.18)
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
    side = block.cell[0]
    x, y = edges(block.easting, side), edges(block.northing, side)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(low, high))
    ax.set_box_aspect(
        (np.ptp(x), np.ptp(y), scale * (high - low)), zoom=1.0
    )
    ax.set_xlabel("Easting (m)", labelpad=8)
    ax.set_ylabel("Northing (m)", labelpad=8)
    times = "" if scale == 1 else f", {scale:g} times higher"
    ax.set_zlabel(f"Elevation (m){times}", labelpad=4)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize="small")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.set_major_locator(plt.MaxNLocator(5))
        axis._axinfo["grid"].update(color="#dddddd", linewidth=0.6)


def _draw_ground(ax: Axes3D, block: GroundBlock, alpha: float) -> None:
    side = block.cell[0]
    x, y = edges(block.easting, side), edges(block.northing, side)
    z = corners(block.elevation)
    row, column = np.nonzero(np.isfinite(block.distance))
    faces = _quads(
        [
            (x[column + b], y[row + a], z[row + a, column + b])
            for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))
        ]
    )
    ax.add_collection3d(
        Poly3DCollection(
            faces, facecolors="#8d7b5f", edgecolors="none", alpha=alpha
        )
    )


def _draw_lines(ax: Axes3D, block: GroundBlock) -> None:
    lift = 0.01 * np.ptp(_bottom_top(block))
    for name, sheet in block.sheets.items():
        x, y = sheet.place.T
        z = sheet.elevation + lift
        ax.plot(x, y, z, color=_INK, linewidth=1.3, zorder=15)
        ax.text(
            *(x[0], y[0], z[0] + 4 * lift),
            name,
            fontsize="small",
            weight="bold",
            zorder=25,
        )
    for name, (place, _) in block.soundings.items():
        row = np.argmin(np.abs(block.northing - place[1]))
        column = np.argmin(np.abs(block.easting - place[0]))
        z = block.elevation[row, column] + lift
        ax.plot(*place, z, "^", color="white", mec=_INK, zorder=16)
        ax.text(
            *(*place, z + 4 * lift), name, fontsize="small", zorder=25
        )


def _quads(points: list[tuple[NDArray, NDArray, NDArray]]) -> NDArray:
    return np.stack([np.stack(p, axis=-1) for p in points], axis=1)


def _between(values: NDArray) -> NDArray:
    """Return the ends, and the middles between the values."""
    return np.concatenate(
        [values[:1], (values[1:] + values[:-1]) / 2, values[-1:]]
    )


def _fence(
    block: GroundBlock, name: str, lines: Sequence[str] | None
) -> tuple[NDArray, NDArray]:
    half = block.cell[1] / 2
    faces, values = [], []
    for line in lines or block.sheets:
        sheet = block.sheets[line]
        # Each value goes half of the way to its neighbours.
        x, y = _between(sheet.place[:, 0]), _between(sheet.place[:, 1])
        z = _between(sheet.elevation)
        i, k = np.nonzero(np.isfinite(sheet.values[name]))
        top, bottom = block.depth[k] - half, block.depth[k] + half
        faces.append(
            _quads(
                [
                    (x[i], y[i], z[i] - top),
                    (x[i + 1], y[i + 1], z[i + 1] - top),
                    (x[i + 1], y[i + 1], z[i + 1] - bottom),
                    (x[i], y[i], z[i] - bottom),
                ]
            )
        )
        values.append(sheet.values[name][i, k])
    return np.vstack(faces), np.concatenate(values)


def _front(block: GroundBlock, around: float) -> NDArray:
    """Say which cells are in the corner nearest to the eye."""
    angle = np.radians(around)
    out = np.ones(block.shape, dtype=bool)
    for axis, places, side in (
        (2, block.easting, np.cos(angle)),
        (1, block.northing, np.sin(angle)),
    ):
        middle = (places[0] + places[-1]) / 2
        near = places > middle if side > 0 else places < middle
        shape = [1, 1, 1]
        shape[axis] = -1
        out &= near.reshape(shape)
    return out


def _skin(
    block: GroundBlock, values: NDArray, solid: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the faces between the block and the air around it."""
    side, height = block.cell
    x, y = edges(block.easting, side), edges(block.northing, side)
    ground = corners(block.elevation)
    depth = np.append(0, block.depth + height / 2)
    padded = np.pad(solid, 1)
    faces, shown, turned = [], [], []
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        for end in (0, 1):
            step = 2 * end - 1
            beside = np.roll(padded, -step, axis=axis)[
                1:-1, 1:-1, 1:-1
            ]
            cells = np.array(np.nonzero(solid & ~beside))
            quad = []
            for a, b in ((0, 0), (0, 1), (1, 1), (1, 0)):
                k, i, j = (
                    cells[n]
                    + (end if n == axis else (a, b)[others.index(n)])
                    for n in range(3)
                )
                quad.append((x[j], y[i], ground[i, j] - depth[k]))
            faces.append(_quads(quad))
            shown.append(values[tuple(cells)])
            turned.append(np.full(cells.shape[1], axis))
    return (
        np.vstack(faces),
        np.concatenate(shown),
        np.concatenate(turned),
    )


def _grow(inside: NDArray) -> NDArray:
    return binary_dilation(inside, np.ones((3, 3, 3)))


def _surface(
    block: GroundBlock, values: NDArray, level: float
) -> NDArray:
    """Return triangles around the cells over a level.

    Each cube between eight centers is cut in six tetrahedra. The
    surface crosses a tetrahedron as one triangle or two.
    """
    field = np.pad(values, 1)
    side, height = block.cell
    # The outer cells end at the limit of the block.
    x = _pad(block.easting, side / 2)
    y = _pad(block.northing, side / 2)
    depth = _pad(block.depth, height / 2)
    ground = np.pad(block.elevation, 1, mode="edge")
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


def _pad(centers: NDArray, half: float) -> NDArray:
    return np.concatenate(
        [[centers[0] - half], centers, [centers[-1] + half]]
    )


def _shade(faces: NDArray, color: NDArray, scale: float) -> NDArray:
    """Light the triangles, so that the shape can be read."""
    seen = faces * np.array([1, 1, scale])
    across = np.cross(seen[:, 1] - seen[:, 0], seen[:, 2] - seen[:, 0])
    size = np.linalg.norm(across, axis=1)
    across /= np.where(size > 0, size, 1)[:, None]
    # The side of a triangle is not known, but the light is above.
    light = np.abs(across @ _LIGHT)
    light = 0.5 + 0.5 * light
    return np.column_stack(
        [
            np.clip(light[:, None] * color + 0.08, 0, 1),
            np.ones(len(faces)),
        ]
    )
