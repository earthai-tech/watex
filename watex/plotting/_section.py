from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib import patches
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.path import Path
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy.spatial import ConvexHull

from ..api.typing import ArrayLike, NDArray
from ._style import SECTION, new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "draw_scale",
    "plot_section",
    "section_colors",
    "section_levels",
]

_INK = "#222222"


def section_levels(values: ArrayLike, *, log: bool = True) -> NDArray:
    """Return the 16 limits between the 17 colors of a section.

    A few extreme values do not change them: the limits are between
    the lowest and the highest 2 percent.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if log:
        values = np.log(values[values > 0])
    low, high = np.percentile(values, [2, 98])
    # A uniform ground still needs limits in order.
    if high - low < 0.05:
        low, high = low - 0.025, high + 0.025
    limits = np.linspace(low, high, len(SECTION) - 1)
    return np.exp(limits) if log else limits


def section_colors(
    levels: ArrayLike,
) -> tuple[ListedColormap, BoundaryNorm]:
    """Return the colors, one more than the limits between them."""
    levels = np.asarray(levels, dtype=float)
    count = len(levels) + 1
    pick = np.linspace(0, len(SECTION) - 1, count).round().astype(int)
    colors = ListedColormap([SECTION[i] for i in pick])
    colors = colors.with_extremes(under=SECTION[0], over=SECTION[-1])
    ends = np.concatenate([[-np.inf], levels, [np.inf]])
    return colors, BoundaryNorm(ends, count)


def draw_scale(ax: Axes, levels: ArrayLike, label: str) -> None:
    """Draw the colors as separate boxes under a section."""
    levels = np.asarray(levels, dtype=float)
    colors, _ = section_colors(levels)
    count = len(levels) + 1
    fig = ax.figure
    height = fig.get_size_inches()[1] * ax.get_position().height
    box = ax.inset_axes([0, -0.62 / height, 0.62, 0.15 / height])
    for i in range(count):
        box.add_patch(
            patches.Rectangle(
                (i + 0.08, 0),
                0.84,
                1,
                facecolor=colors(i),
                edgecolor=_INK,
                linewidth=0.5,
            )
        )
    box.set_xlim(0, count)
    box.set_ylim(0, 1)
    shown = np.arange(0, len(levels), 2 if len(levels) > 9 else 1)
    box.set_xticks(shown + 1, [_short(levels[i]) for i in shown])
    box.set_yticks([])
    box.tick_params(length=0, pad=2, labelsize="small")
    box.spines[:].set_visible(False)
    box.set_xlabel(label, fontsize="small", labelpad=2)


def _short(value: float) -> str:
    """Write a number with three digits, without a power of ten."""
    if value == 0:
        return "0"
    digits = max(0, 2 - int(np.floor(np.log10(abs(value)))))
    return f"{value:.{min(digits, 3)}f}"


def plot_section(
    ax: Axes | None,
    x: NDArray,
    depth: NDArray,
    values: NDArray,
    levels: ArrayLike,
    *,
    label: str,
    title: str,
    electrodes: NDArray,
    zone: tuple[NDArray, NDArray] | None = None,
    ground: tuple[NDArray, NDArray] | None = None,
    depth_name: str = "Depth (m)",
    note: str = "",
    points: bool = False,
    scale: bool = True,
) -> Axes:
    """Draw values at points of a section as colored zones.

    Parameters
    ----------
    ax : matplotlib Axes or None
        Axes to draw on.
    x, depth, values : ndarray
        The points. Depth is under the ground surface.
    levels : array-like
        Limits between the colors.
    label, title, depth_name, note : str
        Texts. The note is under the section, on the right.
    electrodes : ndarray
        Their positions on the line.
    zone : tuple of ndarray, optional
        ``x`` and depth of the measurements. Nothing is drawn outside
        of the zone that they cover.
    ground : tuple of ndarray, optional
        ``x`` and elevation of the surface, if it is not flat.
    points : bool, default=False
        Draw the points only.
    scale : bool, default=True
        Draw the scale of colors.
    """
    ax = new_axes(ax, (10, 3.4))
    levels = np.asarray(levels, dtype=float)
    colors, norm = section_colors(levels)
    if ground is None:
        height = np.zeros_like
    else:

        def height(place: ArrayLike) -> NDArray:
            return np.interp(place, *ground)

    if points:
        ax.scatter(x, -depth, c=values, cmap=colors, norm=norm, s=12)
        outline = _outline(x, depth)
        bottom = depth.max()
    else:
        outline = _outline(*(zone or (x, depth)))
        bottom = outline[:, 1].max()
        _contours(ax, x, depth, values, levels, outline, height)
    left, right = electrodes.min(), electrodes.max()
    side = 0.02 * (right - left)
    ax.set_xlim(left - side, right + side)
    line = np.linspace(left, right, 400)
    ax.plot(line, height(line), color=_INK, linewidth=1, zorder=4)
    ax.plot(
        electrodes,
        height(electrodes),
        linestyle="none",
        marker="|" if ground is not None else 3,
        color=_INK,
        markersize=5,
        zorder=5,
        clip_on=False,
    )
    if ground is None:
        ax.set_ylim(-1.04 * bottom, 0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.spines[["bottom", "right"]].set_visible(False)
        ax.set_ylabel(depth_name)
    else:
        lowest = (height(outline[:, 0]) - outline[:, 1]).min()
        highest = height(line).max()
        room = highest - lowest
        ax.set_ylim(lowest - 0.05 * room, highest + 0.12 * room)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("Elevation (m)")
    ax.set_xlabel("Distance (m)", fontsize="small", labelpad=3)
    ax.tick_params(labelsize="small")
    ax.set_title(title, loc="left", fontsize="medium", pad=6)
    under = -0.36 if ground is None else -0.62
    tall = ax.figure.get_size_inches()[1] * ax.get_position().height
    if note:
        ax.text(
            1,
            under / tall,
            note,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize="small",
        )
    if scale:
        draw_scale(ax, levels, label)
    return ax


def _outline(x: NDArray, depth: NDArray) -> NDArray:
    """Return the limits of the zone that measurements cover."""
    top = np.array([[x.min(), 0.0], [x.max(), 0.0]])
    place = np.vstack([top, np.column_stack([x, depth])])
    return place[ConvexHull(place).vertices]


def _contours(ax, x, depth, values, levels, outline, height) -> None:
    """Draw smooth zones of one color, cut to the outline."""
    log = np.all(levels > 0) and np.all(values > 0)
    shown = np.log(values) if log else values
    limits = np.log(levels) if log else levels
    # Rows are far closer than columns, so stretch them for the
    # triangles to be regular.
    stretch = np.ptp(x) / max(np.ptp(depth), 1e-9) / 3
    mesh = Triangulation(x, depth * stretch)
    find = LinearTriInterpolator(mesh, shown)
    across = np.linspace(outline[:, 0].min(), outline[:, 0].max(), 500)
    down = np.linspace(0, outline[:, 1].max(), 160)
    grid_x, grid_depth = np.meshgrid(across, down)
    grid = find(
        np.clip(grid_x, x.min(), x.max()),
        np.clip(grid_depth, depth.min(), depth.max()) * stretch,
    )
    grid = np.ma.filled(grid, np.nan)
    grid = _extend(grid)
    colors, _ = section_colors(levels)
    ends = np.concatenate(
        [
            [min(np.nanmin(grid), limits[0]) - 1],
            limits,
            [max(np.nanmax(grid), limits[-1]) + 1],
        ]
    )
    drawn = ax.contourf(
        grid_x,
        height(grid_x) - grid_depth,
        grid,
        levels=ends,
        colors=[colors(i) for i in range(len(levels) + 1)],
    )
    # Follow the surface between the corners of the outline.
    closed = np.vstack([outline, outline[:1]])
    part = np.linspace(0, 1, 60, endpoint=False)[:, None]
    dense = np.concatenate(
        [
            a + part * (b - a)
            for a, b in zip(closed[:-1], closed[1:], strict=True)
        ]
    )
    edge = np.column_stack(
        [dense[:, 0], height(dense[:, 0]) - dense[:, 1]]
    )
    drawn.set_clip_path(Path(edge, closed=False), ax.transData)


def _extend(grid: NDArray) -> NDArray:
    """Fill the sides with the nearest value of the same depth."""
    columns = np.arange(grid.shape[1])
    for row in grid:
        known = np.isfinite(row)
        if known.any():
            row[~known] = np.interp(
                columns[~known], columns[known], row[known]
            )
    known = np.isfinite(grid).any(axis=1)
    rows = np.arange(len(grid))
    near = np.abs(rows[:, None] - rows[known]).argmin(axis=1)
    return grid[known][near]
