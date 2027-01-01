from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib import colormaps, patches
from matplotlib.colors import BoundaryNorm, Colormap, ListedColormap
from matplotlib.legend import Legend
from matplotlib.path import Path
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from matplotlib.transforms import (
    ScaledTranslation,
    blended_transform_factory,
)
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull

from ..api._look import read_dots
from ..api.options import get_options
from ..api.typing import ArrayLike, NDArray, Stations
from ..exceptions import ValidationError
from ._dots import draw_dots
from ._fine import close_gaps, fine_ground, fine_section
from ._frame import apply_look
from ._style import SECTION, new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.transforms import Transform

__all__ = [
    "above_ground",
    "draw_contours",
    "draw_scale",
    "plot_section",
    "section_colors",
    "section_levels",
    "station_names",
]

_INK = "#222222"
_WATER = "#cfe3f2"
# Distances on the ground surface: more than on a usual axis.
_ON_GROUND = MaxNLocator(18, steps=[1, 2, 5, 10])
# Coverage (decades) under which a section is as pale as possible, and
# above which it is not pale.
_PALE = -2.6, -1.5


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
    levels: ArrayLike, palette: Colormap | None = None
) -> tuple[ListedColormap, BoundaryNorm]:
    """Return the colors, one more than the limits between them.

    ``palette`` replaces the option ``section_colors``.
    """
    levels = np.asarray(levels, dtype=float)
    count = len(levels) + 1
    shown = (
        _named_colors(count)
        if palette is None
        else [tuple(c) for c in palette(np.linspace(0, 1, count))]
    )
    colors = ListedColormap(shown)
    colors = colors.with_extremes(under=shown[0], over=shown[-1])
    ends = np.concatenate([[-np.inf], levels, [np.inf]])
    return colors, BoundaryNorm(ends, count)


def _named_colors(count: int) -> list[Any]:
    """Return colors of the option ``section_colors``, low to high."""
    name = get_options()["section_colors"]
    place = np.linspace(0, 1, count)
    if name == "res2dinv":
        pick = (place * (len(SECTION) - 1)).round().astype(int)
        return [SECTION[i] for i in pick]
    if name not in colormaps:
        raise ValidationError(
            f"Matplotlib has no colormap {name!r}. The option "
            "`section_colors` can be 'res2dinv', 'jet' or 'jet_r', "
            "for example."
        )
    return [tuple(color) for color in colormaps[name](place)]


def draw_scale(
    ax: Axes,
    levels: ArrayLike,
    label: str,
    *,
    up: float = 0.0,
    row: float = 1.0,
    palette: Colormap | None = None,
) -> None:
    """Draw the colors as separate boxes under a section.

    ``up`` moves them closer to the section, in inches. ``row`` is the
    width of all the sections that they are for, over that of ``ax``.
    """
    levels = np.asarray(levels, dtype=float)
    colors, _ = section_colors(levels, palette)
    count = len(levels) + 1
    inches = _width(ax)
    # A long row does not need boxes that are too large.
    wide = max(0.62, min(0.62 * row, 6.0 / inches))
    place = [0, up - 0.72, wide, 0.15]
    box = ax.inset_axes(place, transform=_under(ax))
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
    # Numbers that touch can not be read.
    step = int(np.ceil(0.36 * count / (wide * inches)))
    step = max(step, 2 if len(levels) > 9 else 1)
    shown = np.arange(0, len(levels), step)
    box.set_xticks(shown + 1, [_short(levels[i]) for i in shown])
    box.set_yticks([])
    box.tick_params(length=0, pad=2, labelsize="small")
    box.spines[:].set_visible(False)
    box.set_xlabel(label, fontsize="small", labelpad=2)


def _draw_classes(
    ax: Axes, classes: Sequence[tuple[str, str]], up: float
) -> None:
    """Draw the color and the name of each kind under a section."""
    boxes = [
        patches.Patch(facecolor=color, edgecolor=_INK, lw=0.5)
        for _, color in classes
    ]
    names = ax.add_artist(
        Legend(
            ax,
            boxes,
            [name for name, _ in classes],
            loc="upper left",
            bbox_to_anchor=(0, up - 0.5),
            bbox_transform=_under(ax),
            ncols=len(boxes),
            frameon=False,
            fontsize="small",
            borderaxespad=0,
            borderpad=0,
        )
    )
    # It is outside of the axes, and a saved figure must keep it.
    names.set_clip_on(False)


def _width(ax: Axes) -> float:
    """Return the width of the axes, in inches."""
    return ax.get_position().width * ax.figure.get_figwidth()


def _under(ax: Axes) -> Transform:
    """Return places in the width of the axes, and inches from them.

    The axes can change their height later, when the figure makes room
    for its texts.
    """
    down = ax.figure.dpi_scale_trans + ScaledTranslation(
        0, 0, ax.transAxes
    )
    return blended_transform_factory(ax.transAxes, down)


def above_ground(ax: Axes) -> Transform:
    """Return the place of the line of distances.

    It is over the ground, by the option ``ruler_gap``. The space is
    in points, so it stays the same when the scale changes.
    """
    gap = get_options()["ruler_gap"] / 72
    return ax.transData + ScaledTranslation(
        0, gap, ax.figure.dpi_scale_trans
    )


def _short(value: float) -> str:
    """Write a number with three digits, or as 1.2e-5 if small."""
    if value == 0:
        return "0"
    if abs(value) < 1e-3:
        return f"{value:.1e}".replace("e-0", "e-")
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
    water: Callable[[NDArray, NDArray], NDArray] | None = None,
    depth_name: str = "Depth (m)",
    note: str = "",
    points: bool = False,
    scale: bool = True,
    stations: Stations = False,
    grid: tuple[NDArray, NDArray] | None = None,
    seen: NDArray | None = None,
    window: tuple[float, float, float] | None = None,
    row: float = 1.0,
    tight: bool = False,
    classes: Sequence[tuple[str, str]] = (),
    palette: Colormap | None = None,
    measured: tuple[NDArray, NDArray] | None = None,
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
    water : callable, optional
        Gives the depth of the water at distances and elevations of
        the surface, to draw it over the section.
    points : bool, default=False
        Draw the points only.
    scale : bool, default=True
        Draw the scale of colors.
    stations : bool, sequence or mapping, default=False
        Names to write on the ground surface, as in
        :func:`station_names`. Without them, a surface with hills
        gets the distances.
    grid : tuple of ndarray, optional
        ``x`` and elevation of the corners of the blocks, to draw them
        with the option ``section_fill="blocks"``.
    seen : ndarray, optional
        Coverage of each point, for the option ``section_veil``.
    window : tuple of float, optional
        First and last distance to show, and the least height (m), so
        that several sections have the same scale.
    row : float, default=1
        Width of all the sections that share the scale of colors, over
        that of ``ax``.
    tight : bool, default=False
        Leave no room between the section and the colors.
    classes : sequence of (str, str), optional
        Name and color of each kind of ground, when the values are
        their numbers. The blocks are then drawn as they are: between
        two kinds, there is no middle.
    palette : Colormap, optional
        Colors of values that are not those of the ground. By default,
        the option ``section_colors``.
    measured : tuple of ndarray, optional
        ``x`` and pseudo-depth of the measurements, when the values
        are those of blocks, for the option ``section_dots``.
    """
    options = get_options()
    ax = new_axes(ax, (10, 3.4))
    pad = 6.0
    gap = options["ruler_gap"]
    ruler = above_ground(ax)
    names = station_names(stations, electrodes)
    levels = np.asarray(levels, dtype=float)
    colors, norm = section_colors(levels, palette)
    if classes:
        colors = ListedColormap([color for _, color in classes])
    if ground is None:
        height = np.zeros_like
    else:
        if options["fine_drawing"]:
            ground = fine_ground(ground, electrodes)

        def height(place: ArrayLike) -> NDArray:
            return np.interp(place, *ground)

    if points:
        ax.scatter(
            x,
            height(x) - depth,
            c=values,
            cmap=colors,
            norm=norm,
            s=12,
        )
        outline = _outline(*(zone or (x, depth)))
        bottom = outline[:, 1].max()
    else:
        outline = _outline(*(zone or (x, depth)))
        bottom = outline[:, 1].max()
        smooth = options["section_fill"] == "contours"
        if grid is None or (smooth and not classes):
            _contours(
                ax, x, depth, values, levels, outline, height, palette
            )
        else:
            shape = grid[0].shape[0] - 1, grid[0].shape[1] - 1
            drawn = ax.pcolormesh(
                *grid,
                np.reshape(values, shape),
                cmap=colors,
                norm=norm,
                edgecolor="face",
                linewidth=0.2,
            )
            _clip(drawn, _edge(outline, height), ax)
        if seen is not None and options["section_veil"]:
            _veil(ax, x, depth, seen, outline, height)
    dots = read_dots(options["section_dots"])
    if dots and not points:
        drawn = draw_dots(
            ax,
            dots,
            x,
            depth,
            height,
            outline,
            electrodes,
            measured,
            ground is not None,
        )
        _clip(drawn, _edge(outline, height), ax)
    left, right = electrodes.min(), electrodes.max()
    first, last, least = window or (left, right, 0.0)
    side = 0.02 * (last - first)
    ax.set_xlim(first - side, last + side)
    line = np.linspace(left, right, 400)
    surface = height(line)
    if water is not None:
        surface = surface + water(line, surface)
        ax.fill_between(
            line,
            height(line),
            surface,
            color=_WATER,
            linewidth=0,
            zorder=3,
            transform=ruler,
            clip_on=False,
            gid="water",
        )
    ax.plot(
        line,
        height(line),
        color=_INK,
        linewidth=1,
        zorder=4,
        transform=ruler,
        clip_on=False,
    )
    ax.plot(
        electrodes,
        height(electrodes),
        linestyle="none",
        marker="|" if ground is not None else 3,
        color=_INK,
        markersize=5,
        zorder=5,
        transform=ruler,
        clip_on=False,
    )
    # The distances are under the section if something else, hills or
    # names, is over it.
    over = ground is None and not names
    alone = (
        ground is not None
        and not names
        and options["section_distance"] == "top"
    )
    if ground is None:
        ax.set_ylim(-1.04 * max(bottom, least), 0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(depth_name)
        if over:
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position("top")
            ax.spines["bottom"].set_visible(False)
            ax.spines["top"].set_visible(True)
            ax.spines["top"].set_position(("outward", gap))
        else:
            pad += _write_on_ground(ax, names, height, inside=False)
    else:
        # Between two corners, a valley can be lower than both.
        lowest = _edge(outline, height)[:, 1].min()
        highest = surface.max()
        lowest = min(lowest, highest - least)
        ax.set_ylim(lowest - 0.05 * (highest - lowest), highest)
        if not names:
            marks = _ON_GROUND.tick_values(left, right)
            names = [
                (f"{mark:g}", mark)
                for mark in marks
                if left <= mark <= right
            ]
        _write_on_ground(ax, names, height, upright=bool(stations))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("Elevation (m)")
    ax.set_xlabel("Distance (m)", fontsize="small", labelpad=3)
    ax.tick_params(labelsize="small")
    if alone:
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        if scale:
            # Nothing else gives the unit of the distances.
            note = f"{note}\nDistances in metres".strip()
    if options["section_ticks"]:
        _add_small_ticks(ax)
    ax.set_title(title, loc="left", fontsize="medium", pad=pad)
    under = -0.36 if over or alone else -0.72
    # Beside the colors, there can be no room for the note.
    if note and (not scale or 0.38 * row * _width(ax) > 1.3):
        ax.text(
            row,
            under,
            note,
            transform=_under(ax),
            ha="right",
            va="top",
            fontsize="small",
        )
    if scale:
        up = 0.36 if alone or (tight and over) else 0.0
        if classes:
            _draw_classes(ax, classes, up)
        else:
            draw_scale(
                ax, levels, label, up=up, row=row, palette=palette
            )
    # The frame of a section is the ground itself.
    return apply_look(ax, frame=False, grid=False)


def _add_small_ticks(ax: Axes) -> None:
    """Add ticks without values to the elevations or the depths."""
    # Four or five parts, so that each has a round size: 5 m between
    # 260 and 280 m.
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(axis="y", which="major", length=6, width=1.2)
    ax.tick_params(axis="y", which="minor", length=3, width=0.8)
    ax.spines["left"].set_linewidth(1.2)


def station_names(
    stations: Stations, electrodes: NDArray
) -> list[tuple[str, float]]:
    """Return the name and the position of each station.

    ``True`` gives S1, S2 and so on, one for each electrode. A
    sequence has one name for each electrode. A mapping gives the
    position of each name, on an electrode or not.
    """
    if stations is None or stations is False:
        return []
    if stations is True:
        stations = [f"S{i + 1}" for i in range(len(electrodes))]
    if isinstance(stations, Mapping):
        low, high = electrodes.min(), electrodes.max()
        for name, x in stations.items():
            if not low <= x <= high:
                raise ValidationError(
                    f"Station {name!r} is at {x:g} m, but the line "
                    f"goes from {low:g} to {high:g} m."
                )
        return [(str(name), float(x)) for name, x in stations.items()]
    names = [stations] if isinstance(stations, str) else list(stations)
    if len(names) != len(electrodes):
        raise ValidationError(
            f"`stations` has {len(names)} names for "
            f"{len(electrodes)} electrodes. To name only some places, "
            "give their positions: {'BH1': 120}."
        )
    return [
        (str(name), float(x))
        for name, x in zip(names, electrodes, strict=True)
    ]


def _write_on_ground(
    ax: Axes,
    names: list[tuple[str, float]],
    height: Callable[[NDArray], NDArray],
    *,
    upright: bool = True,
    inside: bool = True,
) -> float:
    """Write names over the surface, and return their height (points).

    ``inside`` makes room for them in the axes.
    """
    size = 7.5
    lift = get_options()["ruler_gap"]
    longest = 0.62 * size * max(len(name) for name, _ in names)
    wide, tall = (size, longest) if upright else (longest, size)
    box = ax.get_position()
    inches = ax.figure.get_size_inches()
    left, right = ax.get_xlim()
    point = (right - left) / (72 * inches[0] * box.width)
    places = np.array([x for _, x in names])
    order = np.argsort(places)
    # Names that touch can not be read, so keep one of two, or three.
    gap = np.diff(places[order]).min(initial=np.inf)
    every = max(1, int(np.ceil((wide + 2) * point / gap - 1e-9)))
    around = np.linspace(-0.5, 0.5, 9) * wide * point
    top = []
    for i in order[::every]:
        name, x = names[i]
        # On a slope, the highest ground under the name counts.
        base = float(height(x + around).max())
        ax.annotate(
            name,
            (x, base),
            xytext=(0, 5 + lift),
            textcoords="offset points",
            ha="center",
            va="bottom",
            rotation=90 if upright else 0,
            fontsize=size,
            color=_INK,
            annotation_clip=False,
            zorder=6,
        )
        top.append(base)
    room = tall + 8 + lift
    if inside:
        low, high = ax.get_ylim()
        full = 72 * inches[1] * box.height
        part = min(room / full, 0.6)
        # The highest name must stay under the top of the axes.
        ax.set_ylim(low, low + (max(high, *top) - low) / (1 - part))
    return room


def draw_contours(
    ax: Axes,
    x: NDArray,
    depth: NDArray,
    values: NDArray,
    levels: Sequence[float],
    *,
    zone: tuple[NDArray, NDArray],
    ground: tuple[NDArray, NDArray] | None = None,
    electrodes: NDArray | None = None,
    **look: Any,
) -> None:
    """Draw lines of equal value on a section.

    ``zone``, ``ground`` and ``electrodes`` are those of
    :func:`plot_section`, and ``look`` goes to
    :meth:`matplotlib.axes.Axes.contour`.
    """
    outline = _outline(*zone)
    if ground is not None and get_options()["fine_drawing"]:
        ground = fine_ground(ground, electrodes)

    def height(place: ArrayLike) -> NDArray:
        if ground is None:
            return np.zeros_like(place)
        return np.interp(place, *ground)

    side, down, grid = _fine_grid(x, depth, values, outline)
    drawn = ax.contour(
        side, height(side) - down, grid, levels=list(levels), **look
    )
    _clip(drawn, _edge(outline, height), ax)


def _outline(x: NDArray, depth: NDArray) -> NDArray:
    """Return the limits of the zone that measurements cover."""
    top = np.array([[x.min(), 0.0], [x.max(), 0.0]])
    place = np.vstack([top, np.column_stack([x, depth])])
    return place[ConvexHull(place).vertices]


def _interpolate(x, y, values):
    """Return a function that gives the values between the points."""
    try:
        return LinearTriInterpolator(Triangulation(x, y), values)
    except RuntimeError:
        # On a slope, the points of a row are almost on one line.
        # Matplotlib refuses such thin triangles, and SciPy does not.
        return LinearNDInterpolator(np.column_stack([x, y]), values)


def _edge(outline: NDArray, height: Callable) -> NDArray:
    """Return the outline as it goes under the hills."""
    # Follow the surface between the corners of the outline.
    closed = np.vstack([outline, outline[:1]])
    part = np.linspace(0, 1, 60, endpoint=False)[:, None]
    dense = np.concatenate(
        [
            a + part * (b - a)
            for a, b in zip(closed[:-1], closed[1:], strict=True)
        ]
    )
    return np.column_stack(
        [dense[:, 0], height(dense[:, 0]) - dense[:, 1]]
    )


def _clip(drawn: Any, edge: NDArray, ax: Axes) -> None:
    drawn.set_clip_path(Path(edge, closed=False), ax.transData)


def _fine_grid(
    x: NDArray, depth: NDArray, values: NDArray, outline: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Return values between the points, on a fine regular grid."""
    # Rows are far closer than columns, so stretch them for the
    # triangles to be regular.
    stretch = np.ptp(x) / max(np.ptp(depth), 1e-9) / 3
    find = _interpolate(x, depth * stretch, values)
    fine = get_options()["fine_drawing"]
    wide, tall = (1000, 320) if fine else (500, 160)
    across = np.linspace(
        outline[:, 0].min(), outline[:, 0].max(), wide
    )
    down = np.linspace(0, outline[:, 1].max(), tall)
    grid_x, grid_depth = np.meshgrid(across, down)
    place = (
        np.clip(grid_x, x.min(), x.max()),
        np.clip(grid_depth, depth.min(), depth.max()) * stretch,
    )
    grid = np.ma.filled(find(*place), np.nan)
    if fine:
        grid = fine_section(x, depth * stretch, values, place, grid)
    return grid_x, grid_depth, _extend(grid)


def _veil(ax, x, depth, seen, outline, height) -> None:
    """Make pale the zones with a small coverage."""
    stretch = np.ptp(x) / max(np.ptp(depth), 1e-9) / 3
    find = _interpolate(
        x, depth * stretch, np.log10(np.maximum(seen, 1e-12))
    )
    # An image, because the edges of pale cells would be visible.
    edge = _edge(outline, height)
    (left, bottom), (right, top) = edge.min(axis=0), edge.max(axis=0)
    across, level = np.meshgrid(
        np.linspace(left, right, 500), np.linspace(bottom, top, 200)
    )
    under = np.clip(height(across) - level, depth.min(), depth.max())
    grid = find(np.clip(across, x.min(), x.max()), under * stretch)
    grid = _extend(np.ma.filled(grid, np.nan))
    low, high = _PALE
    color = np.ones((*grid.shape, 4))
    color[..., 3] = 0.8 * np.clip((high - grid) / (high - low), 0, 1)
    limits = ax.axis()
    drawn = ax.imshow(
        color,
        extent=(left, right, bottom, top),
        origin="lower",
        aspect="auto",
        interpolation="bilinear",
        # Images are under the other colors if nothing is said.
        zorder=1.5,
    )
    ax.axis(limits)
    _clip(drawn, edge, ax)


def _contours(
    ax, x, depth, values, levels, outline, height, palette=None
) -> None:
    """Draw smooth zones of one color, cut to the outline."""
    log = np.all(levels > 0) and np.all(values > 0)
    shown = np.log(values) if log else values
    limits = np.log(levels) if log else levels
    grid_x, grid_depth, grid = _fine_grid(x, depth, shown, outline)
    colors, _ = section_colors(levels, palette)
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
    if get_options()["fine_drawing"]:
        close_gaps(drawn)
    _clip(drawn, _edge(outline, height), ax)


def _extend(grid: NDArray) -> NDArray:
    """Fill the sides with the nearest value of the same depth."""
    # Under a hill, the first points can be deeper than elsewhere: up
    # to the surface, the value is that of the first one.
    known = np.isfinite(grid)
    first = known.argmax(axis=0)
    few = known.any(axis=0) & (first <= len(grid) // 10)
    for column in np.flatnonzero(few & (first > 0)):
        grid[: first[column], column] = grid[first[column], column]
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
