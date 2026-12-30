from __future__ import annotations

import warnings
from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, patheffects, ticker
from matplotlib.tri import Triangulation

from ..api._look import LINE_COLOR
from ..api.options import get_options
from ..api.typing import ArrayLike
from ..compat.sklearn import (
    POSITIVE,
    YES_NO,
    Interval,
    validate_params,
    whole_from,
)
from ..exceptions import SurveyError, ValidationError, WatexWarning
from ..utils.validation import check_series, find_columns
from ._background import find_background, load_background
from ._fine import close_gaps, fine_map
from ._frame import apply_look, point_color, scatter_style
from ._style import data_color, new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["plot_map"]

# Identity colors, in this order. More groups than this is not legible.
_GROUPS = (
    *(LINE_COLOR, "#f47230", "#1b9e77", "#d6389c"),
    *("#8a63d2", "#e0b000", "#6b4c35", "#00a9b8"),
)


@validate_params(
    {
        "margin": [Interval(Real, 0, 5, closed="both")],
        "log": YES_NO,
        "surface": YES_NO,
        "isolines": [*YES_NO, whole_from(2), "array-like"],
        "size": POSITIVE,
    }
)
def plot_map(
    data: pd.DataFrame,
    *,
    color: str | None = None,
    label: str | None = None,
    line: str | None = None,
    crs: Any = None,
    background: str | None = None,
    credit: str | None = None,
    shift: tuple[float, float] = (0.0, 0.0),
    margin: float = 0.15,
    log: bool = False,
    surface: bool = False,
    isolines: bool | int | ArrayLike = False,
    cmap: str = "viridis",
    size: float = 45,
    points: Mapping[str, Any] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Draw stations, lines or sites on a map.

    With ``background="satellite"``, the map lies on a satellite image.
    It is downloaded, so this needs the internet and ``pyproj``.

    Parameters
    ----------
    data : DataFrame
        One row for each station or site, with ``easting`` and
        ``northing`` in metres, or ``longitude`` and ``latitude`` in
        degrees. Usual names such as ``x``, ``y``, ``lon`` and ``lat``
        are found too.
    color : str, optional
        Column that colors the points: numbers or names.
    label : str, optional
        Column written beside the points.
    line : str, optional
        Column that names the lines. The points of one line are joined
        in the order of the rows. A column called ``line`` is used if
        there is one.
    crs : int or str, optional
        Coordinate system of ``easting`` and ``northing``, as an EPSG
        code such as 32629 for UTM zone 29N. Only the background needs
        it. With longitude and latitude it is found.
    background : str, optional
        ``"satellite"`` for the images of Esri, or the https address
        of another map with ``{x}``, ``{y}`` and ``{z}``.
    credit : str, optional
        Text that the owner of the background asks you to show. It is
        known for ``"satellite"``.
    shift : tuple of float, default=(0, 0)
        Metres to the east and to the north between your coordinates
        and the image. Use it when the lines are clearly beside their
        true place. The axes keep your coordinates.
    margin : float, default=0.15
        Space around the points, as a part of the size of the map.
    log : bool, default=False
        Logarithmic colors, for resistivity.
    surface : bool, default=False
        Fill the ground between the points with the colors of
        ``color``, as on a map of resistivity. Places far from any
        measurement stay empty. The points become small.
    isolines : bool, int or sequence of float, default=False
        Lines of equal value over the surface, such as the lines of an
        iso-resistivity map, with their value. True chooses round
        values, a number says about how many, and a list gives them.
    cmap : str, default="viridis"
        Colors for numbers.
    size : float, default=45
        Size of the points.
    points : dict, optional
        Other marks: ``marker``, ``size`` (width in points, instead of
        ``size`` above), ``color``, ``edge``, ``edge_width`` and
        ``alpha``. By default, the option ``points`` of
        :func:`~watex.set_options`.
    ax : Axes, optional
        Axes to draw in.

    Returns
    -------
    Axes

    Notes
    -----
    The owner of the background receives the area of the map and your
    internet address, never your measurements. The credit must stay on
    the figure. Read the conditions of the owner before you publish it.

    Examples
    --------
    >>> import watex as wx
    >>> stations = wx.datasets.load_gbalo()
    >>> ax = wx.plot_map(stations, color="resistivity", log=True)

    On a satellite image, with the internet::

        wx.plot_map(stations, crs=32629, background="satellite")
    """
    if not isinstance(data, pd.DataFrame):
        raise ValidationError(
            "`data` must be a DataFrame, got "
            f"{type(data).__name__}. For a file, use pandas.read_csv."
        )
    if background is not None:
        source = find_background(background, credit)
    data = _with_places(data)
    x, y, crs = _coordinates(data, crs)
    if background is not None and crs is None:
        raise ValidationError(
            "A background needs `crs`, the EPSG code of your "
            "coordinates. For example crs=32629 is UTM zone 29N."
        )
    for name, column in (
        ("color", color),
        ("label", label),
        ("line", line),
    ):
        if column is not None and column not in data.columns:
            raise SurveyError(
                f"`{name}`: column {column!r} not found. Columns are: "
                f"{', '.join(map(str, data.columns))}."
            )
    if isolines is not False and not surface:
        raise ValidationError(
            "`isolines` are drawn on a surface: add surface=True."
        )
    if surface and (
        color is None or not pd.api.types.is_numeric_dtype(data[color])
    ):
        raise ValidationError(
            "`surface` needs `color`, the name of a column of numbers."
        )
    limits = _limits(x, y, margin)
    if background is not None:
        # Before the figure, so that a failure leaves no empty one.
        east, north = shift
        picture = load_background(
            source,
            (
                limits[0] + east,
                limits[1] + east,
                limits[2] + north,
                limits[3] + north,
            ),
            crs,
        )
    wide = (limits[1] - limits[0]) / (limits[3] - limits[2])
    ax = new_axes(ax, (8, float(np.clip(7 / wide, 3.5, 9))))
    on_image = background is not None
    if on_image:
        ax.imshow(picture, extent=limits, zorder=0)
        # Outside the axes, so that nothing hides it.
        ax.text(
            *(1, 1.01),
            source.credit,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#666666",
        )
    else:
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)

    if line is None and "line" in data.columns:
        line = "line"
    if line is not None:
        for _, rows in data.groupby(line, sort=False).indices.items():
            ax.plot(
                x[rows],
                y[rows],
                color="white" if on_image else "#999999",
                linewidth=1.6,
                zorder=2,
            )
    if surface:
        values = data[color].to_numpy(dtype=float)
        fill, mesh, shown = _fill(
            ax, x, y, values, log, cmap, on_image
        )
        if isolines is not False:
            _draw_isolines(ax, mesh, shown, log, isolines)
        _add_bar(ax, fill, color, log)
        color, size = None, min(size, 3)
    _draw_points(ax, data, x, y, color, log, cmap, size, points)
    if label is not None:
        for i, text in enumerate(data[label]):
            if pd.notna(text):
                _write(ax, str(text), (x[i], y[i]), on_image)
    elif line is not None and line != color:
        for name, rows in data.groupby(
            line, sort=False
        ).indices.items():
            place = (x[rows[0]], y[rows[0]])
            if isinstance(name, Real):
                name = f"{name:g}"
            _write(ax, str(name), place, on_image)
    _finish(ax, limits, on_image)
    return apply_look(ax)


def draw_grid(grid, ax, log, cmap, levels, label) -> Axes:
    """Draw a :class:`~watex.MapGrid`."""
    values = np.ma.masked_invalid(grid.values)
    if values.count() == 0:
        raise SurveyError("The grid is empty.")
    if log and values.min() <= 0:
        raise SurveyError(
            "Logarithmic colors need values above zero, and this grid "
            f"goes down to {values.min():.4g}. Use log=False."
        )
    limits = _limits(grid.x, grid.y, 0.03)
    wide = (limits[1] - limits[0]) / (limits[3] - limits[2])
    ax = new_axes(ax, (8, float(np.clip(7 / wide, 3.5, 9))))
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    # A few extreme values must not take all the colors.
    low, high = np.percentile(values.compressed(), [2, 98])
    if not high > low:
        low, high = (
            low - 1e-6 * abs(low),
            high + 1e-6 * abs(high) + 1e-12,
        )
    space = np.geomspace if log else np.linspace
    fill = ax.contourf(
        grid.x,
        grid.y,
        values,
        levels=space(low, high, levels),
        cmap=cmap,
        norm=colors.LogNorm(low, high) if log else None,
        extend="both",
        zorder=1.5,
    )
    _add_bar(ax, fill, grid.name if label is None else label, log)
    _finish(ax, limits, False)
    return apply_look(ax)


def _with_places(data: pd.DataFrame) -> pd.DataFrame:
    """Leave out the rows without coordinates, and say it."""
    found, _ = find_columns(
        data, (), ["easting", "northing", "longitude", "latitude"]
    )
    empty = data[list(found.values())].isna().any(axis=1)
    if empty.all() or not empty.any():
        return data
    warnings.warn(
        f"{empty.sum()} row(s) without coordinates are not drawn.",
        WatexWarning,
        stacklevel=4,
    )
    return data[~empty]


def _coordinates(
    data: pd.DataFrame, crs: Any
) -> tuple[np.ndarray, np.ndarray, Any]:
    pairs = (("easting", "northing"), ("longitude", "latitude"))
    for pair in pairs:
        found, _ = find_columns(data, (), pair)
        if len(found) == 2:
            break
    else:
        raise SurveyError(
            "The map needs the columns easting and northing, or "
            "longitude and latitude. Columns are: "
            f"{', '.join(map(str, data.columns)) or 'none'}."
        )
    first, second = (
        check_series(data[found[name]], name) for name in pair
    )
    if pair[0] == "easting":
        if np.abs(first).max() <= 180 and np.abs(second).max() <= 90:
            if crs is not None:
                raise SurveyError(
                    "The coordinates look like degrees. Name the "
                    "columns longitude and latitude, without `crs`."
                )
        return first, second, crs
    from ..utils.geo import to_utm

    if crs is not None:
        raise ValidationError(
            "`crs` is only for easting and northing. Longitude and "
            "latitude are read as WGS 84."
        )
    return to_utm(second, first)


def _limits(
    x: np.ndarray, y: np.ndarray, margin: float
) -> tuple[float, float, float, float]:
    if not 0 <= margin <= 5:
        raise ValidationError(
            f"`margin` must be between 0 and 5, got {margin}."
        )
    size = max(np.ptp(x), np.ptp(y))
    space = max(size * margin, 1.0 if size else 100.0)
    halves = [
        # A straight line still needs some ground on both sides.
        max(np.ptp(values) / 2 + space, 0.3 * size)
        for values in (x, y)
    ]
    centers = [(v.min() + v.max()) / 2 for v in (x, y)]
    return (
        float(centers[0] - halves[0]),
        float(centers[0] + halves[0]),
        float(centers[1] - halves[1]),
        float(centers[1] + halves[1]),
    )


def _draw_points(
    ax, data, x, y, color, log, cmap, size, points
) -> None:
    base = {
        "s": size,
        "edgecolors": "white",
        "linewidths": min(0.8, size / 50),
        "zorder": 3,
    }
    style = scatter_style(base, points)
    if color is None:
        paint = point_color(points) or data_color()
        ax.scatter(x, y, c=paint, **style)
        return
    values = data[color]
    if pd.api.types.is_numeric_dtype(
        values
    ) and not pd.api.types.is_bool_dtype(values):
        numbers = values.to_numpy(dtype=float)
        known = np.isfinite(numbers)
        if log and (numbers[known] <= 0).any():
            raise SurveyError(
                f"`log` needs values above zero in {color!r}."
            )
        ax.scatter(x[~known], y[~known], c="#bbbbbb", **style)
        points = ax.scatter(
            x[known],
            y[known],
            c=numbers[known],
            cmap=cmap,
            norm=colors.LogNorm() if log else None,
            **style,
        )
        _add_bar(ax, points, color, log)
        return
    names = list(pd.unique(values.dropna()))
    if len(names) > len(_GROUPS):
        raise SurveyError(
            f"{color!r} has {len(names)} different names, and a map "
            f"can show {len(_GROUPS)}. Use `label` instead."
        )
    for name, paint in zip(names, _GROUPS, strict=False):
        here = (values == name).to_numpy(dtype=bool, na_value=False)
        ax.scatter(x[here], y[here], c=paint, label=str(name), **style)
    ax.legend(title=color, fontsize="small", framealpha=0.9)


def _add_bar(ax, colored, name, log) -> None:
    bar = ax.figure.colorbar(colored, ax=ax, label=name, shrink=0.8)
    if log:
        bar.ax.yaxis.set_major_locator(
            ticker.LogLocator(subs=(1, 2, 5))
        )
        bar.ax.yaxis.set_major_formatter("{x:g}")
        bar.ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    else:
        ticks = ticker.MaxNLocator(6).tick_values(bar.vmin, bar.vmax)
        inside = (ticks >= bar.vmin) & (ticks <= bar.vmax)
        bar.set_ticks(ticks[inside])


def _fill(ax, x, y, values, log, cmap, on_image):
    """Fill between the points, but not across the empty places."""
    known = np.isfinite(values)
    x, y, values = x[known], y[known], values[known]
    if log and (values <= 0).any():
        raise SurveyError("`log` needs values above zero.")
    try:
        mesh = Triangulation(x, y)
    except (ValueError, RuntimeError):
        raise SurveyError(
            "`surface` needs at least three points that are not on "
            "one straight line."
        ) from None
    corners = np.stack([x, y], axis=1)[mesh.triangles]
    sides = np.linalg.norm(corners - np.roll(corners, 1, 1), axis=2)
    longest = sides.max(axis=1)
    mesh.set_mask(longest > 1.7 * np.median(longest))
    # A few extreme readings must not take all the colors.
    low, high = np.percentile(values, [2, 98])
    if not high > low:
        low, high = values.min(), values.max() * (1 + 1e-6) + 1e-12
    fine = get_options()["fine_drawing"]
    if fine:
        shown = np.log(values) if log else values
        mesh, shown = fine_map(mesh, shown)
        values = np.exp(shown) if log else shown
    space = np.geomspace if log else np.linspace
    drawn = ax.tricontourf(
        mesh,
        values,
        levels=space(low, high, 24),
        cmap=cmap,
        norm=colors.LogNorm(low, high) if log else None,
        extend="both",
        alpha=0.7 if on_image else 1,
        zorder=1.5,
    )
    if fine and not on_image:
        close_gaps(drawn)
    return drawn, mesh, values


def _draw_isolines(ax, mesh, values, log, wanted) -> None:
    """Draw lines of equal value, at round values."""
    inside = values[np.unique(mesh.get_masked_triangles())]
    low, high = np.percentile(inside, [2, 98])
    if isinstance(wanted, (bool, np.bool_, Real)):
        count = 7 if isinstance(wanted, (bool, np.bool_)) else wanted
        levels = _round_values(low, high, int(count), log)
    else:
        levels = np.unique(check_series(wanted, "isolines"))
    levels = levels[(levels > inside.min()) & (levels < inside.max())]
    if not len(levels):
        return
    mesh_points = np.column_stack([mesh.x, mesh.y])
    drawn = ax.tricontour(
        mesh,
        values,
        levels=levels,
        colors="#1c2b33",
        linewidths=0.9,
        zorder=1.8,
    )
    places = _label_places(
        drawn, np.hypot(*np.ptp(mesh_points, axis=0))
    )
    if not places:
        return
    for text in ax.clabel(
        drawn, fmt="{:g}".format, fontsize=7.5, manual=places
    ):
        text.set_path_effects(
            [patheffects.withStroke(linewidth=2.4, foreground="white")]
        )


def _label_places(drawn, size) -> list[tuple[float, float]]:
    """Return places on the lines for their values, not too near."""
    lines = [
        (np.hypot(*np.diff(part, axis=0).T).cumsum(), part)
        for level in drawn.get_paths()
        for part in level.to_polygons(closed_only=False)
        if len(part) > 1
    ]
    lines.sort(key=lambda one: -one[0][-1])
    kept: list[np.ndarray] = []
    for along, part in lines:
        # The noise makes many small loops, and they need no value.
        if kept and along[-1] < 0.15 * size:
            break
        for share in (0.5, 0.3, 0.7, 0.1, 0.9):
            i = np.searchsorted(along, share * along[-1])
            point = part[i]
            if all(np.hypot(*(point - k)) > 0.13 * size for k in kept):
                kept.append(point)
                break
    return [tuple(point) for point in kept]


def _round_values(low, high, count, log) -> np.ndarray:
    """Return about ``count`` round values between two others."""
    if not log:
        return ticker.MaxNLocator(count).tick_values(low, high)
    powers = np.arange(
        np.floor(np.log10(low)), np.ceil(np.log10(high)) + 1
    )
    choices = [
        (1, 1.2, 1.4, 1.6, 1.8, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9),
        (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8),
        (1, 1.5, 2, 3, 5, 7),
        (1, 2, 5),
        (1, 3),
        (1,),
    ]
    every = [
        np.array([m * 10**p for p in powers for m in c])
        for c in choices
    ]
    every = [v[(v > low) & (v < high)] for v in every]
    return min(every, key=lambda v: abs(len(v) - count))


def _write(ax, text, place, on_image) -> None:
    ax.annotate(
        text,
        place,
        (6, 5),
        textcoords="offset points",
        fontsize="small",
        color="white" if on_image else "#222222",
        path_effects=[
            patheffects.withStroke(
                linewidth=2.5,
                foreground="#222222" if on_image else "white",
            )
        ],
        zorder=4,
    )


def _finish(ax, limits, on_image) -> None:
    ink = "white" if on_image else "#222222"
    halo = [
        patheffects.withStroke(
            linewidth=3, foreground="#222222" if on_image else "white"
        )
    ]
    west, east, south, north = limits
    ax.set(
        xlim=(west, east),
        ylim=(south, north),
        aspect="equal",
        xlabel="Easting (m)",
        ylabel="Northing (m)",
    )
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    # A length of 1, 2 or 5 that takes about a quarter of the width.
    wanted = (east - west) / 4
    power = 10 ** np.floor(np.log10(wanted))
    length = max(k * power for k in (1, 2, 5) if k * power <= wanted)
    left = west + 0.04 * (east - west)
    low = south + 0.05 * (north - south)
    ax.plot(
        [left, left + length],
        [low, low],
        color=ink,
        linewidth=3,
        solid_capstyle="butt",
        path_effects=halo,
        zorder=5,
    )
    ax.annotate(
        f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m",
        (left + length / 2, low),
        (0, 4),
        textcoords="offset points",
        ha="center",
        color=ink,
        fontsize="small",
        path_effects=halo,
        zorder=5,
    )
    ax.annotate(
        "N",
        xy=(0.96, 0.96),
        xytext=(0.96, 0.84),
        xycoords="axes fraction",
        ha="center",
        va="center",
        color=ink,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "color": ink},
        path_effects=halo,
        zorder=5,
    )
