"""The look that all the figures share: axes, ticks and letters."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib import category, font_manager, ticker
from matplotlib import dates as mdates
from matplotlib.markers import MarkerStyle

from ..api._grid import read_axis_color
from ..api._look import (
    FONT,
    read_fit,
    read_look_option,
    read_points,
)
from ..api.options import get_options
from ._arrows import cross_at_zero, set_arrows

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.text import Text

    from ..api.typing import ArrayLike

# Axes with names or dates have no use for smaller ticks.
_NAMED = (
    ticker.FixedLocator,
    mdates.DateLocator,
    category.StrCategoryLocator,
)


@cache
def _add_font() -> None:
    for file in (Path(__file__).parent / "fonts").glob("*.otf"):
        font_manager.fontManager.addfont(file)


def current_look(kind: str = "open") -> dict[str, Any]:
    """Return the look of the session for a kind of figure."""
    look = read_look_option(get_options()["look"], kind)
    if look["font"] == FONT:
        _add_font()
    return look


def families(look: Mapping[str, Any]) -> list[str]:
    """Return the font, and one that has all the other signs."""
    return [look["font"], "DejaVu Sans"]


def axis_colors(
    look: Mapping[str, Any],
    own: str | Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """Return the colors of the axes: of the figure, or the look."""
    for color in (
        own,
        get_options()["axis_color"],
        look["axis_color"],
    ):
        if color is not None:
            return read_axis_color(color)
    return None


def apply_look(
    ax: Axes,
    axis_color: str | Mapping[str, str] | None = None,
    *,
    frame: bool = True,
    grid: bool = True,
) -> Axes:
    """Give the look of the session to a figure.

    The figures of WATex already have it. Use it for a figure that you
    made with Matplotlib, once it is complete.

    Parameters
    ----------
    ax : matplotlib Axes
        Axes to change.
    axis_color : color or dict, optional
        Color of the axes, as in :func:`~watex.set_options`.
    frame : bool, default=True
        Change the frame and the ticks. Otherwise, only the colors and
        the letters.
    grid : bool, default=True
        Change the grid. It stays in the directions that it has.

    Returns
    -------
    matplotlib Axes

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import watex as wx
    >>> _, ax = plt.subplots()
    >>> line = ax.plot([1, 2, 3], [2, 4, 3])
    >>> with wx.option_context(look="watex"):
    ...     ax = wx.apply_look(ax)
    >>> ax.xaxis.label.get_color()
    '#1c2fa8'
    """
    both = {ax.get_xscale(), ax.get_yscale()} == {"log"}
    look = current_look("log" if both else "open")
    finish(ax, look, axis_color, frame=frame, grid=grid)
    return ax


def finish(
    ax: Axes,
    look: Mapping[str, Any],
    axis_color: str | Mapping[str, str] | None = None,
    *,
    frame: bool = True,
    grid: bool = True,
) -> None:
    """Give a look that is already chosen."""
    colors = axis_colors(look, axis_color)
    for one in (ax, *_twins(ax), *_bars(ax)):
        if colors is not None:
            _paint(one, colors)
        _write(one, look, colors)
    if frame:
        if look["frame"] is not None:
            boxed = look["frame"] == "box"
            ax.spines[["top", "right"]].set_visible(boxed)
            ax.spines[:].set_linewidth(1.0)
        draw_ticks(ax, look)
        set_arrows(ax, look["arrows"])
        if look["cross"] and _may_cross(ax):
            cross_at_zero(ax)
    if grid:
        change_grid(ax, look)


def change_grid(ax: Axes, look: Mapping[str, Any]) -> None:
    """Give the look to the grid that the axes have."""
    if look["grid"] == "none":
        ax.grid(False, which="both")
    elif look["grid"] == "light":
        ax.grid(False, which="minor")
    if look["grid_color"] is not None:
        ax.tick_params(which="both", grid_color=look["grid_color"])


def _may_cross(ax: Axes) -> bool:
    """Tell if both axes have numbers of their own."""
    for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        shared = getattr(ax, f"get_shared_{name}_axes")()
        if (
            axis.get_scale() != "linear"
            or isinstance(axis.get_major_locator(), _NAMED)
            or len(shared.get_siblings(ax)) > 1
        ):
            return False
    return not any(_twins(ax))


def _twins(ax: Axes) -> Iterator[Axes]:
    """Find the axes that have the same place, as after ``twinx``."""
    place = ax.get_position(original=True).bounds
    for one in ax.figure.axes:
        same = one.get_position(original=True).bounds
        if one is not ax and np.allclose(same, place):
            yield one


def _bars(ax: Axes) -> Iterator[Axes]:
    """Find the axes of the scales of colors."""
    for drawn in (*ax.collections, *ax.images):
        if drawn.colorbar is not None:
            yield drawn.colorbar.ax


def _paint(ax: Axes, colors: Mapping[str, str]) -> None:
    ax.spines[:].set_color(colors["frame"])
    for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        ax.tick_params(
            axis=name,
            which="both",
            color=colors["frame"],
            labelcolor=colors[name],
        )
        axis.label.set_color(colors[name])


def _titles(ax: Axes) -> tuple[Text, ...]:
    return ax.title, ax._left_title, ax._right_title


def _write(
    ax: Axes,
    look: Mapping[str, Any],
    colors: Mapping[str, str] | None,
) -> None:
    """Choose the letters of all the texts, and their size."""
    axes = [ax, *ax.child_axes]
    if look["font"] is not None:
        names = families(look)
        for one in axes:
            one.tick_params(which="both", labelfontfamily=names)
            legend = one.get_legend()
            texts = [
                *_titles(one),
                one.xaxis.label,
                one.yaxis.label,
                one.xaxis.offsetText,
                one.yaxis.offsetText,
                *one.texts,
            ]
            if legend is not None:
                texts += [legend.get_title(), *legend.get_texts()]
            for text in texts:
                text.set_fontfamily(names)
    size = look["font_size"]
    if size is not None:
        ax.tick_params(which="major", labelsize=0.9 * size)
        ax.tick_params(which="minor", labelsize=0.8 * size)
        for text in (ax.xaxis.label, ax.yaxis.label):
            text.set_fontsize(size)
        if (legend := ax.get_legend()) is not None:
            for text in legend.get_texts():
                text.set_fontsize(0.9 * size)
    paint = look["title_color"]
    if paint == "axis":
        paint = colors["frame"] if colors else None
    for text in _titles(ax):
        if paint is not None:
            text.set_color(paint)
        if look["title_weight"] is not None:
            text.set_fontweight(look["title_weight"])
        if size is not None:
            text.set_fontsize(1.15 * size)


def draw_ticks(ax: Axes, look: Mapping[str, Any]) -> None:
    """Draw the ticks of the look, on four sides in a closed frame."""
    if look["minor_ticks"] is not None:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() != "linear" or isinstance(
                axis.get_major_locator(), _NAMED
            ):
                continue
            axis.set_minor_locator(
                ticker.AutoMinorLocator()
                if look["minor_ticks"]
                else ticker.NullLocator()
            )
    if look["ticks"] is not None:
        inside = look["ticks"] == "in"
        ax.tick_params(which="both", direction=look["ticks"])
        ax.tick_params(which="major", length=6 if inside else 4)
        ax.tick_params(which="minor", length=3 if inside else 2)
        # The other two sides repeat the ticks of a closed frame.
        closed = ax.spines["top"].get_visible()
        if inside and closed and not any(_twins(ax)):
            ax.tick_params(which="both", top=True, right=True)


def _chosen(own: Mapping[str, Any] | None) -> dict[str, Any]:
    shared = get_options()["points"]
    return {**read_points(shared), **read_points(own)}


def points_style(
    base: Mapping[str, Any],
    own: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the options of ``Axes.plot`` for the points.

    ``base`` is what the figure draws. The option ``points`` of the
    session, then ``own``, change a part of it.
    """
    chosen = _chosen(own)
    style = dict(base)
    names = {
        "marker": "marker",
        "size": "markersize",
        "color": "markerfacecolor",
        "edge": "markeredgecolor",
        "edge_width": "markeredgewidth",
        "alpha": "alpha",
    }
    style |= {names[k]: v for k, v in chosen.items()}
    if not _is_filled(style.get("marker", "o")):
        # A cross has no inside: its lines take the color.
        line = chosen.get("color", chosen.get("edge"))
        style["markeredgecolor"] = line or style.get("color")
        if "edge_width" not in chosen:
            style["markeredgewidth"] = 1.6
    return style


def scatter_style(
    base: Mapping[str, Any],
    own: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Do as :func:`points_style`, for ``Axes.scatter``.

    The color is left to the figure, which may show values with it.
    """
    chosen = _chosen(own)
    style = dict(base)
    if "size" in chosen:
        style["s"] = chosen["size"] ** 2
    for name, key in (
        ("marker", "marker"),
        ("edge", "edgecolors"),
        ("edge_width", "linewidths"),
        ("alpha", "alpha"),
    ):
        if name in chosen:
            style[key] = chosen[name]
    if not _is_filled(style.get("marker", "o")):
        style.pop("edgecolors", None)
        style["linewidths"] = chosen.get("edge_width", 1.6)
    return style


def point_color(own: Mapping[str, Any] | None = None) -> str | None:
    """Return the color that the user chose for the points."""
    chosen = _chosen(own)
    return chosen.get("color")


def _is_filled(marker: Any) -> bool:
    return MarkerStyle(marker).is_filled()


def draw_fit(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    fit: bool | Mapping[str, Any] | None = None,
    *,
    score: float | None = None,
) -> tuple[float, float] | None:
    """Draw the line y = ax + b that fits some points, with its R2.

    Parameters
    ----------
    ax : matplotlib Axes
    x, y : array-like
        The points.
    fit : bool or dict, optional
        ``False`` for no line, or a dict that changes it. By default,
        the option ``fit_line`` of :func:`~watex.set_options`.
    score : float, optional
        R2 of the predictions, when ``y`` predicts ``x``. It is another
        number than the R2 of the line, so both are written.

    Returns
    -------
    tuple of float, or None
        ``a`` and ``b``, if a line is drawn.
    """
    look = read_fit(get_options()["fit_line"] if fit is None else fit)
    if look is None:
        return None
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 3 or not np.ptp(x) > 0:
        return None
    a, b = np.polyfit(x, y, 1)
    ends = np.array([x.min(), x.max()])
    ax.plot(
        ends,
        a * ends + b,
        color=look["color"],
        linewidth=look["width"],
        linestyle=look["line"],
        label="Fitted line",
        zorder=3.5,
    )
    text = []
    if look["equation"]:
        sign = "-" if b < 0 else "+"
        text.append(f"y = {a:.3g} x {sign} {abs(b):.3g}")
    if look["r2"]:
        # Points on a flat line have nothing to explain.
        r2 = np.corrcoef(x, y)[0, 1] ** 2 if np.ptp(y) > 0 else 0.0
        if score is None:
            text.append(f"R² = {r2:.2f}")
        else:
            text.append(f"R² of the fitted line = {r2:.2f}")
            text.append(f"R² of the predictions = {score:.2f}")
    if text:
        up, side = look["place"].split()
        right, top = side == "right", up == "upper"
        ax.annotate(
            "\n".join(text),
            (float(right), float(top)),
            (-20 if right else 20, -12 if top else 20),
            xycoords="axes fraction",
            textcoords="offset points",
            ha=side,
            va="top" if top else "bottom",
            fontsize="small",
            linespacing=1.5,
            color=look["color"],
            bbox={
                "fc": "white",
                "ec": "none",
                "alpha": 0.85,
                "pad": 3,
            },
            zorder=6,
        )
    return float(a), float(b)
