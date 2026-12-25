"""Grids of the sounding curves, and colors of the axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from matplotlib import ticker

from ..api._grid import read_grid
from ..api.options import get_options
from ._arrows import set_arrows
from ._frame import (
    axis_colors,
    change_grid,
    current_look,
    draw_ticks,
    finish,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_INK = "#222222"


def style_axes(
    ax: Axes,
    grid: str | Mapping[str, Any] | None = None,
    axis_color: str | Mapping[str, str] | None = None,
) -> Axes:
    """Draw the grid of a curve and color its axes.

    Call it when the scales and the limits of the axes are set.

    Parameters
    ----------
    ax : matplotlib Axes
        Axes to change.
    grid : str or dict, optional
        ``"dotted"``, ``"paper"``, ``"gray"``, ``"light"`` or
        ``"none"``, or a dict that changes one of them. By default,
        the option ``curve_grid`` of :func:`~watex.set_options`.
    axis_color : str or dict, optional
        One color, or a dict with ``"frame"``, ``"x"`` and ``"y"``.
        By default, the option ``axis_color``.

    Returns
    -------
    matplotlib Axes
    """
    if grid is None:
        grid = get_options()["curve_grid"]
    look = current_look("log")
    _style(ax, grid, axis_color, look)
    if look["ticks"] == "in":
        # Otherwise, the lines of the grid would hide them.
        ax.tick_params(which="major", length=9, width=1.8)
        ax.tick_params(which="minor", length=5, width=1.1)
    return ax


def _style(
    ax: Axes,
    grid: str | Mapping[str, Any],
    axis_color: str | Mapping[str, str] | None,
    shared: Mapping[str, Any],
) -> None:
    look = read_grid(grid)
    ax.grid(False, which="both")
    if "major" in look:
        for axis in (ax.xaxis, ax.yaxis):
            plain = isinstance(
                axis.get_minor_locator(), ticker.NullLocator
            )
            if axis.get_scale() == "linear" and plain:
                axis.set_minor_locator(ticker.AutoMinorLocator())
        for which in ("major", "minor"):
            ax.grid(
                which=which,
                color=look[which],
                linewidth=look[f"{which}_width"],
                linestyle=look[f"{which}_line"],
            )
    ax.set_axisbelow(True)

    # The frame that the user names wins over the one of the look.
    named = isinstance(grid, Mapping) and "frame" in grid
    frame = look["frame"]
    if shared["frame"] is not None and not named:
        frame = shared["frame"]
    ax.spines[["top", "right"]].set_visible(frame == "box")
    ax.spines[:].set_linewidth(1.8 if frame == "corner" else 1.1)
    if axis_color is None and axis_colors(shared) is None:
        axis_color = _INK
    finish(ax, shared, axis_color, frame=False, grid=False)
    draw_ticks(ax, shared)
    set_arrows(ax, shared["arrows"])


def plain_axes(
    ax: Axes,
    grid: str = "light",
    axis_color: str | Mapping[str, str] | None = None,
    *,
    kind: str = "open",
) -> Axes:
    """Finish axes that are not those of a sounding curve."""
    look = current_look(kind)
    _style(ax, grid, axis_color, look)
    change_grid(ax, look)
    return ax
