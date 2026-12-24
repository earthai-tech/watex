"""Grids and colors of the axes, for soundings and profiles."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from matplotlib import ticker

from ..api._grid import read_axis_color, read_grid
from ..api.options import get_options

if TYPE_CHECKING:
    from matplotlib.axes import Axes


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
    options = get_options()
    look = read_grid(options["curve_grid"] if grid is None else grid)
    colors = read_axis_color(
        options["axis_color"] if axis_color is None else axis_color
    )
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

    frame = look["frame"]
    ax.spines[["top", "right"]].set_visible(frame == "box")
    ax.spines[:].set_color(colors["frame"])
    ax.spines[:].set_linewidth(1.8 if frame == "corner" else 1.1)
    for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        ax.tick_params(
            axis=name,
            which="both",
            color=colors["frame"],
            labelcolor=colors[name],
        )
        axis.label.set_color(colors[name])
    return ax
