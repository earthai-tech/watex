from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.transforms import (
    Bbox,
    ScaledTranslation,
    TransformedBbox,
)

from ..api._grid import read_shape
from ..api.options import get_options
from ..api.typing import ArrayLike
from ._frame import apply_look

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis
    from matplotlib.lines import Line2D

__all__ = [
    "FORBIDDEN",
    "MARK",
    "SECTION",
    "curve_size",
    "data_color",
    "fit_log_axis",
    "fit_profile_axis",
    "new_axes",
    "shape_curve",
    "show_whole",
    "tidy",
]

MARK = "#f47230"
FORBIDDEN = "#666666"
_GRID = "#e7e7e7"
# The colors that geophysicists know from Res2dinv, low to high.
SECTION = (
    *("#000080", "#0000aa", "#0000d4", "#0000ff", "#0080ff"),
    *("#00ffff", "#00c080", "#00ff00", "#008000", "#80c000"),
    *("#ffff00", "#c08000", "#ff8000", "#ff0000", "#d40000"),
    *("#900040", "#600060"),
)
_GRID_FULL = "#cfcfcf"
# Room for the numbers and the name of an axis, in points.
_LEGEND = 44


def data_color() -> str:
    """Return the color of the lines, which the user can change."""
    return get_options()["line_color"]


def new_axes(
    ax: Axes | None, size: tuple[float, float] = (8, 4)
) -> Axes:
    """Return ``ax``, or the axes of a new figure."""
    if ax is None:
        _, ax = plt.subplots(figsize=size, layout="constrained")
    return ax


def fit_log_axis(
    axis: Axis,
    values: ArrayLike,
    *,
    low: float | None = None,
    high: float | None = None,
) -> None:
    """Fit a logarithmic axis to its values, with readable ticks.

    The axis ends at a power of ten when one is near, or else at 2 or
    5 times a power of ten. Powers of ten are labelled, and so are 20,
    50, 200 and 500 when there is room. ``low`` and ``high`` choose
    an end.
    """
    values = np.asarray(values, dtype=float)
    if low is None:
        low = _log_end(values.min() / 1.05, down=True)
    if high is None:
        high = _log_end(values.max() * 1.05, down=False)
    axis.axes.set(**{f"{axis.axis_name}scale": "log"})
    axis.axes.set(**{f"{axis.axis_name}lim": (low, high)})
    axis.set_major_locator(ticker.LogLocator(base=10, numticks=20))
    axis.set_major_formatter(ticker.LogFormatterMathtext())
    axis.set_minor_locator(
        ticker.LogLocator(base=10, subs=range(2, 10), numticks=20)
    )
    decades = np.log10(high / low)

    def label(value: float, _: int) -> str:
        first = round(value / 10 ** np.floor(np.log10(value) + 1e-9))
        return f"{value:g}" if first in (2, 5) else ""

    axis.set_minor_formatter(
        ticker.FuncFormatter(label)
        if decades <= 3
        else ticker.NullFormatter()
    )
    axis.set_tick_params(which="minor", labelsize="small")


def curve_size(
    xscale: str, shape: str | float | None = None
) -> tuple[float, float]:
    """Return the size of a new figure with a sounding curve."""
    if shape is None:
        shape = get_options()["curve_shape"]
    ratio, _ = read_shape(shape)
    # Decades of a chosen length leave the sides of a wide one empty.
    return (
        (8, 5.5) if xscale == "linear" or ratio is None else (6.4, 6)
    )


def shape_curve(
    ax: Axes,
    spacings: ArrayLike,
    values: ArrayLike,
    shape: str | float | None = None,
) -> None:
    """Fit the two logarithmic axes of a sounding curve.

    Parameters
    ----------
    ax : matplotlib Axes
        Axes of the curve.
    spacings : array-like
        All that AB/2 must show (m).
    values : array-like
        All that the resistivity must show (ohm.m).
    shape : str or float, optional
        As the option ``curve_shape`` of :func:`~watex.set_options`,
        which is used by default.
    """
    if shape is None:
        shape = get_options()["curve_shape"]
    ratio, ends = read_shape(shape)
    pairs = (
        (ax.xaxis, np.asarray(spacings, dtype=float), 0.1),
        (ax.yaxis, np.asarray(values, dtype=float), 1.0),
    )
    for axis, shown, start in pairs:
        low = high = None
        if ends != "near":
            # The small margin is for the errors of the last digit.
            low = _power(shown.min() * 1.001, down=True)
        elif axis is ax.xaxis:
            # Begin near the first value, not a whole decade before.
            step = _power(shown.min(), down=True)
            low = step * np.floor(shown.min() / step * 1.001)
        if ends == "paper":
            low = min(low, start)
            high = max(_power(shown.max() / 1.001, down=False), 1e3)
        fit_log_axis(axis, shown, low=low, high=high)
    if ratio is not None:
        ax.set_aspect(ratio, adjustable="box")


def show_whole(*lines: Line2D) -> None:
    """Draw the points that lie on a side of the axes as a whole."""
    for line in lines:
        room = Bbox([[-0.03, -0.03], [1.03, 1.03]])
        line.set_clip_box(TransformedBbox(room, line.axes.transAxes))


def fit_profile_axis(
    ax: Axes, values: ArrayLike, scale: str | None = None
) -> None:
    """Give a profile its linear or logarithmic resistivity axis.

    Parameters
    ----------
    ax : matplotlib Axes
        Axes of the profile.
    values : array-like
        All that the resistivity must show (ohm.m).
    scale : {"linear", "log"}, optional
        As the option ``profile_scale`` of :func:`~watex.set_options`,
        which is used by default.
    """
    if scale is None:
        scale = get_options()["profile_scale"]
    if scale == "linear":
        return
    values = np.asarray(values, dtype=float)
    fit_log_axis(
        ax.yaxis,
        values,
        low=_step(values.min() / 1.05, down=True),
        high=_step(values.max() * 1.05, down=False),
    )


def _power(value: float, *, down: bool) -> float:
    """Return the power of ten before a value, or after it."""
    exponent = np.log10(value)
    return float(
        10.0 ** (np.floor(exponent) if down else np.ceil(exponent))
    )


def _log_end(value: float, *, down: bool) -> float:
    exponent = np.log10(value)
    power = np.floor(exponent) if down else np.ceil(exponent)
    if abs(power - exponent) <= 0.7:
        return float(10**power)
    return _step(value, down=down)


def _step(value: float, *, down: bool) -> float:
    """Return 1, 2 or 5 times a power of ten, before or after."""
    steps = 10 ** np.floor(np.log10(value)) * np.array([1, 2, 5, 10])
    if down:
        return float(steps[steps <= value].max())
    return float(steps[steps >= value].min())


def tidy(
    ax: Axes,
    title: str,
    *,
    below: float | None = -0.32,
    full: bool = False,
    columns: int = 4,
    look: bool = True,
) -> Axes:
    """Add the title, a light grid and a legend under the axes.

    ``full`` draws the grid in both directions, with minor lines. With
    ``look=False``, another function gives the look after this one.
    ``below`` is the bottom of the legend, in heights of the axes.
    With None, the legend is just under the name of the axis, for axes
    of any height.
    """
    ax.set_title(title, loc="left")
    if full:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "linear":
                axis.set_minor_locator(ticker.AutoMinorLocator())
        ax.grid(which="major", color=_GRID_FULL, linewidth=0.9)
        ax.grid(which="minor", color=_GRID, linewidth=0.5)
    else:
        ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    place = {"loc": "lower left", "bbox_to_anchor": (0, below)}
    if below is None:
        under = ScaledTranslation(
            0, -_LEGEND / 72, ax.figure.dpi_scale_trans
        )
        place = {
            "loc": "upper left",
            "bbox_to_anchor": (0, 0),
            "bbox_transform": ax.transAxes + under,
            "borderaxespad": 0,
        }
    ax.legend(
        **place,
        ncols=columns,
        frameon=False,
        fontsize="small",
    )
    return apply_look(ax) if look else ax
