from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from ..api.options import get_options
from ..api.typing import ArrayLike
from ._frame import apply_look

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis

__all__ = [
    "FORBIDDEN",
    "MARK",
    "SECTION",
    "data_color",
    "fit_log_axis",
    "new_axes",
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


def fit_log_axis(axis: Axis, values: ArrayLike) -> None:
    """Fit a logarithmic axis to its values, with readable ticks.

    The axis ends at a power of ten when one is near, or else at 2 or
    5 times a power of ten. Powers of ten are labelled, and so are 20,
    50, 200 and 500 when there is room.
    """
    values = np.asarray(values, dtype=float)
    low = _log_end(values.min() / 1.05, down=True)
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


def _log_end(value: float, *, down: bool) -> float:
    exponent = np.log10(value)
    power = np.floor(exponent) if down else np.ceil(exponent)
    if abs(power - exponent) <= 0.7:
        return float(10**power)
    steps = 10 ** np.floor(exponent) * np.array([1, 2, 5, 10])
    if down:
        return float(steps[steps <= value].max())
    return float(steps[steps >= value].min())


def tidy(
    ax: Axes,
    title: str,
    *,
    below: float = -0.32,
    full: bool = False,
    columns: int = 4,
    look: bool = True,
) -> Axes:
    """Add the title, a light grid and a legend under the axes.

    ``full`` draws the grid in both directions, with minor lines. With
    ``look=False``, another function gives the look after this one.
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
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, below),
        ncols=columns,
        frameon=False,
        fontsize="small",
    )
    return apply_look(ax) if look else ax
