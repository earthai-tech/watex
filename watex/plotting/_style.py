from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.colors import (
    LinearSegmentedColormap,
    LogNorm,
    Normalize,
)

from ..api.typing import ArrayLike

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis

__all__ = [
    "DATA",
    "FORBIDDEN",
    "MARK",
    "fit_log_axis",
    "new_axes",
    "plot_values",
    "tidy",
]

DATA = "#257de0"
MARK = "#f47230"
FORBIDDEN = "#666666"
_GRID = "#e7e7e7"
# One hue, dark where the value is low: water is often there.
_SECTION = LinearSegmentedColormap.from_list(
    "watex", ["#0a2a55", "#257de0", "#a9cdf5", "#eef5fd"]
)
_GRID_FULL = "#cfcfcf"


def new_axes(
    ax: Axes | None, size: tuple[float, float] = (8, 4)
) -> Axes:
    """Return ``ax``, or the axes of a new figure."""
    if ax is None:
        _, ax = plt.subplots(figsize=size, layout="constrained")
    return ax


def plot_values(
    ax: Axes,
    values: ArrayLike,
    label: str,
    *,
    points: tuple[ArrayLike, ArrayLike] | None = None,
    corners: tuple[ArrayLike, ArrayLike] | None = None,
) -> None:
    """Draw values as colors, at ``points`` or in cells.

    The scale is logarithmic when the values are positive and cover
    more than a factor of 3. Low values are dark. For many points, the
    colors stop at the lowest and highest 1%.
    """
    values = np.asarray(values, dtype=float)
    low, high = np.nanmin(values), np.nanmax(values)
    extend = "neither"
    if points is not None and values.size >= 100:
        # A few bad measurements must not hide all the others.
        ends = np.nanpercentile(values, [1, 99])
        sides = 2 * (low < ends[0]) + (high > ends[1])
        extend = ("neither", "max", "min", "both")[sides]
        low, high = ends
    log = 0 < 3 * low < high
    norm = (LogNorm if log else Normalize)(low, high)
    if corners is not None:
        drawn = ax.pcolormesh(
            *corners, values, norm=norm, cmap=_SECTION
        )
    else:
        drawn = ax.scatter(
            *points, c=values, norm=norm, cmap=_SECTION, s=14
        )
    bar = ax.figure.colorbar(drawn, ax=ax, pad=0.02, extend=extend)
    bar.set_label(label)
    bar.outline.set_visible(False)
    if log:
        fit_log_axis(bar.ax.yaxis, [low * 1.05, high / 1.05])
        bar.ax.set_ylim(low, high)
    ax.spines[["top", "right"]].set_visible(False)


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
    ax: Axes, title: str, *, below: float = -0.32, full: bool = False
) -> Axes:
    """Add the title, a light grid and a legend under the axes.

    ``full`` draws the grid in both directions, with minor lines.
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
        ncols=4,
        frameon=False,
        fontsize="small",
    )
    return ax
