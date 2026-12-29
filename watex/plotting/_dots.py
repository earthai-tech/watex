"""Rows of small points that help to read a section."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.ticker import FixedLocator, MaxNLocator

from ..api.typing import NDArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import PathCollection

__all__ = ["draw_dots"]

_INK = "#222222"
_PAPER = {"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.8}
# Between two rows: a number that is easy to read.
_ROWS = MaxNLocator(9, steps=[1, 2, 5, 10])
# More points than this on a row look like a line.
_MOST = 120
# Part of the depth where the rows of RES2DINV leave the shape of the
# hills. Measured on five published sections, where it is about a
# quarter.
_STRAIGHT = 0.25


def draw_dots(
    ax: Axes,
    dots: Mapping[str, Any],
    x: NDArray,
    depth: NDArray,
    height: Callable[[NDArray], NDArray],
    outline: NDArray,
    electrodes: NDArray,
    measured: tuple[NDArray, NDArray] | None,
    hills: bool,
) -> PathCollection:
    """Draw the points of the option ``section_dots``.

    ``outline`` is the limit of the section, as distances and depths.
    Without ``measured``, the values are those of the measurements.
    """
    style = dots["style"]
    bottom = outline[:, 1].max()
    if style in ("elevation", "depth"):
        place = np.sort(electrodes)
        place = place[:: int(np.ceil(len(place) / _MOST))]
        ground = height(place)
        if style == "depth":
            rows = _rows(0, bottom, dots["step"])
            side, down = np.meshgrid(place, rows[rows > 0])
            level = height(side) - down
            if hills:
                _name_rows(ax, rows[rows > 0], height, outline)
            rows = -rows
        else:
            low = ground.min() - bottom
            rows = _rows(low, ground.max(), dots["step"])
            side, level = np.meshgrid(place, rows)
        if style == "elevation" or not hills:
            ax.yaxis.set_major_locator(FixedLocator(_numbered(rows)))
    elif style == "measured" and measured is not None:
        side, level = measured[0], height(measured[0]) - measured[1]
    elif style == "res2dinv" and measured is not None:
        side, level = _straight_rows(
            x, depth, height, electrodes, bottom
        )
    else:
        side, level = x, height(x) - depth
    return ax.scatter(
        side,
        level,
        s=dots["size"] ** 2,
        marker=dots["marker"],
        c=[dots["color"]],
        edgecolors=dots["edge"],
        linewidths=dots["edge_width"],
        alpha=dots["alpha"],
        zorder=3,
    )


def _rows(low: float, high: float, step: float | None) -> NDArray:
    """Return the round numbers between two limits."""
    if step is None:
        rows = _ROWS.tick_values(low, high)
    else:
        rows = step * np.arange(
            np.ceil(low / step), np.floor(high / step) + 1
        )
    return rows[(rows >= low) & (rows <= high)]


def _numbered(rows: NDArray) -> NDArray:
    """Return the rows whose number is on the axis."""
    if len(rows) < 12:
        return rows
    step = rows[1] - rows[0]
    count = np.round(rows / step).astype(int)
    # Numbers that touch can not be read.
    every = next(
        k for k in (2, 5, 10, 20, 50, 100, 1000) if len(rows) / k < 12
    )
    return rows[count % every == 0]


def _straight_rows(
    x: NDArray,
    depth: NDArray,
    height: Callable[[NDArray], NDArray],
    electrodes: NDArray,
    bottom: float,
) -> tuple[NDArray, NDArray]:
    """Return rows that become straight lines with depth.

    They have one point between two electrodes. The first rows are
    parallel to the ground surface, and the deep ones to the line
    between its two ends.
    """
    place = np.sort(electrodes)
    middle = (place[:-1] + place[1:]) / 2
    # The rows of blocks, where they are the deepest.
    columns = [depth[x == column] for column in np.unique(x)]
    rows = max(columns, key=lambda c: (len(c), c.sum()))
    side, down = np.meshgrid(middle, rows)
    ground = height(middle)
    # On the published sections, the deep rows go up or down as the
    # line between the two ends.
    first, last = height(place[[0, -1]])
    slope = (last - first) / (place[-1] - place[0])
    line = ground.mean() + slope * (middle - middle.mean())
    part = np.clip(rows / (_STRAIGHT * bottom), 0, 1)[:, None]
    return side, ground + part * (line - ground) - down


def _name_rows(
    ax: Axes,
    rows: NDArray,
    height: Callable[[NDArray], NDArray],
    outline: NDArray,
) -> None:
    """Write the depth of each row at its left end."""
    closed = np.vstack([outline, outline[:1]])
    first, last = outline[:, 0].min(), outline[:, 0].max()
    for row in rows:
        ends = [
            a[0] + (row - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
            for a, b in zip(closed[:-1], closed[1:], strict=True)
            if a[1] != b[1] and (a[1] - row) * (b[1] - row) <= 0
        ]
        if not ends:
            continue
        end = min(ends)
        # On a straight side, there is no room before the section.
        inside = end - first < 0.01 * (last - first)
        ax.annotate(
            f"{row:g} m",
            (end, float(height(np.array(end))) - row),
            xytext=(4 if inside else -4, 0),
            textcoords="offset points",
            ha="left" if inside else "right",
            va="center",
            fontsize="x-small",
            color=_INK,
            zorder=4,
            bbox=_PAPER if inside else None,
        )
