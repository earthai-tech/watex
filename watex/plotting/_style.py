from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["DATA", "FORBIDDEN", "MARK", "new_axes", "tidy"]

DATA = "#257de0"
MARK = "#f47230"
FORBIDDEN = "#666666"
_GRID = "#e7e7e7"


def new_axes(
    ax: Axes | None, size: tuple[float, float] = (8, 4)
) -> Axes:
    """Return ``ax``, or the axes of a new figure."""
    if ax is None:
        _, ax = plt.subplots(figsize=size, layout="constrained")
    return ax


def tidy(ax: Axes, title: str, *, below: float = -0.32) -> Axes:
    """Add the title, a light grid and a legend under the axes."""
    ax.set_title(title, loc="left")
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
