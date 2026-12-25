from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.ticker import MaxNLocator

from ..plotting import FORBIDDEN, MARK, data_color, new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._check import LabCheck

_PARTS = (
    ("measured", None, "Measured"),
    ("under_limit", "#9ecae1", "Under the limit"),
    ("negative", MARK, "Negative"),
    ("missing", FORBIDDEN, "Missing"),
)


def plot_check(model: LabCheck, ax: Axes | None) -> Axes:
    """Draw the samples of each quantity, by what they are worth."""
    table = model.summary_
    ax = new_axes(ax, (8, 1.6 + 0.3 * len(table)))
    place = np.arange(len(table))
    left = np.zeros(len(table))
    for name, color, label in _PARTS:
        count = table[name].to_numpy(dtype=float)
        if not count.any():
            continue
        ax.barh(
            place,
            count,
            left=left,
            color=color or data_color(),
            label=label,
        )
        left += count
    doubtful = table["doubtful"].to_numpy()
    if doubtful.any():
        ax.plot(
            np.full(doubtful.sum(), 1.03 * left.max()),
            place[doubtful],
            linestyle="none",
            marker="D",
            color="black",
            markersize=5,
            label="Constant ratio to another column",
        )
    ax.set_yticks(place, table["quantity"])
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.set_xlim(0, 1.07 * left.max())
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Number of samples")
    tidy(ax, "What the table is worth", below=None)
    ax.grid(visible=False, axis="y")
    return ax
