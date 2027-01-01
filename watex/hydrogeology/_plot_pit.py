from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import data_color, new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._pit import PitInflow

_WATER, _ROCK = "#2a6fbb", "#d9cbb5"


def plot_pit(model: PitInflow, ax: Axes | None) -> Axes:
    """Draw a section from the center of the pit to its reach."""
    ax = new_axes(ax, (8, 4.2))
    radius, depth = model.radius, model.depth
    end = 1.15 * model.reach_
    r = np.linspace(radius, end, 300)
    level = -model.drawdown(r)
    bottom = -1.3 * depth
    ax.fill_between(r, level, bottom, color=_WATER, alpha=0.18, lw=0)
    ax.fill_between(r, 0, level, color=_ROCK, alpha=0.6, lw=0)
    ax.fill_between(
        [0, radius], -depth, bottom, color=_WATER, alpha=0.18, lw=0
    )
    ax.plot([0, radius, radius], [-depth, -depth, 0], color="#444444")
    ax.plot(
        r,
        level,
        color=data_color(),
        linewidth=2.2,
        label="Water table with the pit",
    )
    ax.axhline(
        0,
        color="#444444",
        linestyle="--",
        linewidth=1,
        label="Natural water table",
    )
    if model.water_in_pit:
        top = model.water_in_pit - depth
        ax.fill_between([0, radius], -depth, top, color=_WATER, lw=0)
    ax.annotate(
        f"Reach: {model.reach_:.0f} m",
        (model.reach_, 0),
        (model.reach_, -0.35 * depth),
        ha="right",
        arrowprops={"arrowstyle": "->", "color": "#444444"},
    )
    ax.text(radius / 2, -0.5 * depth, "Pit", ha="center")
    ax.set_xlim(0, end)
    ax.set_ylim(bottom, 0.12 * depth)
    ax.set_xlabel("Distance from the center (m)")
    ax.set_ylabel("Depth below the natural\nwater table (m)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
    title = f"{model.flow_:.0f} m³/day to pump"
    if model.high_ > model.low_:
        title += f" ({model.low_:.0f} to {model.high_:.0f})"
    return tidy(ax, title, below=None)
