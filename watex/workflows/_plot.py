from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..plotting import DATA, FORBIDDEN, MARK, new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._exploration import GroundwaterExploration


def plot_ranking(
    model: GroundwaterExploration, sites: pd.DataFrame, ax: Axes | None
) -> Axes:
    """Draw the flow of each site with its interval, best on top."""
    ax = new_axes(ax, (8, 1.6 + 0.32 * len(sites)))
    row = np.arange(len(sites))
    ax.hlines(
        row,
        sites["low"],
        sites["high"],
        color=DATA,
        alpha=0.35,
        linewidth=6,
        label=f"{model.coverage:.0%} interval",
    )
    ax.plot(
        sites["flow"],
        row,
        color=DATA,
        linestyle="none",
        marker="o",
        label="Expected flow",
    )
    ax.axvline(
        model.minimum_flow,
        color=MARK,
        linewidth=2,
        label=f"Minimum flow, {model.minimum_flow:g}",
    )
    ax.set_yticks(
        row,
        [
            f"{site}   {chance:.0%}"
            for site, chance in zip(
                sites.index, sites["chance"], strict=True
            )
        ],
    )
    ax.set_ylim(len(sites) - 0.4, -0.6)
    ax.set_xlim(left=min(0, sites["low"].min()))
    ax.set_xlabel("Flow, in the unit of the boreholes")
    ax.set_ylabel("Site and chance of success")
    height = ax.figure.get_size_inches()[1]
    tidy(ax, "Best sites", below=-1.05 / max(height - 1, 0.6))
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    return ax


def plot_quality(
    model: GroundwaterExploration, ax: Axes | None
) -> Axes:
    """Compare known flows with what the model predicted for them."""
    ax = new_axes(ax, (6, 6))
    flow = model.data_["flow"].to_numpy(dtype=float)
    found = flow - model.model_.errors_unscaled_
    ends = [min(0, found.min()), max(flow.max(), found.max())]
    ax.plot(ends, ends, color=MARK, linewidth=2, label="Equal")
    ax.plot(
        flow,
        found,
        color=DATA,
        alpha=0.6,
        linestyle="none",
        marker="o",
        markersize=5,
        label="Boreholes the model did not see",
    )
    ax.axvline(
        model.minimum_flow,
        color=FORBIDDEN,
        linestyle="--",
        linewidth=1,
        label="Minimum flow",
    )
    ax.set_xlabel("Measured flow")
    ax.set_ylabel("Predicted flow")
    return tidy(
        ax,
        f"Quality of the model, R2 = {model.score_:.2f}",
        below=-0.26,
        full=True,
    )
