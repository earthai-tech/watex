from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._profiling import ResistivityProfiling

_LINE = "#257de0"
_STATION = "#f47230"
_FORBIDDEN = "#666666"
_GRID = "#e7e7e7"


def plot_profile(model: ResistivityProfiling, ax: Axes | None) -> Axes:
    """Draw a fitted profile."""
    from ._profiling import _forbidden

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    data, zone = model.data_, model.zone_

    ax.axvspan(
        zone["station"].iloc[0],
        zone["station"].iloc[-1],
        color=_LINE,
        alpha=0.12,
        linewidth=0,
        label=f"Anomaly, {model.power_:g} m wide",
    )
    ax.plot(
        data["station"],
        data["resistivity"],
        color=_LINE,
        linewidth=2,
        marker="o",
        markersize=4,
        label="Apparent resistivity",
    )
    ax.plot(
        model.station_,
        model.resistivity_,
        linestyle="none",
        marker="v",
        markersize=11,
        markerfacecolor=_STATION,
        markeredgecolor="white",
        markeredgewidth=1.5,
        label=f"Drilling station, {model.station_:g} m",
    )
    places, _ = _forbidden(model.constraints)
    if places.size:
        ax.plot(
            places,
            [0.03] * len(places),
            transform=ax.get_xaxis_transform(),
            linestyle="none",
            marker="x",
            markersize=8,
            markeredgewidth=2,
            color=_FORBIDDEN,
            label="No drilling",
        )
    ax.set_xlabel("Station (m)")
    ax.set_ylabel("Apparent resistivity (ohm.m)")
    ax.set_title(
        f"Shape {model.shape_}, type {model.type_}, "
        f"sfi {model.sfi_:.2f}",
        loc="left",
    )
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, -0.32),
        ncols=4,
        frameon=False,
        fontsize="small",
    )
    return ax
