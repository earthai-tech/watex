from __future__ import annotations

from typing import TYPE_CHECKING

from ...plotting import DATA, FORBIDDEN, MARK, new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._profiling import ResistivityProfiling


def plot_profile(model: ResistivityProfiling, ax: Axes | None) -> Axes:
    """Draw a fitted profile."""
    from ._profiling import _forbidden

    ax = new_axes(ax)
    data, zone = model.data_, model.zone_

    ax.axvspan(
        zone["station"].iloc[0],
        zone["station"].iloc[-1],
        color=DATA,
        alpha=0.12,
        linewidth=0,
        label=f"Anomaly, {model.power_:g} m wide",
    )
    ax.plot(
        data["station"],
        data["resistivity"],
        color=DATA,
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
        markerfacecolor=MARK,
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
            color=FORBIDDEN,
            label="No drilling",
        )
    ax.set_xlabel("Station (m)")
    ax.set_ylabel("Apparent resistivity (ohm.m)")
    return tidy(
        ax,
        f"Shape {model.shape_}, type {model.type_}, "
        f"sfi {model.sfi_:.2f}",
    )
