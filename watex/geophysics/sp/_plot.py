from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from ...api.typing import ArrayLike, Stations
from ...plotting import (
    FORBIDDEN,
    MARK,
    data_color,
    new_axes,
    plot_section,
    section_levels,
    tidy,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ._profile import SelfPotential
    from ._section import SPSection

_POTENTIAL = "Self-potential (mV)"
# Sizes of the figure with both views (inches).
_WIDTH, _LEFT, _RIGHT = 10.0, 0.8, 0.2


def plot_profile(model: SelfPotential, ax: Axes | None) -> Axes:
    """Draw a profile and its simple sources."""
    ax = new_axes(ax, (8, 4.4))
    data = model.data_
    x = data["station"].to_numpy()
    good = data["weight"].to_numpy() >= 0.25
    _draw_points(ax, x[good], data["potential"][good])
    if not good.all():
        ax.plot(
            x[~good],
            data["potential"][~good],
            linestyle="none",
            marker="x",
            color=FORBIDDEN,
            label="Doubtful",
        )
    fine = np.linspace(x[0], x[-1], 500)
    curve = model._model(fine)
    ax.plot(fine, curve, color=MARK, linewidth=2, label="Model")
    ax.plot(
        x,
        data["drift"],
        color=FORBIDDEN,
        linewidth=1,
        linestyle="--",
        label="Drift",
    )
    for row in model.sources_.itertuples():
        top = float(np.interp(row.x, fine, curve))
        ax.axvline(row.x, color=MARK, linewidth=0.8, linestyle=":")
        ax.annotate(
            f"{row.shape}\n{row.depth:.0f} m deep",
            (row.x, top),
            xytext=(0, 9 if row.peak > 0 else -9),
            textcoords="offset points",
            ha="center",
            va="bottom" if row.peak > 0 else "top",
            fontsize="small",
        )
    ax.margins(y=0.2)  # Room for the names of the sources.
    ax.set_xlabel("Station (m)")
    ax.set_ylabel(_POTENTIAL)
    count = model.n_sources_
    title = (
        f"{count} source{'s' if count != 1 else ''}, misfit "
        f"{model.misfit_:.1f} mV"
    )
    return tidy(ax, title, below=-0.3)


def draw_section(
    model: SPSection,
    kind: str,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
    stations: Stations,
) -> Axes | Figure:
    """Draw the potentials, the currents, or both."""
    if kind == "profile":
        return _draw_potential(model, new_axes(ax, (10, 3)), title)
    if kind == "section":
        return _draw_currents(model, ax, levels, title, stations)
    fig = plt.figure(figsize=(_WIDTH, 8.0))
    wide = 1 - (_LEFT + _RIGHT) / _WIDTH
    top = fig.add_axes((_LEFT / _WIDTH, 0.71, wide, 0.24))
    low = fig.add_axes((_LEFT / _WIDTH, 0.17, wide, 0.32))
    _draw_potential(model, top, title)
    _draw_currents(model, low, levels, None, stations)
    x = model.data_["station"]
    side = 0.02 * np.ptp(x)
    top.set_xlim(x.min() - side, x.max() + side)
    low.set_xlim(x.min() - side, x.max() + side)
    return fig


def _draw_points(ax: Axes, x: ArrayLike, potential: ArrayLike) -> None:
    ax.plot(
        x,
        potential,
        linestyle="none",
        marker="o",
        markersize=5,
        color=data_color(),
        label="Measured",
    )


def _draw_potential(
    model: SPSection, ax: Axes, title: str | None
) -> Axes:
    data = model.data_
    _draw_points(ax, data["station"], data["potential"])
    ax.plot(
        data["station"],
        data["predicted"],
        color=MARK,
        linewidth=2,
        label="Calculated",
    )
    ax.set_xlabel("Distance (m)", fontsize="small")
    ax.set_ylabel(_POTENTIAL)
    text = f"Self-potential, misfit = {model.misfit_:.1f} mV"
    return tidy(ax, f"{title}: {text}" if title else text, below=-0.48)


def _draw_currents(
    model: SPSection,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
    stations: Stations,
) -> Axes:
    table, x = model.section_, model.data_["station"].to_numpy()
    source = table["source"].to_numpy()
    if levels is None:
        # The middle color is the same for no current at all.
        most = np.abs(section_levels(source, log=False)).max()
        levels = np.linspace(-most, most, 16)
    mesh = model.mesh_
    zone = (
        np.array([x[0], x[0], x[-1], x[-1]]),
        np.array([0, 1, 0, 1]) * table["depth"].max(),
    )
    ground = (mesh.x, mesh.elevation) if model._hills else None
    text = "Water leaves (blue) and arrives (red)"
    ax = plot_section(
        ax,
        table["x"].to_numpy(),
        table["depth"].to_numpy(),
        source,
        levels,
        label="Current source (µA/m³)",
        title=f"{title}: {text}" if title else text,
        electrodes=x,
        zone=zone,
        ground=ground,
        stations=stations,
    )
    for row in model.zones_.itertuples():
        height = 0.0 if ground is None else np.interp(row.x, *ground)
        ax.plot(
            row.x,
            height - row.depth,
            marker="^" if row.water == "arrives" else "v",
            markersize=11,
            markerfacecolor="white",
            markeredgecolor="#222222",
            zorder=6,
        )
    return ax
