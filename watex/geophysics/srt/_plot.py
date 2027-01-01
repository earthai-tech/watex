from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...api.typing import ArrayLike, Stations
from ...plotting import (
    apply_look,
    data_color,
    new_axes,
    plot_section,
    section_levels,
)
from ...utils.validation import check_option

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._section import SRT

KINDS = ("section", "rays", "arrivals")
# More shots than this are not drawn one by one in the arrivals.
_SHOTS = 15


def draw(
    srt: SRT,
    kind: str,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
    stations: Stations,
) -> Axes:
    """Draw one view. See ``SRT.plot``."""
    check_option(kind, KINDS, "kind")
    name = title or srt._name
    if kind == "arrivals":
        return _draw_arrivals(srt, ax, name)
    table, blocks, mesh = srt.section_, srt.blocks_, srt.mesh_
    seen = table["seen"].to_numpy()
    if kind == "section":
        values = table["velocity"].to_numpy()
        label, text = (
            "Velocity (m/s)",
            f"Velocity, RMS {srt.misfit_:.1f} ms",
        )
    else:
        values = np.maximum(table["rays"].to_numpy(), 0.5)
        label, text = "Rays in each block", "Rays"
    if levels is None:
        levels = section_levels(values[seen])
    options = {}
    if np.ptp(mesh.elevation) > 0:
        options["ground"] = mesh.x, mesh.elevation
    side, row = np.meshgrid(blocks.x, blocks.depth)
    deep = srt._deepest()
    middle = table["x"].to_numpy()[: len(deep)]
    return plot_section(
        ax,
        table["x"].to_numpy(),
        table["depth"].to_numpy(),
        values,
        levels,
        label=label,
        title=f"{name}: {text}" if name else text,
        electrodes=srt.survey_.stations,
        note=f"Geophone spacing {srt.survey_.spacing:g} m",
        zone=(middle, deep),
        grid=(side, mesh.height(side, row)),
        stations=stations,
        **options,
    )


def _draw_arrivals(srt: SRT, ax: Axes | None, name: str) -> Axes:
    """Draw the times of some shots, with those of the section."""
    ax = new_axes(ax, (10, 4))
    data = srt.survey_.data.assign(found=srt.predicted_)
    shots = np.unique(data["shot"])
    pick = np.linspace(0, len(shots) - 1, min(len(shots), _SHOTS))
    for i, shot in enumerate(shots[pick.round().astype(int)]):
        one = data[data["shot"] == shot].sort_values("geophone")
        # The wave starts at the shot.
        place = np.append(one["geophone"], shot)
        order = np.argsort(place)
        ax.plot(
            place[order],
            np.append(one["found"], 0)[order],
            color="0.35",
            lw=0.9,
            label=None if i else "calculated",
        )
        ax.plot(
            one["geophone"],
            one["time"],
            "o",
            ms=3.5,
            color=data_color(),
            label=None if i else "measured",
        )
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("First arrival (ms)")
    ax.set_ylim(0, 1.12 * data["time"].max())
    ax.legend(
        frameon=False, fontsize="small", ncols=2, loc="upper center"
    )
    text = f"First arrivals, RMS {srt.misfit_:.1f} ms"
    if len(shots) > _SHOTS:
        text += f" ({_SHOTS} of {len(shots)} shots)"
    ax.set_title(
        f"{name}: {text}" if name else text,
        loc="left",
        fontsize="medium",
    )
    ax.spines[["top", "right"]].set_visible(False)
    return apply_look(ax)
