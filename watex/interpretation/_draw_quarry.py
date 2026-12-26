"""Figures of a quarry: its map, and what the boreholes bring."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import new_axes, tidy
from ._block import edges

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes

    from ._quarry import QuarryEstimate

_BLUE, _GREY = "#15458f", "#8a8f98"


def draw_map(
    quarry: QuarryEstimate,
    ax: Axes | None,
    proposed: pd.DataFrame | None = None,
) -> Axes:
    block = quarry.block_
    side = block.cell[0]
    x, y = edges(block.easting, side), edges(block.northing, side)
    ax = new_axes(ax, (8.2, 6.4))
    drawn = ax.pcolormesh(x, y, quarry.top_, cmap="YlOrBr_r")
    bar = ax.figure.colorbar(drawn, ax=ax, shrink=0.8, pad=0.03)
    bar.set_label("Depth of the good rock (m)")
    pit = np.nan_to_num(quarry.pit_)
    rock = np.nan_to_num(np.maximum(pit - quarry.top_, 0))
    if 0 < (rock > 0).mean() < 1:
        ax.contour(
            *(block.easting, block.northing, rock > 0),
            levels=[0.5],
            colors=_BLUE,
            linewidths=1.8,
        )
        ax.plot([], [], color=_BLUE, lw=1.8, label="Rock in the pit")
    for i, sheet in enumerate(block.sheets.values()):
        ax.plot(
            *sheet.place.T,
            color="#333333",
            lw=0.9,
            ls="--",
            label=None if i else "Lines",
        )
    corners = quarry._site.permit
    if corners is not None:
        ring = np.vstack([corners, corners[:1]])
        ax.plot(*ring.T, color="black", lw=1.6, label="Permit")
    holes = quarry._site.holes
    if holes is not None:
        place = quarry._site.place[holes.column]
        met = np.isfinite(holes.top)
        for some, name, color in (
            (met, "Boreholes with rock", _BLUE),
            (~met, "Boreholes without rock", "white"),
        ):
            if some.any():
                ax.plot(
                    *place[some].T,
                    "o",
                    ms=8,
                    mfc=color,
                    mec="black",
                    label=name,
                    zorder=5,
                )
    if proposed is not None and len(proposed):
        first = int(proposed["boreholes"].iloc[0])
        ax.plot(
            *(proposed["easting"], proposed["northing"]),
            "o",
            ms=13,
            mfc="#c92a2a",
            mec="white",
            label="Boreholes to drill, in order",
            zorder=6,
        )
        for hole in proposed.itertuples():
            ax.annotate(
                f"{hole.boreholes - first + 1}",
                (hole.easting, hole.northing),
                ha="center",
                va="center",
                color="white",
                fontsize="small",
                zorder=7,
            )
    ax.set(xlabel="Easting (m)", ylabel="Northing (m)")
    ax.set_aspect("equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    return tidy(ax, _title(quarry), below=-0.24, columns=3)


def _title(quarry: QuarryEstimate) -> str:
    low, high = (
        f"{_round(v):,.0f}"
        for v in (quarry.volume_low_, quarry.volume_high_)
    )
    return f"Rock of the quarry: {low} to {high} m³"


def _round(value: float) -> float:
    """Keep two digits: a range does not have more."""
    if value <= 0:
        return 0.0
    size = 10 ** (np.floor(np.log10(value)) - 1)
    return float(np.round(value / size) * size)


def draw_range(quarry: QuarryEstimate, ax: Axes | None) -> Axes:
    table = quarry.plan_boreholes()
    ax = new_axes(ax, (8.0, 4.8))
    share = 100 * table["range"]
    count = table["boreholes"]
    ends = 100 * (
        table[["volume_low", "volume_high"]] / quarry.volume_ - 1
    )
    done = ~table["planned"]
    last = int(done.sum()) - 1
    for part, color, name in (
        (slice(0, last + 1), _BLUE, "Boreholes drilled"),
        (slice(last, None), _GREY, "Boreholes to drill"),
    ):
        ax.fill_between(
            count[part],
            ends["volume_low"][part],
            ends["volume_high"][part],
            color=color,
            alpha=0.18,
            lw=0,
        )
        style = "-" if color == _BLUE else "--"
        for side in ends:
            ax.plot(
                count[part],
                ends[side][part],
                style,
                color=color,
                marker="o",
                ms=5,
                label=name if side == "volume_low" else None,
            )
    ax.axhline(0, color="black", lw=0.8)
    for n, high, value in zip(
        count, ends["volume_high"], share, strict=True
    ):
        ax.annotate(
            f"±{value:.0f} %",
            (n, high),
            (0, 8),
            textcoords="offset points",
            ha="center",
            bbox={"fc": "white", "ec": "none", "pad": 0.6},
        )
    top = max(float(ends["volume_high"].max()), 1.0)
    ax.set_ylim(min(ends["volume_low"].min(), 0) * 1.1, top * 1.18)
    ax.set_xticks(count)
    ax.set(
        xlabel="Number of boreholes",
        ylabel="Volume, from the middle estimate (%)",
    )
    return tidy(ax, "What the boreholes bring to the range")
