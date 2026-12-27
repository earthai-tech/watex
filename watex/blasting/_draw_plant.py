"""Figures of the places of the plant, and of the shift of a map."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import new_axes, tidy
from ._draw_around import _load_picture

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._map_shift import MapShift
    from ._plant import PlantSites

_PARTS = {
    "crusher": "#c2255c",
    "stocks": "#e67700",
    "camp": "#1864ab",
}
_BLUE = "#15458f"


def draw_plant(
    plant: PlantSites, background: str | None, ax: Axes | None
) -> Axes:
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    ground, near = plant._ground, plant.near_
    half = ground.step / 2
    whole = (
        ground.x[0] - half,
        ground.x[-1] + half,
        ground.y[0] - half,
        ground.y[-1] + half,
    )
    limits = _find_limits(plant, whole)
    credits = [c for c in (near._credit, plant._credit) if c]
    wide = (limits[1] - limits[0]) / (limits[3] - limits[2])
    ax = new_axes(ax, (7.6, float(np.clip(7 / wide, 4, 9))))
    picture = _load_picture(near, background, limits)
    if picture is not None:
        from ..plotting._background import find_background

        credits.append(find_background(background, None).credit)
        ax.imshow(picture, extent=limits, zorder=0)
    else:
        light = LightSource(315, 45).hillshade(
            plant._smooth, vert_exag=4, dx=ground.step, dy=ground.step
        )
        ax.imshow(
            light,
            extent=whole,
            origin="lower",
            cmap="gray",
            vmin=-0.6,
            vmax=1,
            alpha=0.55,
            zorder=0,
        )
    table = near._table
    for kinds, color, width, label in (
        (["road"], "#7a5c3e", 1.4, "Road"),
        (["water"], "#1c7ed6", 1.4, "Water"),
        (["power line"], "#845ef7", 0.9, "Power line"),
    ):
        some = table[table["kind"].isin(kinds)]
        parts = [p for o in some["outline"] for p in o if len(p) > 1]
        if parts:
            ax.add_collection(
                LineCollection(
                    parts, colors=color, linewidths=width, zorder=2
                )
            )
            ax.plot([], [], color=color, lw=width, label=label)
    houses = table.loc[table["kind"] == "building", "outline"]
    if len(houses):
        spots = np.array([np.vstack(o).mean(axis=0) for o in houses])
        ax.plot(
            *spots.T,
            "s",
            color="#495057",
            ms=2.5,
            zorder=3,
            label="House",
        )
    ax.fill(
        *near._corners.T,
        facecolor="#ffffff",
        edgecolor="black",
        alpha=0.8,
        lw=1.8,
        zorder=4,
        label="Quarry",
    )
    first = True
    for _, way in plant.road_.groupby("part", sort=False):
        ax.plot(
            way["easting"],
            way["northing"],
            color="black",
            ls=(0, (4, 1.5)),
            lw=2,
            zorder=5,
            label="Way of the trucks" if first else None,
        )
        first = False
    for site in plant.sites_.itertuples():
        color, side = _PARTS[site.part], site.side
        ax.add_patch(
            Rectangle(
                (site.easting - side / 2, site.northing - side / 2),
                *(side, side),
                facecolor=color if site.place == 1 else "none",
                edgecolor=color,
                lw=1.8,
                alpha=0.9,
                zorder=6,
            )
        )
        ax.annotate(
            str(site.place),
            (site.easting + side / 2, site.northing + side / 2),
            xytext=(2, 1),
            textcoords="offset points",
            color=color,
            fontsize=10,
            fontweight="bold",
            zorder=7,
            bbox={
                "boxstyle": "round,pad=0.1",
                "fc": "white",
                "ec": "none",
                "alpha": 0.75,
            },
        )
    for part in plant.sites_["part"].unique():
        ax.plot(
            [], [], "s", color=_PARTS[part], label=part.capitalize()
        )
    ax.set_xlim(limits[:2])
    ax.set_ylim(limits[2:])
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(style="plain", useOffset=False)
    if credits:
        ax.text(
            *(1, 1.01),
            "\n".join(credits),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6,
            color="#666666",
        )
    tidy(ax, "", below=None)
    # Six digits need room.
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.grid(False)
    return ax


def _find_limits(plant: PlantSites, whole: tuple) -> tuple:
    """Return what to show: the plant, its road and the quarry."""
    spots = [plant.near_._corners]
    for table in (plant.sites_, plant.road_):
        spots.append(table[["easting", "northing"]].to_numpy(float))
    spots = np.vstack(spots)
    low, high = spots.min(axis=0), spots.max(axis=0)
    more = max(0.2 * (high - low).max(), 250.0)
    # A square map keeps its size in any window.
    more = more + ((high - low).max() - (high - low)) / 2
    return (
        max(low[0] - more[0], whole[0]),
        min(high[0] + more[0], whole[1]),
        max(low[1] - more[1], whole[2]),
        min(high[1] + more[1], whole[3]),
    )


def draw_shift(found: MapShift, ax: Axes | None) -> Axes:
    from matplotlib.patches import Circle

    ax = new_axes(ax, (6.0, 5.6))
    table = found.marks_
    gap = (
        table[["easting", "northing"]].to_numpy()
        - table[["map_easting", "map_northing"]].to_numpy()
    )
    good = (table["status"] == "good").to_numpy()
    for some, color, label in (
        (good, "#2b8a3e", "Good mark"),
        (~good, "#c92a2a", "Measure again"),
    ):
        if some.any():
            ax.plot(*gap[some].T, "o", color=color, label=label)
    # The good marks are close together: their names would mix.
    for name, spot in zip(
        table["name"][~good], gap[~good], strict=True
    ):
        ax.annotate(
            name, spot, xytext=(5, 4), textcoords="offset points"
        )
    ax.annotate(
        "",
        found.shift_,
        (0, 0),
        arrowprops={"arrowstyle": "->", "color": _BLUE, "lw": 2},
    )
    ax.add_patch(
        Circle(
            found.shift_,
            # 95 in 100 on two directions.
            2.45 * found.shift_error_,
            facecolor=_BLUE,
            alpha=0.18,
        )
    )
    ax.plot([], [], color=_BLUE, lw=2, label="Shift of the map")
    ax.axhline(0, color="#8a8f98", lw=0.8)
    ax.axvline(0, color="#8a8f98", lw=0.8)
    far = 1.25 * max(np.abs(gap).max(), 10.0)
    ax.set_xlim(-far, far)
    ax.set_ylim(-far, far)
    ax.set_aspect("equal")
    ax.set_xlabel("To the east (m)")
    ax.set_ylabel("To the north (m)")
    return tidy(ax, "", below=-0.16, columns=3)
