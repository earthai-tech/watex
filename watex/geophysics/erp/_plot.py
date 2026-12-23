from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib import patheffects

from ...exceptions import ValidationError
from ...plotting import (
    DATA,
    FORBIDDEN,
    MARK,
    new_axes,
    plot_map,
    tidy,
)
from ...utils.geo import to_utm
from ...utils.validation import check_option

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._map import ResistivityMap
    from ._profiling import ResistivityProfiling

_LABELS = {
    "resistivity": "Apparent resistivity (ohm.m)",
    "chargeability": "Chargeability (mV/V)",
}
_KIND_COLORS = {
    "conductive": "#0a3d56",
    "resistive": "#7a4b1e",
    "polarizable": "#d6389c",
    "weakly polarizable": "#4f7d2a",
}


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


def plot_axes(
    model: ResistivityMap,
    ax: Axes | None,
    color: str,
    kinds: Iterable[str],
    max_chance: float,
    options: dict[str, Any],
) -> Axes:
    """Draw a map of lines with its axes."""
    from ._map import KINDS, _forbidden

    data = model.data_
    kinds = [kinds] if isinstance(kinds, str) else list(kinds)
    for kind in kinds:
        check_option(kind, KINDS, "kinds")
    if f"{color}_smooth" not in data:
        known = [n[:-7] for n in data if n.endswith("_smooth")]
        raise ValidationError(
            f"`color` must be one of {known}, got {color!r}."
        )
    here = _with_plane(data)
    label = _LABELS[color]
    options = {
        "surface": True,
        "log": color == "resistivity",
        "line": "line",
        **options,
    }
    ax = plot_map(
        here.assign(**{label: here[f"{color}_smooth"]}),
        color=label,
        ax=ax,
        **options,
    )
    named = set()
    for number, points in _with_plane(model.points_).groupby("axis"):
        axis = model.axes_.loc[number]
        if axis["kind"] not in kinds:
            continue
        sure = axis["chance"] <= max_chance
        # Two axes at one place must both be seen.
        wide = 2.6 if "polarizable" in axis["kind"] else 5.0
        if not sure:
            wide /= 1.8
        text = f"{axis['kind'].capitalize()} axis"
        if not sure:
            text += f" (chance above {max_chance:g})"
        ax.plot(
            points["easting"],
            points["northing"],
            color=_KIND_COLORS[axis["kind"]],
            linewidth=wide,
            linestyle="-" if sure else "--",
            path_effects=[
                patheffects.withStroke(
                    linewidth=wide + 1.8, foreground="white"
                )
            ],
            label=text if text not in named else None,
            zorder=4,
        )
        named.add(text)
    if len(model.sites_) and "conductive" in kinds:
        sites = _with_plane(model.sites_)
        ax.plot(
            sites["easting"],
            sites["northing"],
            linestyle="none",
            marker="v",
            markersize=12,
            markerfacecolor=MARK,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label="Place to check",
            zorder=6,
        )
        for i, row in enumerate(sites.itertuples(), 1):
            ax.annotate(
                str(i),
                (row.easting, row.northing),
                (9, 5),
                textcoords="offset points",
                fontweight="bold",
                path_effects=[
                    patheffects.withStroke(
                        linewidth=3, foreground="white"
                    )
                ],
                zorder=7,
            )
    places, _ = _forbidden(model.constraints)
    if len(places):
        grid = data[["line", "station"]].to_numpy(float)
        nearest = [
            int(np.linalg.norm(grid - p, axis=1).argmin())
            for p in places
        ]
        ax.plot(
            here["easting"].iloc[nearest],
            here["northing"].iloc[nearest],
            linestyle="none",
            marker="x",
            markersize=9,
            markeredgewidth=2.5,
            color=FORBIDDEN,
            label="No drilling",
            zorder=6,
        )
    if not {"easting", "longitude"} & set(data):
        ax.set_xlabel("Line (m)")
        ax.set_ylabel("Station (m)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small", framealpha=0.9)
    return ax


def _with_plane(data: pd.DataFrame) -> pd.DataFrame:
    """Give coordinates in metres to a table."""
    if "easting" in data:
        return data
    if {"longitude", "latitude"} <= set(data):
        x, y, _ = to_utm(data["latitude"], data["longitude"])
        data = data.drop(columns=["longitude", "latitude"])
    else:
        x, y = data["line"], data["station"]
    return data.assign(easting=x, northing=y)
