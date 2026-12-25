from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib import patheffects

from ...exceptions import ValidationError
from ...plotting import (
    FORBIDDEN,
    MARK,
    apply_look,
    data_color,
    fit_profile_axis,
    new_axes,
    plain_axes,
    plot_map,
    points_style,
    tidy,
)
from ...utils.geo import to_utm
from ...utils.validation import check_option
from ._line import check_line, make_line

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._map import ResistivityMap
    from ._profiling import ResistivityProfiling
    from ._reading import ProfileInterpretation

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


def plot_profile(
    model: ResistivityProfiling,
    ax: Axes | None,
    line: tuple[bool | int, str | None, str],
    axis_color: str | Mapping[str, str] | None,
    yscale: str | None = None,
) -> Axes:
    """Draw a fitted profile."""
    check_line(*line[:2])
    ax = new_axes(ax)
    data, zone = model.data_, model.zone_

    ax.axvspan(
        zone["station"].iloc[0],
        zone["station"].iloc[-1],
        color=data_color(),
        alpha=0.12,
        linewidth=0,
        label=f"Anomaly, {model.power_:g} m wide",
    )
    draw_line(data, ax, line)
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
        zorder=5,
    )
    _draw_forbidden(model, ax)
    return _finish(
        ax,
        data,
        f"Shape {model.shape_}, type {model.type_}, "
        f"sfi {model.sfi_:.2f}",
        axis_color,
        yscale,
    )


def plot_reading(
    found: ProfileInterpretation,
    ax: Axes | None,
    line: tuple[bool | int, str | None, str],
    axis_color: str | Mapping[str, str] | None,
    yscale: str | None = None,
) -> Axes:
    """Draw a profile with all its anomalies and its zones."""
    check_line(*line[:2])
    ax = new_axes(ax, (9, 4.4))
    data = found._model.data_
    named = set()
    for i, row in found.anomalies.iterrows():
        text = "Anomaly" if row["free"] else "Anomaly, no drilling"
        ax.axvspan(
            row["start"],
            row["end"],
            color=data_color() if row["free"] else FORBIDDEN,
            alpha=0.24 if i == 1 else 0.13,
            linewidth=0,
            label=None if text in named else text,
        )
        named.add(text)
    edges = [found.zones["start"].iloc[0], *found.zones["end"]]
    ax.stairs(
        found.zones["resistivity"],
        edges,
        baseline=None,
        color=MARK,
        linewidth=2,
        label="Level of each zone",
    )
    ax.axhline(
        found.background,
        color=FORBIDDEN,
        linestyle="--",
        linewidth=1.3,
        label="Background (median)",
    )
    draw_line(data, ax, line)
    for i, row in found.anomalies.iterrows():
        ax.annotate(
            str(i),
            (row["station"], row["resistivity"]),
            (0, -15),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize="small",
            fontweight="bold",
            color="white",
            bbox={
                "boxstyle": "circle,pad=0.25",
                "fc": MARK if row["free"] else FORBIDDEN,
                "ec": "white",
            },
            zorder=6,
        )
    _draw_forbidden(found._model, ax, 0.95)
    count, zones = len(found.anomalies), len(found.zones)
    title = f"{count} {'anomaly' if count == 1 else 'anomalies'}, "
    title += f"{zones} {'zone' if zones == 1 else 'zones'}"
    ax = _finish(ax, data, title, axis_color, yscale)
    # Room for the numbers under the lows.
    low, high = ax.get_ylim()
    if ax.get_yscale() == "log":
        ax.set_ylim(low * (low / high) ** 0.09, high)
    else:
        ax.set_ylim(low - 0.09 * (high - low), high)
    return ax


def draw_line(
    data: pd.DataFrame,
    ax: Axes,
    line: tuple[bool | int, str | None, str],
) -> None:
    smooth, color, style = line
    station = data["station"].to_numpy(float)
    values = data["resistivity"].to_numpy(float)
    options = {
        "color": data_color() if color is None else color,
        "linewidth": 2,
        "linestyle": style,
    }
    points = points_style(
        {
            "color": options["color"],
            "marker": "o",
            "markersize": 5,
            "markeredgecolor": "white",
            "markeredgewidth": 0.5,
            "label": "Apparent resistivity",
            "zorder": 4,
        }
    )
    if smooth is not False:
        text = "Smooth line"
        if smooth is not True:
            text += f", {smooth} stations"
        if style != "none":
            ax.plot(
                *make_line(station, values, smooth),
                label=text,
                zorder=3.5,
                **options,
            )
        options["linestyle"] = "none"
    ax.plot(station, values, **{**options, **points})


def _draw_forbidden(
    model: ResistivityProfiling, ax: Axes, height: float = 0.03
) -> None:
    from ._profiling import _forbidden

    places, _ = _forbidden(model.constraints)
    if places.size:
        ax.plot(
            places,
            [height] * len(places),
            transform=ax.get_xaxis_transform(),
            linestyle="none",
            marker="x",
            markersize=8,
            markeredgewidth=2,
            color=FORBIDDEN,
            label="No drilling",
        )


def _finish(
    ax: Axes,
    data: pd.DataFrame,
    title: str,
    axis_color: str | Mapping[str, str] | None,
    yscale: str | None,
) -> Axes:
    fit_profile_axis(ax, data["resistivity"], yscale)
    ax.set_xlabel("Station (m)")
    ax.set_ylabel("Apparent resistivity (ohm.m)")
    tidy(ax, title, full=True, look=False)
    return plain_axes(ax, "light", axis_color)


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
    return apply_look(ax)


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
