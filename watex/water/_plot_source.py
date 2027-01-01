from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.dates as mdates
import numpy as np

from ..exceptions import SurveyError
from ..plotting import (
    FORBIDDEN,
    MARK,
    data_color,
    fit_log_axis,
    new_axes,
    tidy,
)
from ..utils.validation import short
from ._source import names_of

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._irrigation import IrrigationPlan
    from ._source import WaterSource

_PLAN, _OVER = "#008a5a", "#c2185b"
_WITHOUT = ("ph", "e_coli")
_UNITS = {
    "conductivity": "µS/cm",
    "turbidity": "NTU",
    "e_coli": "counts in 100 mL",
    "ph": "",
}


def plot_source(model: WaterSource, ax: Axes | None) -> Axes:
    """Draw each substance divided by its limit."""
    table = model.table_
    table = table[
        table["limit"].gt(0) & ~table["substance"].isin(_WITHOUT)
    ]
    if table.empty:
        raise SurveyError(
            "No substance of your file has a limit to compare with."
        )
    worst = table[["highest", "design", "median"]].max(axis=1)
    table = table.loc[(worst / table["limit"]).sort_values().index]
    y = np.arange(len(table))
    ax = new_axes(ax, (8, 1.9 + 0.34 * len(table)))
    ax.axvline(1, color=FORBIDDEN, linewidth=1.5, label="Limit")
    values = {
        n: (table[n] / table["limit"]).to_numpy(dtype=float)
        for n in ("median", "highest", "design")
    }
    ax.hlines(
        y, values["median"], values["design"], color="#a9b7c6", lw=1.4
    )
    for name, marker, color, label in (
        ("median", "o", data_color(), "Usual sample"),
        ("highest", "^", MARK, "Highest sample"),
        ("design", "D", _PLAN, "Value to plan for"),
    ):
        ax.plot(
            values[name],
            y,
            linestyle="none",
            marker=marker,
            markersize=8,
            markeredgecolor="white",
            color=color,
            label=label,
        )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter("{x:g}")
    ax.set_yticks(y, names_of(table["substance"]))
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.set_xlabel("Value divided by its limit")
    title = f"{model.samples_} samples against the limits"
    tidy(ax, title, below=None)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    return ax


def plot_substance(
    model: WaterSource, substance: str, ax: Axes | None
) -> Axes:
    """Draw the samples of one substance in time."""
    frame = model.data_
    line = model.table_.set_index("substance").loc[substance]
    values = frame[substance].to_numpy(dtype=float)
    dated = "date" in frame
    x = frame["date"] if dated else np.arange(1, len(frame) + 1)
    under = np.zeros(len(values), dtype=bool)
    under[list(frame.attrs["below"].get(substance, {}))] = True
    ax = new_axes(ax, (7.5, 4.4))
    base = {
        "marker": "o",
        "markersize": 8,
        "color": data_color(),
        "markeredgecolor": "white",
        "linestyle": "none",
    }
    ax.plot(x[~under], values[~under], label="Samples", **base)
    if under.any():
        ax.plot(
            x[under],
            2 * values[under],
            label="Under the detection limit",
            **{**base, "marker": "v", "color": "#a9b7c6"},
        )
    unit = _UNITS.get(substance, "mg/L")
    marks = [
        (line["limit"], FORBIDDEN, "--", "Limit"),
        (line["design"], _PLAN, "-", "Value to plan for"),
    ]
    shown = [v for v in values if v > 0]
    for value, color, style, label in marks:
        if np.isfinite(value) and value > 0:
            text = f"{label}, {short(value)} {unit}".rstrip()
            ax.axhline(
                value, color=color, ls=style, lw=1.6, label=text
            )
            shown.append(value)
    if substance != "ph" and min(shown) * 8 < max(shown):
        fit_log_axis(ax.yaxis, np.asarray(shown))
    if dated:
        ticks = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(ticks)
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(ticks)
        )
    else:
        ax.set_xlabel("Sample")
    name = names_of([substance])[0]
    name = name[0].upper() + name[1:] if substance != "ph" else name
    ax.set_ylabel(f"{name} ({unit})" if unit else name)
    return tidy(ax, f"{name}: {line['status']}", below=None)


def plot_irrigation(model: IrrigationPlan, ax: Axes | None) -> Axes:
    """Draw each metal divided by its usual limit."""
    table = model.table_
    table = table[table["value"] > 0]
    if table.empty:
        raise SurveyError(
            "Your water has no metal with a limit for irrigation."
        )
    ratio = table["value"] / table["limit"]
    order = np.argsort(ratio.to_numpy())
    table, ratio = table.iloc[order], ratio.iloc[order].to_numpy()
    y = np.arange(len(table))
    ax = new_axes(ax, (8, 1.9 + 0.34 * len(table)))
    over = table["status"].eq("above the limit").to_numpy()
    ax.hlines(y, ratio.min() / 2, ratio, color="#d5dbe2", linewidth=2)
    for mask, color, label in (
        (~over, _PLAN, "Within the limit"),
        (over, _OVER, "Above the limit"),
    ):
        if mask.any():
            ax.plot(
                ratio[mask],
                y[mask],
                "o",
                color=color,
                markersize=9,
                markeredgecolor="white",
                label=label,
            )
    ax.axvline(1, color="#444444", linewidth=1.2, label="Usual limit")
    factor = float((table["adjusted"] / table["limit"]).iloc[0])
    if factor < 1:
        ax.axvline(
            factor,
            color=_OVER,
            linestyle="--",
            linewidth=1.5,
            label=f"Limit for {model.depth_:.0f} mm in a year",
        )
    ax.set_xscale("log")
    ax.set_xlim(ratio.min() / 2, max(ratio.max(), 1) * 2)
    ax.xaxis.set_major_formatter("{x:g}")
    ax.set_yticks(y, names_of(list(table["substance"])))
    ax.set_xlabel("Value divided by its usual limit")
    title = f"{model.area_:.2g} ha: {model.status_}"
    return tidy(ax, title, below=None, columns=4)
