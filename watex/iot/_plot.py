from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from ..exceptions import SurveyError
from ..plotting import (
    FORBIDDEN,
    MARK,
    data_color,
    fit_log_axis,
    new_axes,
    tidy,
)
from ..utils.validation import check_option, short
from ._watch import KINDS, NAMES, UNITS

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._correction import ProbeCorrection
    from ._network import StationNetwork
    from ._power import StationPower
    from ._review import AlertReview
    from ._watch import WaterWatch

COLORS = {
    "green": "#008a5a",
    "grey": "#8a8f98",
    "orange": "#f28e2b",
    "red": "#c2185b",
}


def _label(quantity: str) -> str:
    name = NAMES.get(quantity, quantity.replace("_", " "))
    name = name if quantity in NAMES else name.capitalize()
    unit = UNITS.get(quantity, "").strip()
    return f"{name} ({unit})" if unit else name


def _in_time(ax: Axes) -> None:
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _fit_values(ax: Axes, quantity: str, values: np.ndarray) -> None:
    """Take a logarithmic axis when the values need it."""
    good = values[np.isfinite(values)]
    kind = KINDS.get(quantity)
    if (kind is None or kind.relative) and good.size:
        good = good[good > 0]
        if good.size and good.max() > 8 * np.median(good):
            fit_log_axis(ax.yaxis, good)


def plot_watch(model: WaterWatch, name: str, ax: Axes | None) -> Axes:
    """Draw a probe, its limits and the alerts."""
    ax = new_axes(ax, (10, 4.2))
    table, alerts = model.data_, model.alerts_
    values = table[name].to_numpy(dtype=float)
    used = set()
    least = pd.Timedelta(
        (table["date"].iloc[-1] - table["date"].iloc[0]) / 300
    )
    for row in alerts.itertuples():
        word = {
            "red": "Limit passed",
            "orange": "Unusual change",
            "grey": "Value missing or doubtful",
        }[row.state]
        ax.axvspan(
            row.start,
            max(row.end, row.start + least),
            color=COLORS[row.state],
            alpha=0.3,
            linewidth=0,
            label=None if row.state in used else word,
        )
        used.add(row.state)
    ax.plot(
        table["date"],
        values,
        color=data_color(),
        linewidth=1.1,
        label="Measured",
    )
    shown = values
    low, high = model._limits.get(name, (-np.inf, np.inf))
    for k, end in enumerate((high, low)):
        if np.isfinite(end):
            shown = np.r_[shown, end]
            ax.axhline(
                end,
                color=FORBIDDEN,
                linestyle=":",
                linewidth=1.4,
                label="Your limits" if not k else None,
            )
    _fit_values(ax, name, shown)
    ax.set_xlim(table["date"].iloc[0], table["date"].iloc[-1])
    _in_time(ax)
    ax.set_ylabel(_label(name))
    place = f" of {model._site}" if model._site else ""
    title = (
        f"Water{place}: {model.orange_} orange, {model.red_} red and "
        f"{model.grey_} grey alerts"
    )
    return tidy(ax, title, below=None, columns=5)


def plot_correction(
    model: ProbeCorrection, name: str, ax: Axes | None
) -> Axes:
    """Draw a probe before and after, with the visits."""
    names = list(model.grades_.columns[1:])
    check_option(name, names, "sensor")
    ax = new_axes(ax, (10, 4.2))
    date = model.data_["date"]
    before = model.data_[name].to_numpy(dtype=float)
    ax.plot(date, before, color=MARK, linewidth=1.0, label="Measured")
    ax.plot(
        date,
        model.corrected_[name],
        color=data_color(),
        linewidth=1.1,
        label="Corrected",
    )
    part = model.errors_[model.errors_["quantity"] == name]
    for k, when in enumerate(part["date"]):
        ax.axvline(
            when,
            color="#444444",
            linestyle="--",
            linewidth=0.9,
            label=None if k else "Visit",
        )
    _fit_values(ax, name, before)
    _in_time(ax)
    ax.set_ylabel(_label(name))
    shares = model.ratings_.loc[name]
    best = shares.drop("open").idxmax()
    title = f"Correction by visits, mostly {best}"
    return tidy(ax, title, below=None)


def plot_review(model: AlertReview, ax: Axes | None) -> Axes:
    """Draw the events above the alerts."""
    ax = new_axes(ax, (10, 2.9))
    least = (model.period_[1] - model.period_[0]) / 250
    events, alerts = model.table_, model.alerts_
    rows = (
        (1, events[events["seen"]], "green", "Event seen"),
        (1, events[~events["seen"]], "red", "Event missed"),
        (0, alerts[alerts["event"] >= 0], "green", None),
        (0, alerts[alerts["event"] < 0], "orange", "False alert"),
    )
    for y, part, color, label in rows:
        for k, row in enumerate(part.itertuples()):
            ax.barh(
                y,
                max(row.end - row.start, least),
                0.55,
                left=row.start,
                color=COLORS[color],
                label=label if not k else None,
            )
    ax.set_xlim(*model.period_)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([0, 1], ["Alerts", "Events"])
    _in_time(ax)
    total = model.seen_ + model.missed_
    title = (
        f"{model.seen_} of {total} events seen, "
        f"{short(model.per_month_)} false alerts a month"
    )
    ax = tidy(ax, title, below=None)
    ax.grid(False)
    return ax


def plot_power(model: StationPower, ax: Axes | None) -> Axes:
    """Draw a bar for each part, the largest on top."""
    table = model.table_.sort_values("daily", kind="stable")
    ax = new_axes(ax, (8, 1.9 + 0.42 * len(table)))
    y = np.arange(len(table))
    ax.barh(
        y,
        table["daily"],
        0.6,
        color=data_color(),
        label="Energy in a day",
    )
    for place, row in zip(y, table.itertuples(), strict=True):
        ax.annotate(
            f"{row.share:.0f} %",
            (row.daily, place),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize="small",
        )
    ax.set_yticks(y, [str(n).capitalize() for n in table["name"]])
    ax.set_xlim(0, 1.12 * table["daily"].max())
    ax.set_xlabel("Energy (Wh per day)")
    title = (
        f"{short(model.daily_)} Wh per day, {model.lasts_:.0f} days "
        "without sun"
    )
    return tidy(ax, title, below=None)


def plot_network(model: StationNetwork, ax: Axes | None) -> Axes:
    """Draw the largest change that the first station saw."""
    if np.isnan(model.hours_):
        raise SurveyError(
            "The time between two stations is not known. Give `hours`."
        )
    ax = new_axes(ax, (10, 4.2))
    order = list(model.data_)
    late = np.r_[0.0, np.cumsum(model.reaches_["hours"])]
    first = model.data_[order[0]]
    values = first[model.quantity].astype(float)
    middle = first["date"][int(values.fillna(-np.inf).argmax())]
    colors = [data_color(), MARK, "#008a5a", "#6a4ce2", "#8a8f98"]
    seen = []
    for k, name in enumerate(order):
        table = model.data_[name]
        date = table["date"] - pd.to_timedelta(late[k], unit="h")
        near = (date - middle).abs() <= pd.Timedelta("3D")
        part = table[model.quantity][near].to_numpy(dtype=float)
        seen.append(part)
        ax.plot(
            date[near],
            part,
            color=colors[k % len(colors)],
            linewidth=1.4,
            label=f"{name}, {short(late[k])} h later" if k else name,
        )
    _fit_values(ax, model.quantity, np.concatenate(seen))
    _in_time(ax)
    ax.set_ylabel(_label(model.quantity))
    title = f"The same water at {len(order)} stations"
    return tidy(ax, title, below=None)
