"""Figures of the budget between stations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from ..plotting._frame import apply_look
from ..plotting._look import INK, PALETTE, QUIET, Look
from ._plot import _HATCH, _month_or_year, _unit, draw_interval, short
from ._plot_quality import _mass

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._budget import FluxBudget

_OTHERS = "#b5b5b5"
_LAST = {
    "balanced": "Not explained",
    "storage": "Stored on the way",
    "other inputs": "Other inputs",
}


def _scale(budget: FluxBudget, largest: float) -> tuple[str, float]:
    return (_unit if budget.unit_ == "t" else _mass)(largest)


def _label(budget: FluxBudget, unit: str, look: Look) -> str:
    if budget.substance_ is None:
        what = look.say("Suspended matter")
    else:
        what = look.name(budget.substance_)
    return f"{what[0].upper()}{what[1:]} ({look.say(unit)})"


def _by_size(budget: FluxBudget) -> list[str]:
    names = budget.table_["load"].drop(budget.name_)
    return list(names.sort_values(ascending=False).index)


def _layers(
    budget: FluxBudget, table: pd.DataFrame, look: Look
) -> dict[str, tuple[pd.Series, str]]:
    """Return the inputs, the largest first, with their colors.

    More than seven colors cannot be told apart, so the smallest
    inputs are joined.
    """
    names = _by_size(budget)
    most = len(PALETTE)
    kept = names if len(names) <= most else names[: most - 1]
    colors = _colors(budget, kept, look)
    out = {look.name(n): (table[n], colors[n]) for n in kept}
    rest = names[len(kept) :]
    if rest:
        out[look.say("{n} others", n=len(rest))] = (
            table[rest].sum(axis=1),
            _OTHERS,
        )
    return out


def _colors(
    budget: FluxBudget, names: list[str], look: Look
) -> dict[str, str]:
    """Give an input the same color in all the figures.

    The order is that of the files, because the largest input of the
    matter may be the smallest one of the lead.
    """
    every = [n for n in budget._inputs if n in names]
    return look.color_of(every)


def _headline(budget: FluxBudget, look: Look) -> str:
    part = 100 * budget.balance_ / budget.outlet_
    if budget.status_ == "balanced":
        text = look.say(
            "What enters equals what leaves, within the errors"
        )
    elif budget.status_ == "storage":
        text = look.say(
            "{p:.0f}% of the load of the outlet stays between the "
            "stations",
            p=-part,
        )
    else:
        text = look.say(
            "The inputs do not explain {p:.0f}% of the load of the "
            "outlet",
            p=part,
        )
    return look.heading(text)


def _stack_inputs(
    ax: Axes,
    x: np.ndarray,
    layers: dict[str, tuple[np.ndarray, str]],
    width: float,
    look: Look,
    text: Any,
) -> np.ndarray:
    """Draw the inputs one above the other, and return the top."""
    whole = sum(np.nan_to_num(v) for v, _ in layers.values())
    bottom = np.zeros(len(x))
    for name, (load, color) in layers.items():
        load = np.nan_to_num(load)
        ax.bar(
            x,
            load,
            width,
            bottom=bottom,
            color=color,
            edgecolor="white",
            linewidth=1.2,
            label=name,
        )
        for k in np.flatnonzero(load > 0.09 * np.nanmax(whole)):
            if look.numbers and len(x) <= 14:
                ax.annotate(
                    text(load[k]),
                    (x[k], bottom[k] + load[k] / 2),
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=look.font_size * 0.8,
                )
        bottom += load
    return bottom


def plot_years(
    budget: FluxBudget, ax: Axes | None, look: Look
) -> Axes:
    table = budget.by("year")
    name = budget.name_
    draws = budget._draws[name]
    years = len(table)
    ax = look.one(ax, (max(8.5, 0.85 * years + 3.5), 5.4))
    # The mean of all the years stands apart, at the right.
    mean = years > 1
    x = np.r_[np.arange(years), [years + 0.4]][: years + mean]
    # Only the errors of the whole outlet are known here.
    low, high = np.quantile(draws.sum(axis=1), (0.05, 0.95))
    low, high = low / budget.outlet_, high / budget.outlet_

    def add_mean(values: Any) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return np.r_[values, values.mean()] if mean else values

    outlet = add_mean(table[name])
    inputs = add_mean(table["inputs"])
    unit, scale = _scale(budget, max(outlet.max(), inputs.max()))
    layers = {
        key: (add_mean(load) / scale, color)
        for key, (load, color) in _layers(budget, table, look).items()
    }
    top = _stack_inputs(ax, x - 0.09, layers, 0.6, look, short)
    outlet = outlet / scale
    # Beside the bar, so that its numbers stay readable.
    side = x + 0.33
    draw_interval(ax, side, outlet, outlet * low, outlet * high, look)
    ax.plot(
        side,
        outlet,
        ls="",
        marker="D",
        ms=9,
        color=look.color("outlet"),
        mec="white",
        mew=1.5,
        label=look.say("{n}, downstream", n=look.name(name)),
        zorder=6,
    )
    labels = _month_or_year(look, table.index)
    if mean:
        labels.append(look.say("Mean"))
        ax.axvline(years - 0.3, color="#b8bec6", lw=1)
    ax.set_xticks(x, labels)
    if years > 8:
        ax.tick_params(axis="x", rotation=45)
    ax.set_ylim(0, 1.1 * max(top.max(), (outlet * high).max()))
    ax.set_ylabel(_label(budget, unit, look))
    return look.finish(
        ax,
        _headline(budget, look),
        grid="y",
        drop=70 if years > 8 else 40,
    )


def plot_months(
    budget: FluxBudget, ax: Axes | None, look: Look
) -> Axes:
    table = budget.by("month of the year")
    above = None
    if ax is None:
        _, (above, ax) = look.stack((1.1, 1), (10, 7), sharex=True)
    x = np.arange(len(table))
    layers = _layers(budget, table, look)
    whole = table["inputs"].where(table["inputs"] > 0).to_numpy()
    _stack_inputs(
        ax,
        x,
        {
            n: (100 * v.to_numpy() / whole, c)
            for n, (v, c) in layers.items()
        },
        0.8,
        look,
        lambda v: f"{v:.0f}",
    )
    ax.set_xticks(x, _month_or_year(look, table.index))
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylabel(look.say("Part of the inputs"))
    title = look.heading(look.say("Part of each input in each month"))
    if above is not None:
        outlet = table[budget.name_].to_numpy()
        # Several years pass in each month, so show their mean.
        years = max(1.0, budget.days_ / 365.25)
        largest = max(table["inputs"].max(), outlet.max()) / years
        unit, scale = _scale(budget, largest)
        _stack_inputs(
            above,
            x - 0.08,
            {
                n: (v.to_numpy() / scale / years, c)
                for n, (v, c) in layers.items()
            },
            0.64,
            look,
            short,
        )
        (mark,) = above.plot(
            x + 0.36,
            outlet / scale / years,
            ls="",
            marker="D",
            ms=8,
            color=look.color("outlet"),
            mec="white",
            mew=1.4,
            label=look.say(
                "{n}, downstream", n=look.name(budget.name_)
            ),
        )
        above.set_ylim(0, 1.1 * largest / scale)
        above.set_ylabel(_label(budget, unit, look))
        look.finish(
            above,
            look.heading(look.say("Mean load of each month")),
            legend=False,
            grid="y",
        )
        look.mark((above, ax))
        title = title if look.title is None else ""
        handles = ax.get_legend_handles_labels()[0]
        return look.finish(
            ax, title, grid="y", handles=[mark, *handles]
        )
    return look.finish(ax, title, grid="y")


def plot_share(
    budget: FluxBudget, ax: Axes | None, look: Look
) -> Axes:
    names = _by_size(budget)
    rows = budget.table_.loc[names]
    ax = look.one(ax, (9, 1.7 + 0.55 * (len(rows) + 1)))
    share = rows["share"].to_numpy()
    outlet = budget._draws[budget.name_].sum(axis=1)
    inputs = sum(budget._draws[n].sum(axis=1) for n in names)
    rest = 100 * budget.balance_ / budget.outlet_
    low, high = np.quantile(100 * (1 - inputs / outlet), (0.05, 0.95))
    values = np.r_[share, rest]
    lows = np.r_[rows["share_low"], low]
    highs = np.r_[rows["share_high"], high]
    loads = np.r_[rows["load"], abs(budget.balance_)]
    unit, scale = _scale(budget, loads.max())
    y = np.arange(len(values))
    shown = names[: len(PALETTE)]
    known = _colors(budget, shown, look)
    colors = [known.get(n, _OTHERS) for n in names]
    ax.barh(y[:-1], share, 0.62, color=colors)
    ax.barh(
        y[-1],
        rest,
        0.62,
        color=_OTHERS,
        edgecolor="white",
        hatch=_HATCH,
        lw=0,
    )
    ax.errorbar(
        values,
        y,
        xerr=np.fmax([values - lows, highs - values], 0),
        fmt="none",
        ecolor=INK,
        elinewidth=1.3,
        capsize=4,
        label=look.say("90% interval"),
    )
    ax.set_yticks(
        y,
        [*map(look.name, names), look.say(_LAST[budget.status_])],
    )
    ax.tick_params(axis="y", length=0)
    if look.numbers:
        for place, value in enumerate(values):
            ax.annotate(
                f"{abs(value):.0f}%   "
                f"{short(loads[place] / scale)} {look.say(unit)}",
                (max(highs[place], 0), place),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
            )
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(min(0, 1.1 * lows.min()), 1.3 * highs.max())
    ax.invert_yaxis()
    station = look.name(budget.name_)
    ax.set_xlabel(look.say("Part of the load of {n} (%)", n=station))
    title = look.heading(
        look.say("Part of each input in the load of {n}", n=station)
    )
    return look.finish(ax, title, grid="x")


def plot_ring(budget: FluxBudget, ax: Axes | None, look: Look) -> Axes:
    """Draw the parts of the inputs as a ring, with their loads."""
    ax = look.one(ax, (8, 5.6))
    row = budget.table_["load"].to_frame().T
    layers = _layers(budget, row, look)
    loads = np.array([v.iloc[0] for v, _ in layers.values()])
    colors = [c for _, c in layers.values()]
    years = max(budget.days_ / 365.25, 1e-9)
    unit, scale = _scale(budget, budget.inputs_ / years)
    wedges = ax.pie(
        loads,
        colors=colors,
        startangle=90,
        counterclock=False,
        radius=1,
        wedgeprops={
            "width": 0.4,
            "edgecolor": "white",
            "linewidth": 2,
        },
    )[0]
    for wedge, name, load in zip(wedges, layers, loads, strict=True):
        part = 100 * load / loads.sum()
        angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        side = np.array([np.cos(angle), np.sin(angle)])
        text = f"{name}  {part:.0f}%"
        if look.numbers:
            text += "\n" + look.say(
                "{v} {u} a year",
                v=short(load / scale / years),
                u=look.say(unit),
            )
        ax.annotate(
            text,
            side,
            xytext=1.22 * side,
            ha="left" if side[0] >= 0 else "right",
            va="center",
            arrowprops={"arrowstyle": "-", "color": QUIET, "lw": 0.9},
        )
    ax.annotate(
        look.say("Inputs")
        + f"\n{short(loads.sum() / scale / years)} "
        + look.say(unit)
        + f"\n\n{look.name(budget.name_)}\n"
        + f"{short(budget.outlet_ / scale / years)} {look.say(unit)}",
        (0, 0),
        ha="center",
        va="center",
        color=INK,
        fontweight="bold",
    )
    ax.set(xlim=(-1.9, 1.9), ylim=(-1.25, 1.25), aspect="equal")
    title = look.heading(
        look.say("Part of each input, mean of a year")
    )
    ax.set_title(title, loc="left")
    return apply_look(ax, frame=False, grid=False)


def plot_river(
    budget: FluxBudget, ax: Axes | None, look: Look
) -> Axes:
    """Draw the inputs as branches that join the river.

    The width of a branch is its load, and the order is that of the
    stations that were given.
    """
    ax = look.one(ax, (11, 5.6))
    names = budget._inputs
    outlet, balance = budget.outlet_, budget.balance_
    whole = max(budget.inputs_, outlet)
    years = max(budget.days_ / 365.25, 1e-9)
    unit, scale = _scale(budget, whole / years)

    def words(name: str, load: float) -> str:
        return (
            f"{name}\n"
            + look.say(
                "{v} {u} a year",
                v=short(load / scale / years),
                u=look.say(unit),
            )
            + f", {100 * load / outlet:.0f}%"
        )

    known = _colors(budget, _by_size(budget)[: len(PALETTE)], look)
    parts = [
        (words(look.name(n), budget.table_.loc[n, "load"]),
         budget.table_.loc[n, "load"], known.get(n, _OTHERS), None)
        for n in names
    ]  # fmt: skip
    if balance > 0:
        parts.append(
            (
                words(look.say(_LAST[budget.status_]), balance),
                balance,
                "#cfd3d8",
                _HATCH,
            )
        )
    step, away = 10.0 / len(parts), 1.15
    end = 11.6
    low = high = 0.0
    for k, (text, load, color, hatch) in enumerate(parts):
        size = load / whole
        join = 1.9 + k * step
        up = k % 2 == 1
        if k == 0:
            bottom, up = -size / 2, None
            low, high = bottom, bottom + size
        elif up:
            bottom, high = high, high + size
        else:
            low -= size
            bottom = low
        x = np.linspace(join - 1.9, end, 400)
        if up is None:
            shift = np.zeros(len(x))
        else:
            near = np.clip((join - x) / 1.7, 0, 1)
            shift = away * near**2 * (3 - 2 * near)
            shift = shift if up else -shift
        ax.fill_between(
            x,
            bottom + shift,
            bottom + size + shift,
            fc=color,
            ec="white" if hatch else "none",
            hatch=hatch,
            lw=0,
        )
        middle = bottom + size / 2 + shift[0]
        edge = size / 2 + 0.05
        ax.annotate(
            text,
            (x[0], middle + (-edge if up is False else edge)),
            ha="left",
            va="top" if up is False else "bottom",
            color=INK,
        )
    ax.fill_betweenx([low, high], end, end + 0.12, color=INK, lw=0)
    # What leaves: the outlet, and the matter that stays.
    size = outlet / whole
    ax.fill(
        [end + 0.12, end + 1.9, end + 2.4, end + 1.9, end + 0.12],
        [high - size, high - size, high - size / 2, high, high],
        color=look.color("water"),
        alpha=0.55,
        lw=0,
    )
    text = words(look.name(budget.name_), outlet).replace(", 100%", "")
    ax.annotate(
        text,
        (end + 1.1, high - size / 2),
        ha="center",
        va="center",
        color=INK,
        fontweight="bold",
    )
    if balance < 0:
        x = np.linspace(end + 0.12, end + 1.7, 100)
        near = (x - x[0]) / (x[-1] - x[0])
        shift = -0.7 * near**2 * (3 - 2 * near)
        ax.fill_between(
            x,
            low + shift,
            high - size + shift,
            fc="#cfd3d8",
            ec="white",
            hatch=_HATCH,
            lw=0,
        )
        ax.annotate(
            words(look.say(_LAST[budget.status_]), -balance),
            (end + 1.1, low - 0.75),
            ha="center",
            va="top",
        )
    ax.margins(x=0.02, y=0.12)
    ax.axis("off")
    ax.set_title(_headline(budget, look), loc="left")
    return apply_look(ax, frame=False, grid=False)


def plot_total(
    budget: FluxBudget, ax: Axes | None, look: Look
) -> Axes:
    below = None
    if ax is None:
        _, (ax, below) = look.stack((2.4, 1), (11, 6.8), sharex=True)
    table = budget.series_
    largest = table[["inputs", "outlet"]].to_numpy().max()
    unit, scale = _scale(budget, largest)
    dates = table["date"]
    inputs, outlet = table["inputs"] / scale, table["outlet"] / scale
    for more, role, label in (
        (inputs >= outlet, "estimated", "More enters than leaves"),
        (inputs < outlet, "flux", "More leaves than enters"),
    ):
        ax.fill_between(
            dates,
            inputs,
            outlet,
            where=more,
            interpolate=True,
            color=look.color(role),
            alpha=0.35,
            lw=0,
            label=look.say(label),
        )
    for values, color, label in (
        (inputs, look.color("matter"), look.say("Sum of the inputs")),
        (outlet, look.color("outlet"),
         look.say("{n}, downstream", n=look.name(budget.name_))),
    ):  # fmt: skip
        ax.plot(
            dates, values, color=color, lw=look.line_width + 0.8,
            label=label,
        )  # fmt: skip
    ax.set_ylim(0)
    ax.set_xlim(dates.iloc[0], dates.iloc[-1])
    ax.set_ylabel(_label(budget, unit, look))
    _mark_years(budget, [ax] if below is None else [ax, below])
    title = look.heading(look.say("Loads since the start"))
    if below is None:
        look.dates(ax)
        return look.finish(ax, title)
    _draw_stored(budget, below, look)
    look.dates(below)
    look.finish(below, legend=False)
    look.finish(ax, title, drop=8)
    look.mark((ax, below))
    return ax


def _mark_years(budget: FluxBudget, axes: list[Axes]) -> None:
    dates = budget.series_["date"]
    first = dates[
        (dates.dt.month == budget.year_start) & (dates.dt.day == 1)
    ]
    if len(first) <= 15:
        for axis in axes:
            for date in first:
                axis.axvline(date, color="#b8bec6", lw=0.8, zorder=0)


def _draw_stored(budget: FluxBudget, ax: Axes, look: Look) -> None:
    table = budget.series_
    stored = table["stored"]
    unit, scale = _scale(budget, stored.abs().max())
    stored = stored / scale
    for sign, role, label in (
        (1, "estimated", "Settled since the start"),
        (-1, "flux", "Lost by the bed, or brought"),
    ):
        part = stored.where(sign * stored > 0)
        if not part.notna().any():
            continue
        ax.fill_between(
            table["date"],
            part.fillna(0),
            color=look.color(role),
            alpha=0.35,
            lw=0,
        )
        ax.plot(
            table["date"],
            part,
            color=look.color(role),
            lw=look.line_width + 0.4,
            label=look.say(label),
        )
    ax.axhline(0, color=INK, lw=1)
    ax.set_ylabel(f"{look.say('Stored')} ({look.say(unit)})")


def plot_stored(
    budget: FluxBudget, ax: Axes | None, look: Look
) -> Axes:
    ax = look.one(ax, (11, 5))
    _draw_stored(budget, ax, look)
    _mark_years(budget, [ax])
    dates = budget.series_["date"]
    ax.set_xlim(dates.iloc[0], dates.iloc[-1])
    look.dates(ax)
    title = look.heading(
        look.say("Inputs minus outlet since the start")
    )
    return look.finish(ax, title)
