"""Figures of the budget between stations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from ..plotting import DATA, MARK, new_axes, tidy
from ._plot import _date_axis, _unit
from ._plot_quality import _mass

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._budget import FluxBudget

#: Colors of the inputs, in this order: neighbours stay different for
#: readers who do not see red or green.
_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
)
_OTHERS, _DARK = "#b5b5b5", "#222222"


def _scale(budget: FluxBudget, largest: float) -> tuple[str, float]:
    return (_unit if budget.unit_ == "t" else _mass)(largest)


def _label(budget: FluxBudget, unit: str) -> str:
    what = budget.substance_ or "suspended matter"
    return f"{what[0].upper()}{what[1:]} ({unit})"


def _by_size(budget: FluxBudget) -> list[str]:
    names = budget.table_["load"].drop(budget.name_)
    return list(names.sort_values(ascending=False).index)


def _layers(
    budget: FluxBudget, table: pd.DataFrame
) -> dict[str, tuple[pd.Series, str]]:
    """Return the inputs, the largest first, with their colors.

    More than seven colors cannot be told apart, so the smallest
    inputs are joined.
    """
    names = _by_size(budget)
    most = len(_COLORS)
    kept = names if len(names) <= most else names[: most - 1]
    out = {
        name: (table[name], color)
        for name, color in zip(kept, _COLORS, strict=False)
    }
    rest = names[len(kept) :]
    if rest:
        out[f"{len(rest)} others"] = (table[rest].sum(axis=1), _OTHERS)
    return out


def plot_years(budget: FluxBudget, ax: Axes | None) -> Axes:
    table = budget.by("year")
    ax = new_axes(ax, (max(7.5, 1.1 * len(table) + 2), 4.6))
    largest = table[["inputs", budget.name_]].to_numpy().max()
    unit, scale = _scale(budget, largest)
    x = np.arange(len(table))
    bottom = np.zeros(len(table))
    for name, (load, color) in _layers(budget, table).items():
        ax.bar(
            x,
            load / scale,
            0.62,
            bottom=bottom,
            color=color,
            edgecolor="white",
            linewidth=1.2,
            label=name,
        )
        bottom += load.to_numpy() / scale
    outlet = table[budget.name_].to_numpy() / scale
    ax.plot(
        x,
        outlet,
        ls="",
        marker="D",
        ms=8,
        color=_DARK,
        mec="white",
        mew=1.4,
        label=f"{budget.name_}, downstream",
        zorder=4,
    )
    ax.set_xticks(x, list(table.index))
    ax.set_ylim(0, 1.08 * max(bottom.max(), outlet.max()))
    ax.set_ylabel(_label(budget, unit))
    return tidy(ax, _headline(budget), below=-0.3)


def _headline(budget: FluxBudget) -> str:
    part = 100 * budget.balance_ / budget.outlet_
    if budget.status_ == "balanced":
        return "What enters equals what leaves, within the errors"
    if budget.status_ == "storage":
        return (
            f"Matter stays between the stations: {-part:.0f}% of the "
            "load of the outlet"
        )
    return (
        f"The inputs do not explain {part:.0f}% of the load of the "
        "outlet"
    )


def plot_months(budget: FluxBudget, ax: Axes | None) -> Axes:
    table = budget.by("month of the year")
    ax = new_axes(ax, (9, 4.4))
    x = np.arange(len(table))
    whole = table["inputs"].where(table["inputs"] > 0).to_numpy()
    bottom = np.zeros(len(table))
    for name, (load, color) in _layers(budget, table).items():
        part = np.nan_to_num(100 * load.to_numpy() / whole)
        ax.bar(
            x,
            part,
            0.8,
            bottom=bottom,
            color=color,
            edgecolor="white",
            linewidth=1.2,
            label=name,
        )
        bottom += part
    ax.set_xticks(x, list(table.index))
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylabel("Part of the inputs")
    return tidy(ax, "Part of each input in each month", below=-0.28)


def plot_share(budget: FluxBudget, ax: Axes | None) -> Axes:
    names = _by_size(budget)
    rows = budget.table_.loc[names]
    ax = new_axes(ax, (7.5, 1.5 + 0.5 * (len(rows) + 1)))
    share = rows["share"].to_numpy()
    y = np.arange(len(rows))
    ax.barh(y, share, 0.6, color=DATA)
    ax.errorbar(
        share,
        y,
        xerr=[
            np.maximum(share - rows["share_low"], 0),
            np.maximum(rows["share_high"] - share, 0),
        ],
        fmt="none",
        ecolor=_DARK,
        elinewidth=1.2,
        capsize=3,
    )
    outlet = budget._draws[budget.name_].sum(axis=1)
    inputs = sum(budget._draws[n].sum(axis=1) for n in names)
    rest = 100 * budget.balance_ / budget.outlet_
    low, high = np.quantile(100 * (1 - inputs / outlet), (0.05, 0.95))
    ax.barh(len(rows), rest, 0.6, color=MARK)
    ax.errorbar(
        rest,
        len(rows),
        xerr=[[max(rest - low, 0)], [max(high - rest, 0)]],
        fmt="none",
        ecolor=_DARK,
        elinewidth=1.2,
        capsize=3,
        label="90% interval",
    )
    last = {
        "balanced": "Not explained",
        "storage": "Stored on the way",
        "other inputs": "Other inputs",
    }[budget.status_]
    ax.set_yticks([*y, len(rows)], [*names, last])
    ends = [*rows["share_high"], high]
    for place, (value, end) in enumerate(
        zip([*share, rest], ends, strict=True)
    ):
        ax.annotate(
            f"{abs(value):.0f}%",
            (max(end, 0), place),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize="small",
        )
    ax.axvline(0, color=_DARK, lw=0.8)
    ax.margins(x=0.12)
    ax.invert_yaxis()
    ax.set_xlabel(f"Part of the load of {budget.name_} (%)")
    tidy(
        ax,
        f"Part of each input in the load of {budget.name_}",
        below=-0.8 / (0.5 * (len(rows) + 1)),
    )
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e7e7e7", lw=0.8)
    return ax


def plot_total(budget: FluxBudget, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (10, 4.4))
    table = budget.series_
    largest = table[["inputs", "outlet"]].to_numpy().max()
    unit, scale = _scale(budget, largest)
    for name, color, label in (
        ("inputs", DATA, "Sum of the inputs"),
        ("outlet", _DARK, f"{budget.name_}, downstream"),
    ):
        ax.plot(
            table["date"],
            table[name] / scale,
            color=color,
            lw=2,
            label=label,
        )
    ax.set_ylim(0)
    ax.set_ylabel(_label(budget, unit))
    _date_axis(ax)
    return tidy(ax, "Loads since the start", below=-0.3)


def plot_stored(budget: FluxBudget, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (10, 4.4))
    table = budget.series_
    stored = table["stored"]
    unit, scale = _scale(budget, stored.abs().max())
    stored = stored / scale
    for part, color, label in (
        (stored.clip(lower=0), DATA, "Settled since the start"),
        (stored.clip(upper=0), MARK, "Lost by the bed, or brought"),
    ):
        ax.fill_between(
            table["date"], part, color=color, alpha=0.25, lw=0
        )
        if part.any():
            ax.plot(
                table["date"],
                part.where(part != 0),
                color=color,
                lw=1.8,
                label=label,
            )
    ax.axhline(0, color=_DARK, lw=0.8)
    ax.set_ylabel(_label(budget, unit))
    _date_axis(ax)
    return tidy(ax, "Inputs minus outlet since the start", below=-0.3)
