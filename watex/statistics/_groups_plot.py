from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    NullLocator,
    PercentFormatter,
)

from ..exceptions import SurveyError
from ..plotting import FORBIDDEN, MARK, data_color, new_axes, tidy
from ..utils.ranks import chance_to_see

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._groups import GroupComparison

_SIZES = ((1.0, "#9ecae1"), (1.5, "#4f8fd6"), (2.0, None))


def plot_differences(
    model: GroupComparison, table: pd.DataFrame, ax: Axes | None
) -> Axes:
    """Draw one row for each quantity, on a scale without unit."""
    log = model.scale == "log"
    table = table.assign(spread=_spreads(model, table))
    table = table[table["difference"].notna() & (table["spread"] > 0)]
    if table.empty:
        raise SurveyError(
            "There is no difference to draw: the values are too few, "
            "all equal, or all under a detection limit."
        )
    divide = 1.0 if log else table["spread"]
    middle = table["difference"] / divide
    low, high = table["low"] / divide, table["high"] / divide
    ax = new_axes(ax, (8, 1.9 + 0.34 * len(table)))
    row = np.arange(len(table))
    clear = table["result"].str.endswith(" higher").to_numpy()
    if log:
        ax.set_xscale("log")
    # An interval without end goes to the border of the figure.
    ends = pd.concat([middle, low, high])
    ends = ends[np.isfinite(ends) & ((ends > 0) | (not log))]
    left, right = ends.min(), ends.max()
    if log:
        left, right = min(left, 1) / 1.3, max(right, 1) * 1.3
    else:
        room = 0.08 * max(right - left, 1e-9)
        left, right = min(left, 0) - room, max(right, 0) + room
    for chosen, color, label in (
        (clear, MARK, "Difference shown"),
        (~clear, FORBIDDEN, "Not shown by these samples"),
    ):
        if not chosen.any():
            continue
        ax.hlines(
            row[chosen],
            low[chosen].clip(lower=left),
            high[chosen].clip(upper=right),
            color=color,
            alpha=0.35,
            linewidth=6,
        )
        ax.plot(
            middle[chosen],
            row[chosen],
            color=color,
            linestyle="none",
            marker="o",
            label=label,
        )
    ax.axvline(1 if log else 0, color="black", linewidth=1)
    ax.set_xlim(left, right)
    if log:
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(_plain))
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(row, table["quantity"])
    ax.set_ylim(len(table) - 0.4, -0.6)
    first, second = table[["first", "second"]].iloc[0]
    ax.set_xlabel(
        f"{first} divided by {second}"
        if log
        else f"{first} minus {second}, in standard deviations"
    )
    height = ax.figure.get_size_inches()[1]
    tidy(
        ax,
        f"{first} against {second}, with "
        f"{model.confidence:.0%} intervals",
        below=-1.0 / max(height - 1, 0.6),
    )
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    return ax


def _plain(value: float, _: int) -> str:
    return f"{value:g}"


def _spreads(
    model: GroupComparison, table: pd.DataFrame
) -> list[float]:
    """Return the usual spread within the two groups."""
    out = []
    data = model.data_
    for row in table.itertuples():
        parts = [
            data.loc[data["group"] == g, row.quantity].dropna()
            for g in (row.first, row.second)
        ]
        free = sum(max(len(p) - 1, 0) for p in parts)
        total = sum(p.var(ddof=0) * len(p) for p in parts if len(p))
        out.append(float(np.sqrt(total / free)) if free else np.nan)
    return out


def plot_samples(
    model: GroupComparison, name: str, ax: Axes | None
) -> Axes:
    """Draw each sample, because a few points hide in a box."""
    ax = new_axes(ax, (1.6 * len(model.group_) + 3.6, 4.4))
    random = np.random.default_rng(0)
    values, limits = model._values[name], model._limits[name]
    said: set[str] = set()

    def once(label: str) -> str | None:
        new = label not in said
        said.add(label)
        return label if new else None

    for i, group in enumerate(model.group_):
        rows = np.flatnonzero(
            (model._groups == group) & np.isfinite(values)
        )
        across = i + random.uniform(-0.13, 0.13, len(rows))
        hidden = limits[rows] > 0
        if (~hidden).any():
            ax.plot(
                across[~hidden],
                values[rows][~hidden],
                color=data_color(),
                linestyle="none",
                marker="o",
                alpha=0.8,
                label=once("Sample"),
            )
        if hidden.any():
            ax.plot(
                across[hidden],
                limits[rows][hidden],
                color=FORBIDDEN,
                linestyle="none",
                marker="v",
                fillstyle="none",
                label=once("Under this detection limit"),
            )
        if len(rows) and hidden.mean() < 0.5:
            ax.hlines(
                np.median(values[rows]),
                i - 0.25,
                i + 0.25,
                color=MARK,
                linewidth=2.5,
                label=once("Median"),
            )
    counts = [
        int(np.isfinite(values[model._groups == g]).sum())
        for g in model.group_
    ]
    ax.set_xticks(
        range(len(model.group_)),
        [
            f"{g}\n{n} samples"
            for g, n in zip(model.group_, counts, strict=True)
        ],
    )
    ax.set_xlim(-0.6, len(model.group_) - 0.4)
    if model.scale == "log":
        ax.set_yscale("log")
    ax.set_ylabel(name)
    return tidy(ax, name, below=-0.3)


def plot_campaign(model: GroupComparison, ax: Axes | None) -> Axes:
    """Draw the chance to find a difference with more samples."""
    ax = new_axes(ax, (8, 4.4))
    paired = model.paired_by is not None
    alpha = (1 - model.confidence) / max(model._tests, 1)
    most = model.table_[["n_first", "n_second"]]
    n, m = map(int, most.loc[most.min(axis=1).idxmax()])
    numbers = np.arange(2, 31)
    # Two unequal groups are worth less than half of their total.
    now = n if paired else 2 * n * m / max(n + m, 1)
    for size, shade in _SIZES:
        color = shade or data_color()
        chance = [
            chance_to_see(size, k, k, alpha, paired=paired)
            for k in numbers
        ]
        ax.plot(
            numbers,
            chance,
            color=color,
            label=f"{size:g} standard deviation" + "s" * (size != 1),
        )
        ax.plot(
            now,
            chance_to_see(size, n, m, alpha, paired=paired),
            color=color,
            marker="D",
            linestyle="none",
        )
    ax.axhline(0.8, color=FORBIDDEN, linestyle="--", linewidth=1)
    ax.plot(
        [],
        [],
        color="black",
        marker="D",
        linestyle="none",
        label=f"This survey ({n} stations)"
        if paired
        else f"This survey ({n} and {m})",
    )
    ax.set_ylim(0, 1.02)
    ax.set_xlim(left=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Stations" if paired else "Samples in each group")
    ax.set_ylabel("Chance to find the difference")
    tests = max(model._tests, 1)
    return tidy(
        ax,
        f"Samples for the next campaign, with {tests} "
        f"comparison{'s' if tests > 1 else ''}",
        below=-0.3,
    )
