from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.ticker import FuncFormatter

from ..plotting import FORBIDDEN, MARK, data_color, new_axes, tidy
from ._mixing import ABOVE, BELOW, FRESH, HIDDEN, ON_LINE

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._mixing import SeawaterMixing

_LOOKS = {
    # Without a color, it is the one of the option `line_color`.
    ON_LINE: (None, "o", "Follows the mixing"),
    ABOVE: (MARK, "^", "Above: added on the way"),
    BELOW: ("#7b3294", "v", "Below: removed on the way"),
    FRESH: ("black", "s", "Fresh reference"),
}


def plot_deviations(model: SeawaterMixing, ax: Axes | None) -> Axes:
    """Draw one row for each substance, on a scale without unit."""
    table = model.deviations_
    table = table[table["ratio"].gt(0) & np.isfinite(table["ratio"])]
    names = list(table["substance"].unique())
    row = {n: i for i, n in enumerate(names)}
    ax = new_axes(ax, (8, 2 + 0.36 * len(names)))
    random = np.random.default_rng(0)
    for result, (color, marker, label) in _LOOKS.items():
        color = color or data_color()
        part = table[table["result"] == result]
        if part.empty or result == FRESH:
            continue
        ax.plot(
            part["ratio"],
            part["substance"].map(row)
            + random.uniform(-0.16, 0.16, len(part)),
            color=color,
            linestyle="none",
            marker=marker,
            alpha=0.8,
            label=label,
        )
    ax.axvline(1, color="black", linewidth=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(_plain))
    ax.xaxis.set_minor_formatter(FuncFormatter(_some))
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlabel("Measured, divided by what the mixing gives")
    height = ax.figure.get_size_inches()[1]
    tidy(ax, "Mixing with sea water", below=-1 / max(height - 1, 0.6))
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    return ax


def _plain(value: float, _: int) -> str:
    return f"{value:g}"


def _some(value: float, _: int) -> str:
    first = round(value / 10 ** np.floor(np.log10(value) + 1e-9))
    return f"{value:g}" if first in (2, 5) else ""


def plot_mixing(
    model: SeawaterMixing, name: str, ax: Axes | None
) -> Axes:
    """Draw a substance against the share of sea water."""
    ax = new_axes(ax, (8, 4.6))
    table = model.deviations_
    table = table[table["substance"] == name]
    groups = list(table["group"].unique())
    styles = ("-", "--", ":", "-.")
    end = max(table["sea_share"].max(), 1e-6) * 1.05
    for i, group in enumerate(groups):
        fresh = model._fresh_values.loc[group, name]
        sea = model._sea_water([name]).get(name, np.nan)
        label = "Mixing alone"
        if len(groups) > 1:
            label += f", {group}"
        ax.plot(
            [0, end],
            [fresh, fresh + end / 100 * (sea - fresh)],
            color=FORBIDDEN,
            linestyle=styles[i % len(styles)],
            linewidth=1.3,
            label=label,
        )
    for result, (color, marker, label) in _LOOKS.items():
        color = color or data_color()
        part = table[table["result"] == result]
        if len(part):
            ax.plot(
                part["sea_share"],
                part["measured"],
                color=color,
                linestyle="none",
                marker=marker,
                markersize=7,
                markeredgecolor="white",
                label=label,
            )
    # A hidden value removed on the way has no ratio either.
    part = table[table["result"] == HIDDEN]
    if len(part):
        ax.plot(
            part["sea_share"],
            2 * part["measured"],
            color=FORBIDDEN,
            linestyle="none",
            marker="v",
            fillstyle="none",
            label="Under this detection limit",
        )
    ax.set_xlim(-0.03 * end, end)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Share of sea water (%)")
    ax.set_ylabel(f"{name.capitalize()} (mg/L)")
    ax.margins(y=0.08)
    return tidy(ax, f"{name.capitalize()} and sea water", below=-0.38)


def plot_shares(model: SeawaterMixing, ax: Axes | None) -> Axes:
    """Draw the share of sea water of each sample."""
    table = model.samples_
    ax = new_axes(ax, (max(8, 1.5 + 0.35 * len(table)), 4))
    place = np.arange(len(table))
    colors = (data_color(), MARK, "#7b3294", "#1b9e77", FORBIDDEN)
    for i, group in enumerate(table["group"].unique()):
        rows = (table["group"] == group).to_numpy()
        ax.bar(
            place[rows],
            table["sea_share"][rows],
            yerr=2 * table["error"][rows],
            color=colors[i % len(colors)],
            ecolor="#444444",
            capsize=2,
            label="Sea water" if model.group is None else group,
        )
    ax.set_xticks(place, table["site"], rotation=90)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Share of sea water (%)")
    return tidy(ax, "Sea water in each sample", below=-0.42)
