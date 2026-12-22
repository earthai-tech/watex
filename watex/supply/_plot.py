from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import DATA, FORBIDDEN, MARK, new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._forecast import SupplyForecast
    from ._priority import PriorityIndex

_LIGHT = "#d9d9d9"


def plot_risk(model: SupplyForecast, ax: Axes | None) -> Axes:
    """Draw one row for each village and one column for each year."""
    table = model.forecast_.pivot(
        index="site", columns="year", values="deficit_chance"
    ).loc[model.site_]
    # The villages that need water first are on top, unknown ones last.
    order = np.lexsort(
        (-model.deficit_chance_, model.years_left_, ~model._known)
    )
    table = table.iloc[order]
    ax = new_axes(ax, (7.5, 1.8 + 0.36 * len(table)))
    ax.set_facecolor(_LIGHT)
    image = ax.pcolormesh(
        100 * np.ma.masked_invalid(table.to_numpy()),
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        edgecolors="white",
        linewidth=1.5,
    )
    for (row, column), chance in np.ndenumerate(table.to_numpy()):
        unknown = np.isnan(chance)
        ax.text(
            column + 0.5,
            row + 0.5,
            "no data" if unknown else f"{100 * chance:.0f}%",
            ha="center",
            va="center",
            fontsize="small",
            color="white" if chance > 0.65 else "black",
        )
    ax.set_yticks(np.arange(len(table)) + 0.5, table.index)
    ax.set_xticks(
        np.arange(table.shape[1]) + 0.5,
        ["now" if y == 0 else f"{y:g}" for y in table.columns],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Years from now")
    ax.set_title("Chance of a water deficit", loc="left")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.figure.colorbar(image, ax=ax, label="Chance (%)")
    return ax


def plot_site(
    model: SupplyForecast, site: str, ax: Axes | None
) -> Axes:
    """Draw the needs and the capacity of a village with time."""
    ax = new_axes(ax, (8, 4.4))
    place = list(model.site_).index(site)
    years = np.linspace(0, max(model.horizons), 40)
    pairs = [model._at(year) for year in years]
    for part, name, color in (
        (0, "Need", MARK),
        (1, "Capacity", DATA),
    ):
        low, middle, high = np.quantile(
            [pair[part][:, place] for pair in pairs],
            [0.05, 0.5, 0.95],
            axis=1,
        )
        ax.fill_between(
            years, low, high, color=color, alpha=0.2, linewidth=0
        )
        ax.plot(
            years,
            middle,
            color=color,
            linewidth=2,
            label=f"{name}, 90% interval",
        )
    left = model.years_left_[place]
    if 0 < left < years[-1]:
        ax.axvline(
            left,
            color=FORBIDDEN,
            linestyle="--",
            linewidth=1,
            label=f"Need = capacity, {left:.1f} years",
        )
    ax.set_xlim(0, years[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Years from now")
    ax.set_ylabel("Water (m3/day)")
    return tidy(ax, f"{site}: {model.risk_[place]}")


def plot_priority(
    model: PriorityIndex, n_sites: int, ax: Axes | None
) -> Axes:
    """Draw the score of the villages, the highest on top."""
    table = model.ranking_.head(n_sites)
    ax = new_axes(ax, (8, 1.8 + 0.34 * len(table)))
    row = np.arange(len(table))
    ranked = (table["status"] == "ranked").to_numpy()
    for chosen, color, label in (
        (ranked, DATA, "Priority, 90% interval"),
        (~ranked, FORBIDDEN, "Not enough data"),
    ):
        if not chosen.any():
            continue
        part = table[chosen]
        ax.hlines(
            row[chosen],
            part["low"],
            part["high"],
            color=color,
            alpha=0.3,
            linewidth=6,
        )
        ax.plot(
            part["score"],
            row[chosen],
            color=color,
            linestyle="none",
            marker="o",
            label=label,
        )
    ax.set_yticks(
        row,
        [
            f"{site}   {chance:.0%}"
            for site, chance in zip(
                table.index, table["first_chance"], strict=True
            )
        ],
    )
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Priority, from 0 to 100")
    ax.set_ylabel(
        f"Village, chance to be in the first {model.n_first}"
    )
    height = ax.figure.get_size_inches()[1]
    tidy(ax, "Priority", below=-1.05 / max(height - 1, 0.6))
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    return ax
