from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import numpy as np
import pandas as pd

from ..plotting import (
    FORBIDDEN,
    MARK,
    apply_look,
    data_color,
    new_axes,
    tidy,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._changes import WaterTrend
    from ._forecast import SupplyForecast
    from ._households import HouseholdSurvey
    from ._points import WaterPoints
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
    ax = _draw_chances(table, ax)
    ax.set_xticks(
        np.arange(table.shape[1]) + 0.5,
        ["now" if y == 0 else f"{y:g}" for y in table.columns],
    )
    ax.set_xlabel("Years from now")
    ax.set_title("Chance of a water deficit", loc="left")
    return apply_look(ax, frame=False, grid=False)


def plot_scenarios(
    model: SupplyForecast, changes: Any, ax: Axes | None
) -> Axes:
    """Draw one row for each village, one column for each scenario."""
    last = float(max(model.horizons))
    table = model.scenarios(changes, years=[last])
    names = list(table["scenario"].unique())
    table = table[table["year"] == last].pivot(
        index="site", columns="scenario", values="deficit_chance"
    )
    table = table.loc[model.site_, names]
    order = np.argsort(-table[names[0]].to_numpy(), kind="stable")
    ax = _draw_chances(table.iloc[order], ax)
    ax.set_xticks(np.arange(len(names)) + 0.5, names)
    ax.set_title(
        f"Chance of a water deficit in {last:g} years", loc="left"
    )
    return apply_look(ax, frame=False, grid=False)


def _draw_chances(table: pd.DataFrame, ax: Axes | None) -> Axes:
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
    ax.invert_yaxis()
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
        (1, "Capacity", data_color()),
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
        (ranked, data_color(), "Priority, 90% interval"),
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


def plot_reasons(
    model: PriorityIndex, n_sites: int, ax: Axes | None
) -> Axes:
    """Draw what each problem adds to the score of a village."""
    table = model.reasons_.loc[model.ranking_.index[:n_sites]]
    ax = new_axes(ax, (8, 2.2 + 0.34 * len(table)))
    colors = mpl.colormaps["tab10"].colors
    left = np.zeros(len(table))
    for i, name in enumerate(table):
        width = table[name].fillna(0).to_numpy()
        ax.barh(
            np.arange(len(table)),
            width,
            left=left,
            color=colors[i % len(colors)],
            edgecolor="white",
            label=name,
        )
        left += width
    ax.set_yticks(np.arange(len(table)), table.index)
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Points of the priority, without unknown values")
    height = ax.figure.get_size_inches()[1]
    tidy(ax, "Reasons", below=-1.3 / max(height - 1.2, 0.6))
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    return ax


def plot_priority_map(model: PriorityIndex, ax: Axes | None) -> Axes:
    """Draw the villages at their places, colored by priority."""
    table = model.data_.set_index("site").loc[model.ranking_.index]
    ranked = (model.ranking_["status"] == "ranked").to_numpy()
    ax = _map_axes(table, ax)
    image = ax.scatter(
        table["longitude"][ranked],
        table["latitude"][ranked],
        c=model.ranking_["score"][ranked],
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        s=90,
        edgecolor="black",
        linewidth=0.7,
        label="Village",
    )
    if not ranked.all():
        ax.scatter(
            table["longitude"][~ranked],
            table["latitude"][~ranked],
            s=90,
            color=_LIGHT,
            edgecolor="black",
            linewidth=0.7,
            marker="s",
            label="Not enough data",
        )
    for number, site in enumerate(table.index, start=1):
        place = table.loc[site, ["longitude", "latitude"]]
        if number <= model.n_first and place.notna().all():
            _name(ax, f"{number}. {site}", place)
    ax.figure.colorbar(
        image, ax=ax, label="Priority, from 0 to 100", shrink=0.8
    )
    return _finish_map(ax, "Priority of the villages")


def plot_points(model: WaterPoints, ax: Axes | None) -> Axes:
    """Draw the water points, with the alerts on the water."""
    table = model.data_
    ax = _map_axes(table, ax)
    state = table["status"].fillna("unknown")
    for codes, color, marker, label in (
        (("functional",), data_color(), "o", "Works"),
        (
            ("partially_functional", "seasonal"),
            MARK,
            "o",
            "Works in part, or not all the year",
        ),
        (("non_functional", "abandoned"), "black", "x", "Broken"),
        (("unknown",), FORBIDDEN, "s", "State not known"),
    ):
        part = table[state.isin(codes)]
        if len(part):
            ax.scatter(
                part["longitude"],
                part["latitude"],
                color=color,
                marker=marker,
                s=38,
                label=label,
            )
    above = model.alerts_["alert"] == "above the limit"
    sites = set(model.alerts_["site"][above])
    part = table[table["site"].isin(sites)]
    if len(part):
        ax.scatter(
            part["longitude"],
            part["latitude"],
            facecolor="none",
            edgecolor="#c1121f",
            linewidth=1.8,
            s=150,
            label="Water above a health limit",
        )
    places = model.villages_
    if places is not None and "longitude" in places:
        for _, row in places.dropna(
            subset=["longitude", "latitude"]
        ).iterrows():
            _name(ax, row["site"], row[["longitude", "latitude"]])
    return _finish_map(ax, "Water points")


def plot_problems(
    model: WaterPoints, n_problems: int, ax: Axes | None
) -> Axes:
    """Count the problems, the most frequent on top."""
    counts = (
        model.issues_.groupby(["problem", "level"])
        .size()
        .unstack(fill_value=0)
    )
    order = counts.sum(axis=1).sort_values(
        ascending=False, kind="stable"
    )
    counts = counts.loc[order.index[:n_problems]]
    ax = new_axes(ax, (8, 2 + 0.34 * max(len(counts), 1)))
    left = np.zeros(len(counts))
    for level, color, label in (
        ("wrong", MARK, "Wrong value, left out"),
        ("to check", data_color(), "To check, kept"),
    ):
        if level not in counts:
            continue
        width = counts[level].to_numpy()
        ax.barh(
            np.arange(len(counts)),
            width,
            left=left,
            color=color,
            label=label,
        )
        left += width
    ax.set_yticks(np.arange(len(counts)), counts.index)
    ax.set_ylim(max(len(counts), 1) - 0.4, -0.6)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("Number of water points")
    height = ax.figure.get_size_inches()[1]
    if not len(counts):
        ax.set_title("No problem found", loc="left")
        return ax
    tidy(ax, "Problems", below=-1.15 / max(height - 1.1, 0.6))
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    return ax


def _map_axes(table: pd.DataFrame, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (7.5, 6))
    middle = np.radians(table["latitude"].mean())
    ax.set_aspect(1 / max(np.cos(middle), 0.1), adjustable="datalim")
    return ax


def _name(ax: Axes, text: str, place: pd.Series) -> None:
    ax.annotate(
        text,
        (place["longitude"], place["latitude"]),
        xytext=(7, 7),
        textcoords="offset points",
        fontsize="small",
    )


def _finish_map(ax: Axes, title: str) -> Axes:
    ax.margins(0.12)
    ax.ticklabel_format(useOffset=False)
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    tidy(ax, title, below=-0.28)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, -0.3),
        ncols=2,
        frameon=False,
        fontsize="small",
    )
    ax.grid(visible=True, color="#e7e7e7", linewidth=0.8)
    return apply_look(ax)


# From the best step to the worst, then as the maps of the JMP.
_STEPS = {
    "safely managed": "#0069b4",
    "basic": "#6cbfeb",
    "limited": "#fff176",
    "unimproved": "#feb93b",
    "surface water": "#f36f21",
}


def plot_ladder(model: HouseholdSurvey, ax: Axes | None) -> Axes:
    """Draw the part of the people on each step."""
    table = 100 * model.ladder_.dropna(how="all")
    if table.empty:
        ax = new_axes(ax, (8, 3))
        ax.set_title("The service ladder is not known", loc="left")
        return ax
    ax = new_axes(ax, (8, 2.2 + 0.4 * len(table)))
    left = np.zeros(len(table))
    for name, color in _STEPS.items():
        width = table[name].fillna(0).to_numpy()
        ax.barh(
            np.arange(len(table)),
            width,
            left=left,
            color=color,
            edgecolor="white",
            label=name.capitalize(),
        )
        for row, (start, part) in enumerate(
            zip(left, width, strict=True)
        ):
            if part >= 6:
                ax.text(
                    start + part / 2,
                    row,
                    f"{part:.0f}%",
                    ha="center",
                    va="center",
                    fontsize="small",
                    color="white"
                    if name == "safely managed"
                    else "black",
                )
        left += width
    ax.set_yticks(np.arange(len(table)), table.index)
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Part of the people (%)")
    height = ax.figure.get_size_inches()[1]
    tidy(ax, "Service ladder", below=-1.3 / max(height - 1.2, 0.6))
    ax.grid(visible=False)
    return ax


_LABELS = {
    "litres": "Water for one person (litres each day)",
    "collection_time": "Time to fetch water (minutes)",
    "queue_time": "Time to wait (minutes)",
    "distance": "Distance to the water (m)",
    "basic_share": "People with a basic service or better (%)",
}


def plot_interval(
    model: HouseholdSurvey, name: str, ax: Axes | None
) -> Axes:
    """Draw one number of each village with its interval."""
    table = model.intervals_
    table = table[(table["value"] == name) & table["mean"].notna()]
    scale = 100 if name == "basic_share" else 1
    ax = new_axes(ax, (8, 1.9 + 0.36 * max(len(table), 1)))
    row = np.arange(len(table))
    ax.hlines(
        row,
        scale * table["low"],
        scale * table["high"],
        color=data_color(),
        alpha=0.3,
        linewidth=6,
    )
    ax.plot(
        scale * table["mean"],
        row,
        color=data_color(),
        linestyle="none",
        marker="o",
        label=f"Mean, {model.confidence:.0%} interval",
    )
    ax.set_yticks(
        row,
        [
            f"{site}   {n}"
            for site, n in zip(
                table["site"], table["households"], strict=True
            )
        ],
    )
    ax.set_ylim(max(len(table), 1) - 0.4, -0.6)
    ax.set_xlim(left=0)
    ax.set_xlabel(_LABELS[name])
    ax.set_ylabel("Village, interviews")
    height = ax.figure.get_size_inches()[1]
    tidy(ax, "Households", below=-1.05 / max(height - 1, 0.6))
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    return ax


def plot_change(model: WaterTrend, site: str, ax: Axes | None) -> Axes:
    """Draw the visits of a borehole and the line of its change."""
    from ._changes import _to_years

    flow = model.value == "flow"
    part = model.data_[model.data_["site"] == site]
    row = model.changes_.set_index("site").loc[site]
    ax = new_axes(ax, (8, 4.4))
    dates = part["date"].dt.tz_localize(None)
    ax.plot(
        dates,
        part["value"],
        color=data_color(),
        linestyle="none",
        marker="o",
        label="Visits",
    )
    if site in model._lines:
        middle, slope, low, high = model._lines[site]
        time = _to_years(part["date"])
        years = np.linspace(time.min(), time.max(), 60)
        when = pd.Timestamp("2000-01-01") + pd.to_timedelta(
            365.25 * years, unit="D"
        )
        center = np.median(time)
        base = middle + slope * center
        ends = [base + s * (years - center) for s in (low, high)]
        line = middle + slope * years
        if flow:
            ends = [np.exp(e) for e in ends]
            line = np.exp(line)
        ax.fill_between(
            when,
            np.minimum(*ends),
            np.maximum(*ends),
            color=MARK,
            alpha=0.2,
            linewidth=0,
            label="Change, 90% interval",
        )
        unit = "%" if flow else " m"
        ax.plot(
            when,
            line,
            color=MARK,
            linewidth=2,
            label=f"{row['change']:+.2g}{unit} each year",
        )
    if flow:
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Flow (m3/h)")
    else:
        ax.invert_yaxis()
        ax.set_ylabel("Depth of the water (m)")
    return tidy(ax, f"{site}: {row['trend']}", below=-0.25)
