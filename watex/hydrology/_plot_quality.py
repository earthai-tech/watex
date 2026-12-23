"""Figures of the contaminants."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..exceptions import ValidationError
from ..plotting import fit_log_axis
from ..plotting._look import INK, QUIET, Look
from ._plot import (
    _HATCH,
    _month_or_year,
    draw_bars,
    plot_regime,
    regime_of,
    short,
)
from ._quality import QUARTERS, middle_of

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._contaminants import ContaminantFlux
    from ._quality import SedimentQuality

# One color for each quarter: winter, spring, summer, autumn.
_SEASONS = ("#257de0", "#00b894", "#f47230", "#a4591a")
_ZONES = (("#e6f4ea", "Below the first limit"),
          ("#fdeccf", "Effects possible"),
          ("#f8d7d3", "Effects probable"))  # fmt: skip


def _panels(
    names: list[str], ax: Any, look: Look, height: float = 3.1
) -> tuple[Any, Any]:
    """Return one axes for each substance, and the array to return."""
    if ax is not None:
        axes = np.asarray(ax, dtype=object).ravel()
        if len(axes) != len(names):
            raise ValidationError(
                f"`ax` must hold {len(names)} axes, one for each "
                f"substance. Got {len(axes)}."
            )
        return axes, (axes if len(axes) > 1 else axes[0])
    columns = len(names) if len(names) <= 3 else -(-len(names) // 2)
    columns = min(columns, 4)
    rows = -(-len(names) // columns)
    size = (max(3.9 * columns, 7), height * rows + 1)
    figure, grid = plt.subplots(
        rows,
        columns,
        figsize=look.size or size,
        layout="constrained",
        squeeze=False,
    )
    axes = grid.ravel()
    for spare in axes[len(names) :]:
        spare.remove()
    axes = axes[: len(names)]
    if isinstance(look.title, str):
        figure.suptitle(look.title, x=0.01, ha="left")
    look.mark(axes)
    return axes, (axes if len(axes) > 1 else axes[0])


def _shared_legend(
    axes: Any, ax: Any, handles: list[Any], look: Look
) -> None:
    """Write one legend for all the panels of a new figure."""
    if ax is not None or look.legend == "none":
        return
    right = look.legend == "right"
    axes[0].figure.legend(
        handles=handles,
        loc="outside right upper" if right else "outside lower left",
        ncols=1 if right else 5,
        frameon=False,
    )


def _dot(color: str, label: str, marker: str = "o") -> Line2D:
    return Line2D(
        [], [], ls="", marker=marker, ms=6, color=color, label=label
    )


def _unit_of(largest: float) -> tuple[str, float]:
    """Choose mg/kg or µg/kg."""
    return ("µg/kg", 1e3) if largest < 0.5 else ("mg/kg", 1.0)


def plot_limits(
    quality: SedimentQuality,
    names: list[str],
    ax: Axes | None,
    look: Look,
) -> Axes:
    table = quality.table_.loc[names]
    table = table[table["tec"].notna()]
    if table.empty:
        raise ValidationError(
            "No limit is known for these substances. Give yours with "
            "`limits`, or draw kind='trend'."
        )
    order = list((table["median"] / table["tec"]).sort_values().index)
    ax = look.one(ax, (9.4, 1.9 + 0.5 * len(order)))
    ends = [0.9, 1.1]
    for name in order:
        values = quality.data_[name].dropna().to_numpy()
        ends += [*(values / table.loc[name, "tec"])]
        ends.append(
            1.25 * table.loc[name, "pec"] / table.loc[name, "tec"]
        )
    ends = np.array(ends)
    fit_log_axis(ax.xaxis, ends[ends > 0])
    left, right = ax.get_xlim()
    limit = look.color("limit")
    for row, name in enumerate(order):
        tec, pec = table.loc[name, ["tec", "pec"]]
        values = quality.data_[name].dropna().to_numpy() / tec
        cuts = (left, 1, pec / tec, right)
        for k, (color, _) in enumerate(_ZONES):
            ax.fill_betweenx(
                [row - 0.42, row + 0.42],
                cuts[k],
                cuts[k + 1],
                color=color,
                lw=0,
                zorder=1,
            )
        ax.vlines(
            pec / tec, row - 0.42, row + 0.42, color=limit, lw=2.2,
            zorder=2,
        )  # fmt: skip
        spread = 0.24 * np.sin(np.arange(len(values)) * 2.4)
        ax.scatter(
            values,
            row + spread,
            s=13,
            color=look.color("matter"),
            alpha=0.5,
            linewidth=0,
            zorder=3,
        )
        ends = np.quantile(values, (0.25, 0.75))
        ax.hlines(row, *ends, color=INK, lw=3, zorder=4)
        ax.plot(
            np.median(values),
            row,
            "D",
            color=INK,
            ms=8,
            mec="white",
            mew=1.2,
            zorder=5,
        )
        if look.numbers:
            above = 100 * np.mean(values > 1)
            ax.annotate(
                f"{above:.0f}%",
                (1, row),
                xycoords=("axes fraction", "data"),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=INK,
                fontweight="bold" if above >= 50 else "normal",
            )
    if look.numbers:
        ax.annotate(
            look.say("Samples\nabove TEC"),
            (1, len(order) - 0.45),
            xycoords=("axes fraction", "data"),
            xytext=(8, 4),
            textcoords="offset points",
            va="bottom",
            fontsize=look.font_size * 0.8,
            color=QUIET,
        )
    ax.axvline(1, color=INK, lw=1.4, zorder=2)
    ax.set_yticks(range(len(order)), [look.name(n) for n in order])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.set_xlabel(look.say("Content divided by the first limit (TEC)"))
    count = int((table["median"] > table["tec"]).sum())
    title = look.heading(
        look.say(
            "{n} of {m} substances are usually above their first "
            "limit",
            n=count,
            m=len(order),
        )
    )
    handles = [
        _dot(look.color("matter"), look.say("Sample")),
        _dot(INK, look.say("Median and quartiles"), "D"),
        *(Patch(color=c, label=look.say(t)) for c, t in _ZONES),
        Line2D(
            [], [], color=limit, lw=2.2,
            label=look.say("Second limit (PEC)"),
        ),
    ]  # fmt: skip
    return look.finish(ax, title, grid="x", handles=handles, columns=3)


def plot_boxes(
    quality: SedimentQuality, names: list[str], ax: Any, look: Look
) -> Any:
    """Draw each substance in its unit, beside its two limits."""
    axes, out = _panels(names, ax, look)
    for axis, name in zip(axes, names, strict=True):
        groups = _by_quarter(quality, name)
        whole = quality.data_[name].dropna().to_numpy()
        unit, scale = _unit_of(whole.max())
        tec, pec = quality.table_.loc[name, ["tec", "pec"]] * scale
        top = 1.15 * np.nanmax([whole.max() * scale, tec, 0])
        if np.isfinite(pec) and pec < 2.2 * top:
            top = max(top, 1.1 * pec)
        if np.isfinite(tec):
            cuts = (0, tec, pec, max(top, pec))
            for k, (color, _) in enumerate(_ZONES):
                axis.axhspan(
                    cuts[k], cuts[k + 1], color=color, lw=0, zorder=0
                )
        axis.set(xlim=(-0.6, 4.6), ylim=(0, top))
        for place, values, color in zip(
            range(5),
            (whole, *groups),
            (INK, *_SEASONS),
            strict=True,
        ):
            _draw_box(axis, place, values * scale, color)
        for value, text in ((tec, "TEC"), (pec, "PEC")):
            if np.isfinite(value) and value < top:
                axis.axhline(
                    value,
                    color=look.color("limit"),
                    lw=1.2,
                    ls="--" if text == "TEC" else "-",
                )
                axis.annotate(
                    f"{text} {short(value)}",
                    (1, value),
                    xycoords=("axes fraction", "data"),
                    xytext=(-3, 2),
                    textcoords="offset points",
                    ha="right",
                    fontsize=look.font_size * 0.8,
                    color=look.color("limit"),
                    zorder=6,
                    bbox={
                        "fc": "white",
                        "ec": "none",
                        "alpha": 0.8,
                        "pad": 0.6,
                    },
                )
        axis.axvline(0.5, color="#b8bec6", lw=0.9)
        axis.set_xticks(
            range(5),
            [look.say("All")]
            + [_two_lines(look, q) for q in QUARTERS],
            fontsize=look.font_size * 0.8,
        )
        axis.set_ylabel(unit)
        look.finish(axis, look.name(name), legend=False, grid="y")
    _shared_legend(
        axes,
        ax,
        [
            *(Patch(color=c, label=look.say(t)) for c, t in _ZONES),
            _dot(QUIET, look.say("Sample")),
        ],
        look,
    )
    return out


def _two_lines(look: Look, quarter: str) -> str:
    first, last = quarter.split("-")
    return f"{look.name(first)}-\n{look.name(last)}"


def _by_quarter(quality: SedimentQuality, name: str) -> list[Any]:
    dates = middle_of(quality.data_)
    season = (dates.dt.month.to_numpy() % 12) // 3
    values = quality.data_[name].to_numpy()
    good = np.isfinite(values)
    return [values[good & (season == k)] for k in range(4)]


def _draw_box(
    ax: Axes, place: int, values: np.ndarray, color: str
) -> None:
    if not len(values):
        return
    ax.boxplot(
        [values],
        positions=[place],
        widths=0.6,
        showfliers=False,
        patch_artist=True,
        manage_ticks=False,
        boxprops={"fc": "white", "ec": color, "lw": 1.5},
        medianprops={"color": color, "lw": 2.4},
        whiskerprops={"color": color, "lw": 1.2},
        capprops={"color": color, "lw": 1.2},
        zorder=3,
    )
    spread = 0.2 * np.sin(np.arange(len(values)) * 2.4)
    ax.scatter(
        place + spread, values, s=9, color=color, alpha=0.5, lw=0,
        zorder=4,
    )  # fmt: skip


def plot_trend(
    quality: SedimentQuality, names: list[str], ax: Any, look: Look
) -> Any:
    axes, out = _panels(names, ax, look, 3.3)
    dates = middle_of(quality.data_)
    season = (dates.dt.month.to_numpy() % 12) // 3
    time = (dates - dates.min()).dt.days.to_numpy() / 365.25
    for axis, name in zip(axes, names, strict=True):
        values = quality.data_[name].to_numpy()
        good = np.isfinite(values)
        unit, scale = _unit_of(np.nanmax(values))
        axis.plot(
            dates[good],
            values[good] * scale,
            color="#b8bec6",
            lw=0.9,
            zorder=2,
        )
        for k, color in enumerate(_SEASONS):
            part = good & (season == k)
            axis.scatter(
                dates[part],
                values[part] * scale,
                s=24,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
        row = quality.trends_.loc[name]
        text = look.say("no trend calculated")
        if np.isfinite(row["trend"]):
            median = np.median(values[good])
            away = time - np.median(time[good])
            slope, low, high = (
                row[c] / 100 * median for c in ("trend", "low", "high")
            )
            sure = row["p_value"] < 0.1
            order = np.argsort(time)
            ends = np.array(
                [median + low * away, median + high * away]
            )
            axis.fill_between(
                dates.iloc[order],
                np.maximum(ends.min(axis=0), 0)[order] * scale,
                ends.max(axis=0)[order] * scale,
                color=INK,
                alpha=0.1,
                lw=0,
            )
            axis.plot(
                dates.iloc[order],
                (median + slope * away)[order] * scale,
                color=INK,
                lw=2,
                ls="-" if sure else "--",
                zorder=4,
            )
            text = look.say(
                "{s} {u} each year ({p:+.1f}%)",
                s=("+" if slope >= 0 else "-")
                + short(abs(slope) * scale),
                u=unit,
                p=row["trend"],
            )
            text += "\n" + (
                look.say("sure trend")
                if sure
                else look.say(
                    "not sure (p = {p:.2f})", p=row["p_value"]
                )
            )
        # Room for the text above the highest sample.
        top = 1.35 * np.nanmax(values) * scale
        tec = quality.table_.loc[name, "tec"] * scale
        if tec < top:
            axis.axhline(
                tec, color=look.color("limit"), lw=1.2, ls="--"
            )
            axis.annotate(
                "TEC",
                (1, tec),
                xycoords=("axes fraction", "data"),
                xytext=(-3, 2),
                textcoords="offset points",
                ha="right",
                color=look.color("limit"),
                fontsize=look.font_size * 0.8,
            )
        axis.set_ylim(0, top)
        axis.set_ylabel(unit)
        look.note(axis, text)
        look.dates(axis)
        look.finish(axis, look.name(name), legend=False)
    _shared_legend(
        axes,
        ax,
        [
            *(
                _dot(c, _two_lines(look, q).replace("\n", ""))
                for c, q in zip(_SEASONS, QUARTERS, strict=True)
            ),
            Line2D([], [], color=INK, lw=2, label=look.say("Trend")),
            Patch(
                color=INK, alpha=0.12, label=look.say("90% interval")
            ),
        ],
        look,
    )
    return out


def plot_season(
    quality: SedimentQuality, names: list[str], ax: Any, look: Look
) -> Any:
    axes, out = _panels(names, ax, look)
    for axis, name in zip(axes, names, strict=True):
        groups = _by_quarter(quality, name)
        whole = np.concatenate(groups)
        unit, scale = _unit_of(whole.max())
        for place, (values, color) in enumerate(
            zip(groups, _SEASONS, strict=True)
        ):
            _draw_box(axis, place, values * scale, color)
        axis.set_xticks(
            range(4), [_two_lines(look, q) for q in QUARTERS]
        )
        axis.set(
            xlim=(-0.6, 3.6), ylim=(0, 1.35 * whole.max() * scale)
        )
        axis.set_ylabel(unit)
        row = quality.trends_.loc[name]
        text = look.say("no clear season")
        if row["season_p_value"] < 0.05:
            text = look.say(
                "x{x:.2f} in {s}",
                x=row["season_ratio"],
                s=_two_lines(look, row["season"]).replace("\n", ""),
            )
        look.note(axis, text)
        look.finish(axis, look.name(name), legend=False, grid="y")
    return out


def _mass(largest: float) -> tuple[str, float]:
    """Choose g, kg or t, from a value in kg."""
    if largest >= 2e3:
        return "t", 1e3
    if largest < 1:
        return "g", 1e-3
    return "kg", 1.0


def plot_contaminants(
    flux: ContaminantFlux,
    names: list[str],
    period: str,
    ax: Any,
    look: Look,
) -> Any:
    axes, out = _panels(names, ax, look, 3.3)
    for axis, name in zip(axes, names, strict=True):
        table = flux.by(period, name)
        unit, scale = _mass(table["high"].max())
        load = table["load"].to_numpy() / scale
        known = load * table["sampled"].fillna(0).to_numpy() / 100
        draw_bars(
            axis,
            known,
            load - known,
            table["low"].to_numpy() / scale,
            table["high"].to_numpy() / scale,
            look if len(table) <= 6 else _without_numbers(look),
        )
        x = np.arange(len(table))
        every = max(1, -(-len(x) // 6))
        labels = _month_or_year(look, table.index)
        axis.set_xticks(x[::every], labels[::every])
        axis.set_ylabel(f"{look.say('Load')} ({unit})")
        look.finish(axis, look.name(name), legend=False, grid="y")
    _shared_legend(
        axes,
        ax,
        [
            Patch(
                color=look.color("matter"),
                label=look.say("During a sample"),
            ),
            Patch(
                fc=look.color("estimated"),
                ec="white",
                hatch=_HATCH,
                label=look.say(
                    "From the median of low water or flood"
                ),
            ),
            Line2D(
                [],
                [],
                color=INK,
                marker="_",
                label=look.say("90% interval"),
            ),
        ],
        look,
    )
    return out


def _without_numbers(look: Look) -> Look:
    return dataclasses.replace(look, numbers=False)


def plot_contents(
    flux: ContaminantFlux, names: list[str], ax: Any, look: Look
) -> Any:
    axes, out = _panels(names, ax, look, 3.3)
    dates = flux._middle.to_numpy()
    wet = flux._wet
    for axis, name in zip(axes, names, strict=True):
        k = list(flux.substances_).index(name)
        values, known = flux._content[k], flux._known[k]
        unit, scale = _unit_of(np.nanmax(values))
        top = 1.15 * np.nanmax(values) * scale
        axis.fill_between(
            dates,
            0,
            np.where(wet, top, np.nan),
            step="mid",
            color=look.color("water"),
            alpha=0.18,
            lw=0,
        )
        axis.plot(
            dates,
            np.where(known, np.nan, values * scale),
            color=look.color("estimated"),
            lw=2.4,
        )
        axis.plot(
            dates,
            np.where(known, values * scale, np.nan),
            color=look.color("matter"),
            lw=3.2,
            solid_capstyle="butt",
        )
        axis.set_ylim(0, top)
        axis.set_ylabel(unit)
        look.dates(axis)
        look.finish(axis, look.name(name), legend=False)
    _shared_legend(
        axes,
        ax,
        [
            Line2D([], [], color=look.color("matter"), lw=3,
                   label=look.say("Sample")),
            Line2D([], [], color=look.color("estimated"), lw=2.4,
                   label=look.say("Median of low water or flood")),
            Patch(color=look.color("water"), alpha=0.25,
                  label=look.say("Flood")),
        ],
        look,
    )  # fmt: skip
    return out


def plot_contaminant_regime(
    flux: ContaminantFlux, names: list[str], ax: Any, look: Look
) -> Axes:
    """Draw the months of the water, matter and contaminants."""
    parts = regime_of(flux.flux_)
    months = flux.flux_._place("month of the year")[0]
    loads = flux.by("month of the year").reindex(months)
    matter = flux.flux_.by("month of the year")["load"].reindex(months)
    for name in names:
        # The mean content of a month goes with its usual matter.
        load = parts["Suspended matter"] * (loads[name] / matter)
        parts[name] = (100 * load / load.sum()).to_numpy()
    return plot_regime(parts, months, names, ax, look)
