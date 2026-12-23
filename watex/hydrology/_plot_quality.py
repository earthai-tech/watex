"""Figures of the contaminants."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..exceptions import ValidationError
from ..plotting import (
    DATA,
    MARK,
    fit_log_axis,
    new_axes,
    tidy,
)
from ._plot import _INTERVAL, _date_axis
from ._quality import QUARTERS, middle_of

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._contaminants import ContaminantFlux
    from ._quality import SedimentQuality

_GRID = "#e7e7e7"
_UNSURE, _PEC = "#fbe3cf", "#c0392b"


def _panels(names: list[str], ax: Any, height: float = 3.0) -> Any:
    """Return one axes for each substance, and the array to return."""
    if ax is not None:
        axes = np.asarray(ax, dtype=object).ravel()
        if len(axes) != len(names):
            raise ValidationError(
                f"`ax` must hold {len(names)} axes, one for each "
                f"substance. Got {len(axes)}."
            )
        return axes, (axes if len(axes) > 1 else axes[0])
    columns = min(len(names), 3)
    rows = -(-len(names) // columns)
    _, grid = plt.subplots(
        rows,
        columns,
        figsize=(max(4.2 * columns, 7), height * rows + 0.6),
        layout="constrained",
        squeeze=False,
    )
    axes = grid.ravel()
    for spare in axes[len(names) :]:
        spare.remove()
    axes = axes[: len(names)]
    return axes, (axes if len(axes) > 1 else axes[0])


def _clean(ax: Axes, title: str, label: str) -> None:
    ax.set_title(title, loc="left", fontsize="medium")
    ax.set_ylabel(label)
    ax.grid(axis="y", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _legend(axes: Any, handles: list[Any]) -> None:
    axes[0].figure.legend(
        handles=handles,
        loc="outside lower left",
        ncols=len(handles),
        frameon=False,
        fontsize="small",
    )


def _unit_of(largest: float) -> tuple[str, float]:
    """Choose mg/kg or µg/kg."""
    return ("µg/kg", 1e3) if largest < 0.5 else ("mg/kg", 1.0)


def plot_limits(
    quality: SedimentQuality, names: list[str], ax: Axes | None
) -> Axes:
    table = quality.table_.loc[names]
    table = table[table["tec"].notna()]
    if table.empty:
        raise ValidationError(
            "No limit is known for these substances. Give yours with "
            "`limits`, or draw kind='trend'."
        )
    order = (table["median"] / table["tec"]).sort_values().index
    ax = new_axes(ax, (8.4, 1.6 + 0.46 * len(order)))
    every = []
    for row, name in enumerate(order):
        tec, pec = table.loc[name, ["tec", "pec"]]
        values = quality.data_[name].dropna().to_numpy() / tec
        every.append(values)
        ax.barh(
            row, pec / tec - 1, 0.72, left=1, color=_UNSURE, zorder=1
        )
        ax.plot(
            [pec / tec] * 2,
            [row - 0.36, row + 0.36],
            color=_PEC,
            lw=2,
            zorder=2,
        )
        spread = 0.24 * np.sin(np.arange(len(values)) * 2.4)
        ax.scatter(
            values,
            row + spread,
            s=9,
            color=DATA,
            alpha=0.45,
            linewidth=0,
            zorder=3,
        )
        ax.plot(
            np.median(values),
            row,
            "D",
            color=MARK,
            ms=7,
            mec="white",
            zorder=4,
        )
    ax.axvline(1, color="#222222", lw=1.2, zorder=2)
    ends = np.r_[np.concatenate(every), table["pec"] / table["tec"], 1]
    fit_log_axis(ax.xaxis, ends[ends > 0])
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Content divided by the first limit (TEC)")
    count = int((table["median"] > table["tec"]).sum())
    title = (
        f"{count} of {len(order)} substances are usually above their "
        "first limit"
    )
    for handle in (
        Line2D([], [], ls="", marker="o", color=DATA, label="Sample"),
        Line2D([], [], ls="", marker="D", color=MARK, label="Median"),
        Line2D([], [], color=_UNSURE, lw=7, label="Effects possible"),
        Line2D([], [], color=_PEC, lw=2, label="Second limit (PEC)"),
    ):
        ax.add_line(handle)
    tidy(ax, title, below=-0.95 / (1.0 + 0.46 * len(order)))
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color=_GRID, lw=0.8)
    return ax


def plot_trend(
    quality: SedimentQuality, names: list[str], ax: Any
) -> Any:
    axes, out = _panels(names, ax)
    dates = middle_of(quality.data_)
    warm = dates.dt.month.isin([6, 7, 8]).to_numpy()
    cold = dates.dt.month.isin([12, 1, 2]).to_numpy()
    for axis, name in zip(axes, names, strict=True):
        values = quality.data_[name].to_numpy()
        unit, scale = _unit_of(np.nanmax(values))
        for part, color in (
            (~warm & ~cold, "#b8bec6"),
            (warm, MARK),
            (cold, DATA),
        ):
            axis.scatter(
                dates[part],
                values[part] * scale,
                s=14,
                color=color,
                alpha=0.75,
                linewidth=0,
            )
        row = quality.trends_.loc[name]
        title = f"{name}: no trend calculated"
        if np.isfinite(row["trend"]):
            good = np.isfinite(values)
            time = (dates - dates.min()).dt.days.to_numpy() / 365.25
            median = np.median(values[good])
            slope = row["trend"] / 100 * median
            line = median + slope * (time - np.median(time[good]))
            sure = row["p_value"] < 0.1
            axis.plot(
                dates,
                line * scale,
                color="#222222",
                lw=1.8,
                ls="-" if sure else ":",
            )
            title = f"{name}: {row['trend']:+.1f}% each year" + (
                "" if sure else ", not sure"
            )
        axis.set_ylim(0, 1.08 * np.nanmax(values) * scale)
        _clean(axis, title, unit)
        _date_axis(axis)
    if ax is None:
        dot = {"ls": "", "marker": "o"}
        _legend(
            axes,
            [
                Line2D([], [], **dot, color=MARK, label="Jun-Aug"),
                Line2D(
                    [],
                    [],
                    **dot,
                    color=DATA,
                    label="Dec-Feb",
                ),
                Line2D(
                    [],
                    [],
                    **dot,
                    color="#b8bec6",
                    label="Other months",
                ),
                Line2D([], [], color="#222222", label="Trend"),
            ],
        )
    return out


def plot_season(
    quality: SedimentQuality, names: list[str], ax: Any
) -> Any:
    axes, out = _panels(names, ax)
    for axis, name in zip(axes, names, strict=True):
        values = quality.seasons_.loc[name].to_numpy(dtype=float)
        if not np.isfinite(values).any():
            _clean(axis, f"{name}: too few samples", "mg/kg")
            continue
        unit, scale = _unit_of(np.nanmax(values))
        colors = [
            MARK if v == np.nanmax(values) else DATA for v in values
        ]
        axis.bar(range(4), values * scale, 0.7, color=colors)
        axis.set_xticks(range(4), QUARTERS, fontsize="small")
        row = quality.trends_.loc[name]
        sure = row["season_p_value"] < 0.05
        _clean(
            axis,
            f"{name}: x{row['season_ratio']:.2f} in {row['season']}"
            if sure
            else f"{name}: no clear season",
            f"Median ({unit})",
        )
    return out


def _mass(largest: float) -> tuple[str, float]:
    """Choose g, kg or t, from a value in kg."""
    if largest >= 2e3:
        return "t", 1e3
    if largest < 1:
        return "g", 1e-3
    return "kg", 1.0


def plot_contaminants(
    flux: ContaminantFlux, names: list[str], period: str, ax: Any
) -> Any:
    axes, out = _panels(names, ax)
    for axis, name in zip(axes, names, strict=True):
        table = flux.by(period, name)
        unit, scale = _mass(table["high"].max())
        load = table["load"].to_numpy() / scale
        known = load * table["sampled"].fillna(0).to_numpy() / 100
        x = np.arange(len(table))
        axis.bar(x, known, 0.72, color=DATA)
        axis.bar(x, load - known, 0.72, bottom=known, color=MARK)
        axis.errorbar(
            x,
            load,
            yerr=np.maximum(
                [
                    load - table["low"] / scale,
                    table["high"] / scale - load,
                ],
                0,
            ),
            fmt="none",
            ecolor="#222222",
            elinewidth=1.1,
            capsize=3,
        )
        every = max(1, len(x) // 6) if period == "year" else 2
        axis.set_xticks(x[::every], list(table.index[::every]))
        _clean(axis, name, f"Load ({unit})")
    if ax is None:
        box = plt.Rectangle
        _legend(
            axes,
            [
                box((0, 0), 1, 1, color=DATA, label="During a sample"),
                box(
                    (0, 0),
                    1,
                    1,
                    color=MARK,
                    label="From the median of low water or flood",
                ),
                Line2D([], [], color="#222222", label=_INTERVAL),
            ],
        )
    return out


def plot_contents(
    flux: ContaminantFlux, names: list[str], ax: Any
) -> Any:
    axes, out = _panels(names, ax)
    dates = flux._middle.to_numpy()
    order: Callable[[str], int] = list(flux.substances_).index
    for axis, name in zip(axes, names, strict=True):
        k = order(name)
        values, known = flux._content[k], flux._known[k]
        unit, scale = _unit_of(np.nanmax(values))
        axis.plot(
            dates,
            np.where(known, np.nan, values * scale),
            color=MARK,
            lw=1.1,
        )
        axis.plot(
            dates,
            np.where(known, values * scale, np.nan),
            color=DATA,
            lw=1.8,
        )
        axis.set_ylim(0, 1.1 * np.nanmax(values) * scale)
        _clean(axis, name, unit)
        _date_axis(axis)
    if ax is None:
        _legend(
            axes,
            [
                Line2D([], [], color=DATA, lw=2, label="Sample"),
                Line2D(
                    [],
                    [],
                    color=MARK,
                    label="Median of low water or flood",
                ),
            ],
        )
    return out
