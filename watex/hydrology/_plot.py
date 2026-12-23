"""Figures of the rivers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import dates as mdates

from ..exceptions import ValidationError
from ..plotting import (
    DATA,
    FORBIDDEN,
    MARK,
    fit_log_axis,
    new_axes,
    tidy,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._flux import SedimentFlux
    from ._gaps import GapFiller
    from ._rating import SedimentRating
    from ._turbidity import TurbidityCurve

# Short names of the usual columns, with their unit.
_LABELS = {
    "flow": "Flow (m$^3$/s)",
    "concentration": "Suspended matter (mg/L)",
    "turbidity": "Turbidity",
}
_INTERVAL = "90% interval"
_WATER = "#7fb2ea"


def label_of(name: str) -> str:
    """Return the label of an axis for a column."""
    return _LABELS.get(name, name)


def plot_turbidity(curve: TurbidityCurve, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (7, 5))
    x = curve.data_["turbidity"].to_numpy()
    y = curve.data_["concentration"].to_numpy()
    line = np.geomspace(*curve.range_, 200)
    values = curve.predict(line, return_interval=True)
    _draw_law(ax, x, y, line, values, "Samples")
    ax.set_xlabel("Turbidity")
    power = (
        ""
        if curve.method_ == "linear"
        else f"$^{{{curve.power_:.2f}}}$"
    )
    return tidy(
        ax,
        f"C = {curve.factor_:.3g} T{power}   "
        f"(R$^2$ = {curve.r2_:.2f}, {len(x)} samples)",
        below=-0.28,
    )


def plot_rating(rating: SedimentRating, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (7, 5))
    x = rating.data_["flow"].to_numpy()
    y = rating.data_["concentration"].to_numpy()
    line = np.geomspace(x.min(), x.max(), 300)
    values = rating.predict(line, return_interval=True)
    _draw_law(ax, x, y, line, values, "Measured")
    if np.isfinite(rating.limit_):
        ax.axvline(
            rating.limit_,
            color=FORBIDDEN,
            linestyle=":",
            label=f"Limit: {rating.limit_:.3g} m$^3$/s",
        )
    ax.set_xlabel(label_of("flow"))
    powers = " then ".join(f"{b:.2f}" for b in rating.power_)
    return tidy(
        ax,
        f"Rating curve: power {powers}, usual error "
        f"x{rating.error_factor_:.2g}",
        below=-0.28,
    )


def _draw_law(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    line: np.ndarray,
    values: tuple[np.ndarray, ...],
    label: str,
) -> None:
    middle, low, high = values
    many = len(x) > 500
    ax.scatter(
        x,
        y,
        s=6 if many else 26,
        color=DATA,
        alpha=0.25 if many else 0.8,
        linewidth=0,
        rasterized=many,
        label=label,
    )
    ax.fill_between(
        line, low, high, color=MARK, alpha=0.18, lw=0, label=_INTERVAL
    )
    ax.plot(line, middle, color=MARK, lw=2, label="Curve")
    fit_log_axis(ax.xaxis, x)
    fit_log_axis(ax.yaxis, np.r_[y, middle])
    ax.set_ylabel(label_of("concentration"))


def _between(
    table: pd.DataFrame, start: str | None, end: str | None
) -> pd.DataFrame:
    """Keep the rows between two dates, the last one included."""
    limits = []
    for name, text in (("start", start), ("end", end)):
        try:
            period = None if text is None else pd.Period(text)
        except ValueError:
            raise ValidationError(
                f"`{name}` must be a date such as '2024-06' or "
                f"'2024-06-15', got {text!r}."
            ) from None
        limits.append(period)
    keep = np.ones(len(table), dtype=bool)
    if limits[0] is not None:
        keep &= (table["date"] >= limits[0].start_time).to_numpy()
    if limits[1] is not None:
        keep &= (table["date"] <= limits[1].end_time).to_numpy()
    if not keep.any():
        raise ValidationError(
            f"No value between {start} and {end}. The series goes "
            f"from {table['date'].iloc[0]:%Y-%m-%d} to "
            f"{table['date'].iloc[-1]:%Y-%m-%d}."
        )
    return table[keep]


def _date_axis(ax: Axes) -> None:
    place = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(place)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(place))


def _log_or_linear(ax: Axes, values: np.ndarray) -> None:
    """Use a logarithmic axis if the values need one."""
    values = values[np.isfinite(values) & (values > 0)]
    if values.size and values.max() / np.median(values) > 8:
        fit_log_axis(ax.yaxis, values)


def _draw_source(
    ax: Axes, table: pd.DataFrame, name: str, *, legend: bool = True
) -> None:
    """Draw a series, with the estimated parts in another color."""
    guess = (table["source"] != "measured").to_numpy()
    values = table[name].to_numpy()
    dates = table["date"].to_numpy()
    # A line reaches the measured values at both sides of a gap.
    wide = guess | np.r_[guess[1:], False] | np.r_[False, guess[:-1]]
    ax.plot(
        dates,
        np.where(guess, np.nan, values),
        color=DATA,
        lw=1.2,
        label="Measured" if legend else None,
        zorder=3,
    )
    if guess.any():
        ax.plot(
            dates,
            np.where(wide, values, np.nan),
            color=MARK,
            lw=1.2,
            label="Estimated" if legend else None,
            zorder=2,
        )


def plot_gaps(
    filler: GapFiller,
    start: str | None,
    end: str | None,
    ax: Axes | None,
) -> Axes:
    ax = new_axes(ax, (10, 4.4))
    table = _between(filler.data_, start, end)
    guess = (table["source"] != "measured").to_numpy()
    if guess.any():
        ax.fill_between(
            table["date"],
            table["low"].where(guess),
            table["high"].where(guess),
            color=MARK,
            alpha=0.2,
            lw=0,
            label=_INTERVAL,
        )
    _draw_source(ax, table, filler.target)
    _log_or_linear(ax, table[filler.target].to_numpy())
    ax.set_ylabel(label_of(filler.target))
    _date_axis(ax)
    return tidy(
        ax,
        f"{filler.filled_:.0f}% of the series is estimated "
        f"(method: {filler.method_})",
        below=-0.3,
    )


def plot_test(filler: GapFiller, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (6, 5.6))
    table = filler._tables[filler.method_]
    true, found = table["measured"], table["estimate"]
    many = len(table) > 500
    ax.scatter(
        true,
        found,
        s=5 if many else 22,
        color=DATA,
        alpha=0.25 if many else 0.8,
        linewidth=0,
        rasterized=many,
        label="Hidden values",
    )
    both = np.r_[true, found]
    fit_log_axis(ax.xaxis, both)
    fit_log_axis(ax.yaxis, both)
    ends = np.array(ax.get_xlim())
    ax.plot(ends, ends, color=FORBIDDEN, lw=1.5, label="Equal")
    ax.set_aspect("equal")
    ax.set_xlabel(f"{label_of(filler.target)}, measured")
    ax.set_ylabel("Estimated without them")
    score = filler.scores_.loc[filler.method_]
    return tidy(
        ax,
        f"Method {filler.method_!r}: usual error "
        f"x{score['error_factor']:.2f}, NSE {score['nse']:.2f}",
        below=-0.24,
    )


def _with_breaks(flux: SedimentFlux) -> pd.DataFrame:
    """Add an empty row in each gap, so that no line crosses it."""
    table = flux.series_
    gap = np.flatnonzero(flux._seconds == 0)
    if not len(gap):
        return table
    empty = pd.DataFrame(
        {"date": table["date"].iloc[gap] + pd.Timedelta("1s")}
    )
    empty["source"] = "missing"
    return pd.concat([table, empty]).sort_values(
        "date", ignore_index=True
    )


def plot_flux(
    flux: SedimentFlux, start: str | None, end: str | None, ax: Any
) -> np.ndarray:
    if ax is None:
        _, ax = plt.subplots(
            3, 1, figsize=(10, 7.4), sharex=True, layout="constrained"
        )
    ax = np.asarray(ax, dtype=object).ravel()
    if len(ax) != 3:
        raise ValidationError(
            "`ax` must hold 3 axes for the view 'series', got "
            f"{len(ax)}."
        )
    table = _between(_with_breaks(flux), start, end)
    ax[0].fill_between(
        table["date"], 0, table["flow"], color=_WATER, lw=0, alpha=0.6
    )
    ax[0].plot(table["date"], table["flow"], color=DATA, lw=1)
    ax[0].set_ylim(0)
    target = (
        flux._filler.target
        if flux._filler is not None
        else "concentration"
    )
    names = ("flow", "concentration", "flux")
    titles = (
        "Flow",
        "Suspended matter",
        "Flux = flow x suspended matter",
    )
    labels = ("m$^3$/s", "mg/L", "t/day")
    for axis, name, title, label in zip(
        ax, names, titles, labels, strict=True
    ):
        if name in (target, "flux"):
            _draw_source(axis, table, name, legend=name == "flux")
        elif name != "flow":
            axis.plot(table["date"], table[name], color=DATA, lw=1.2)
        if name != "flow":
            _log_or_linear(axis, table[name].to_numpy(dtype=float))
        axis.set_title(title, loc="left", fontsize="medium")
        axis.set_ylabel(label)
        axis.grid(axis="y", color="#e7e7e7", lw=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    _date_axis(ax[-1])
    if (table["source"] == "estimated").any() or (
        table["source"] == "season only"
    ).any():
        ax[-1].legend(
            loc="upper right", frameon=False, ncols=2, fontsize="small"
        )
    return ax


def plot_loads(
    flux: SedimentFlux, period: str, ax: Axes | None
) -> Axes:
    ax = new_axes(ax, (8, 4.4))
    table = flux.by(period)
    unit, scale = _unit(table["high"].max())
    load = table["load"] / scale
    guess = load * table["estimated"].fillna(0) / 100
    x = np.arange(len(table))
    ax.bar(x, load - guess, 0.7, color=DATA, label="Measured")
    if guess.any():
        ax.bar(
            x,
            guess,
            0.7,
            bottom=load - guess,
            color=MARK,
            label="Estimated",
        )
    ax.errorbar(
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
        elinewidth=1.2,
        capsize=4,
        label=_INTERVAL,
    )
    names = [str(n) for n in table.index]
    part = table["covered"] < 95
    if part.any() and len(names) <= 14:
        names = [
            f"{n}\n{c:.0f}% of the time"
            if p and len(names) <= 7
            else f"{n}\n{c:.0f}%"
            if p
            else n
            for n, c, p in zip(
                names, table["covered"], part, strict=True
            )
        ]
    every = max(1, len(names) // 14)
    ax.set_xticks(x[::every], names[::every])
    ax.set_ylabel(f"Suspended matter ({unit})")
    title = "Load of each " + (
        "month, all years together"
        if period == "month of the year"
        else period
    )
    return tidy(ax, title, below=-0.36)


def plot_total(
    flux: SedimentFlux,
    start: str | None,
    end: str | None,
    ax: Axes | None,
) -> Axes:
    ax = new_axes(ax, (10, 4.2))
    table = _between(flux.series_, start, end)
    total = table["total"] - table["total"].iloc[0]
    unit, scale = _unit(total.max())
    dates = table["date"]
    # The line is flat and dotted where nothing is known.
    jump = np.flatnonzero(flux._seconds[table.index[:-1]] == 0)
    joined = _with_breaks(flux)
    joined = _between(joined, start, end)
    ax.plot(
        joined["date"],
        (joined["total"] - table["total"].iloc[0]) / scale,
        color=DATA,
        lw=2,
        label="Carried since the start",
    )
    for k, place in enumerate(jump):
        ax.plot(
            dates.iloc[[place, place + 1]],
            total.iloc[[place, place]] / scale,
            color=FORBIDDEN,
            lw=1.2,
            ls=":",
            label="No data" if k == 0 else None,
        )
    ax.set_ylim(0)
    ax.set_ylabel(f"Suspended matter ({unit})")
    _date_axis(ax)
    return tidy(
        ax, "Suspended matter carried since the start", below=-0.3
    )


def plot_half_time(flux: SedimentFlux, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (6.4, 5))
    tons = np.diff(flux.series_["total"].to_numpy())
    share, load = flux._spread(tons)
    ax.plot(
        share, load, color=DATA, lw=2, label="Highest fluxes first"
    )
    ax.plot(
        [0, 100],
        [0, 100],
        color=FORBIDDEN,
        lw=1,
        ls=":",
        label="Same flux all the time",
    )
    half = flux.half_time_
    ax.plot([0, half, half], [50, 50, 0], color=MARK, lw=1.2)
    ax.plot(half, 50, "o", color=MARK, ms=8)
    ax.annotate(
        f"Half of the matter\nin {half:.2g}% of the time",
        (half, 50),
        xytext=(12, -4),
        textcoords="offset points",
        va="top",
    )
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_xlabel("Part of the time (%)")
    ax.set_ylabel("Part of the suspended matter (%)")
    return tidy(
        ax, "Time that carries the suspended matter", below=-0.28
    )


def _unit(largest: float) -> tuple[str, float]:
    """Choose tonnes, thousands or millions of tonnes."""
    if largest >= 2e6:
        return "Mt", 1e6
    if largest >= 2e4:
        return "thousand t", 1e3
    return "t", 1.0
