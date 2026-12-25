"""Figures of the rivers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.signal import find_peaks

from ..exceptions import ValidationError
from ..plotting import fit_log_axis
from ..plotting._frame import apply_look
from ..plotting._look import INK, QUIET, Look

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._flux import SedimentFlux
    from ._gaps import GapFiller
    from ._rating import SedimentRating
    from ._turbidity import TurbidityCurve

# Titles and units of the usual columns.
_TITLES = {
    "flow": ("Flow", "m$^3$/s"),
    "concentration": ("Suspended matter", "mg/L"),
    "turbidity": ("Turbidity", ""),
}
_ROLES = {"flow": "water", "concentration": "matter"}
_HATCH = "////"
_MANY = 500
# Lines that stay apart from the bars of the water and the matter.
_LINES = (
    "#00b894",
    "#6a4ce2",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#f47230",
)


def label_of(look: Look, name: str) -> str:
    """Return the label of an axis for a column."""
    title, unit = _TITLES.get(name, ("", ""))
    if not title:
        return look.name(name)
    return look.say(title) + (f" ({unit})" if unit else "")


def _role(name: str) -> str:
    return _ROLES.get(name, "matter")


def short(value: float) -> str:
    """Write a number with three figures, without exponent."""
    if not np.isfinite(value) or value == 0:
        return "0" if value == 0 else ""
    digits = max(0, 2 - int(np.floor(np.log10(abs(value)))))
    text = f"{value:,.{min(digits, 6)}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(",", " ")


# -- curves ------------------------------------------------------


def plot_turbidity(
    curve: TurbidityCurve, ax: Axes | None, look: Look
) -> Axes:
    x = curve.data_["turbidity"].to_numpy()
    y = curve.data_["concentration"].to_numpy()
    line = np.geomspace(*curve.range_, 200)
    values = curve.predict(line, return_interval=True)
    below = None
    if ax is None:
        _, (ax, below) = look.stack((3.4, 1), (7.4, 6.6), sharex=True)
    _draw_law(ax, x, y, line, values, look, "Samples")
    power = (
        ""
        if curve.method_ == "linear"
        else f"$^{{{curve.power_:.2f}}}$"
    )
    look.note(
        ax,
        f"C = {curve.factor_:.3g} T{power}\n"
        f"R$^2$ = {curve.r2_:.2f}\n"
        + look.say("{n} samples", n=len(x))
        + "\n"
        + look.say("usual error x{x:.2f}", x=curve.error_factor_),
    )
    last = ax
    if below is not None:
        last = below
        ratio = y / curve.predict(x)
        low, high = (v / values[0] for v in values[1:])
        below.fill_between(
            line, low, high, color=look.color("estimated"), alpha=0.25
        )
        below.axhline(1, color=INK, lw=1)
        below.vlines(x, 1, ratio, color=QUIET, lw=0.8)
        below.plot(
            x, ratio, "o", ms=5, color=look.color("matter"), mec="w"
        )
        most = 1.15 * max(2, ratio.max(), 1 / ratio.min())
        fit_log_axis(below.yaxis, np.r_[1 / most, most])
        below.set_ylim(1 / most, most)
        below.set_ylabel(look.say("Sample / curve"))
        look.finish(below, legend=False)
        look.mark((ax, below))
    last.set_xlabel(look.say("Turbidity"))
    title = look.heading(look.say("Suspended matter and turbidity"))
    return look.finish(ax, title, drop=40 if below is None else 8)


def plot_rating(
    rating: SedimentRating, ax: Axes | None, look: Look
) -> Axes:
    x = rating.data_["flow"].to_numpy()
    y = rating.data_["concentration"].to_numpy()
    line = np.geomspace(x.min(), x.max(), 300)
    values = rating.predict(line, return_interval=True)
    above = None
    if ax is None:
        _, (above, ax) = look.stack((1, 3.4), (8, 7), sharex=True)
    _draw_law(ax, x, y, line, values, look, "Measurements")
    edges = np.geomspace(x.min(), x.max() * (1 + 1e-9), 13)
    place = np.digitize(x, edges[1:-1])
    groups = [
        (np.sqrt(edges[k] * edges[k + 1]), y[place == k])
        for k in range(12)
        if (place == k).sum() >= 5
    ]
    if len(x) >= 60 and groups:
        middle = np.array([np.median(g) for _, g in groups])
        ends = np.array(
            [np.quantile(g, (0.25, 0.75)) for _, g in groups]
        )
        ax.errorbar(
            [c for c, _ in groups],
            middle,
            yerr=np.abs(ends.T - middle),
            fmt="o",
            ms=6,
            color=INK,
            mec="white",
            elinewidth=1.3,
            label=look.say("Median and quartiles"),
            zorder=5,
        )
    law = rating._law
    last = "Q" if not law.shift else f"(Q - {law.shift:.3g})"
    last = f"C = {law.last_factor:.3g} {last}"
    last += f"$^{{{law.slopes[-1]:.2f}}}$"
    text = last
    if np.isfinite(rating.limit_):
        text = f"C = {rating.factor_:.3g} Q$^{{{law.slopes[0]:.2f}}}$"
        text += "\n" + look.say(
            "above {q:.3g} m$^3$/s: ", q=rating.limit_
        )
        text += last
        for axis in filter(None, (ax, above)):
            axis.axvline(
                rating.limit_,
                color=look.color("limit"),
                ls="--",
                lw=1.2,
                label=look.say("Change of slope")
                if axis is ax
                else None,
            )
    look.note(
        ax,
        f"{text}\nR$^2$ = {rating.r2_:.2f}, "
        + look.say("usual error x{x:.2f}", x=rating.error_factor_),
    )
    ax.set_xlabel(label_of(look, "flow"))
    title = look.heading(look.say("Suspended matter and flow"))
    if above is not None:
        _draw_classes(above, x, y, look)
        look.finish(above, title, legend=False)
        look.mark((above, ax))
        title = ""
    return look.finish(ax, title)


def _draw_classes(
    ax: Axes, x: np.ndarray, y: np.ndarray, look: Look
) -> None:
    """Draw the time and the matter that pass in each flow."""
    edges = np.geomspace(x.min(), x.max() * (1 + 1e-9), 21)
    for weight, role, label in (
        (np.ones_like(x), "water", "Measurements"),
        (x * y, "matter", "Matter that they carry"),
    ):
        part, _ = np.histogram(x, edges, weights=weight)
        part = 100 * part / part.sum()
        color = look.color(role)
        ax.stairs(part, edges, fill=True, color=color, alpha=0.25)
        ax.stairs(
            part, edges, color=color, lw=1.4, label=look.say(label)
        )
    ax.set_ylim(0)
    ax.set_ylabel(look.say("Part (%)"))
    ax.legend(frameon=False, loc="best")


def _draw_law(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    line: np.ndarray,
    values: tuple[np.ndarray, ...],
    look: Look,
    label: str,
) -> None:
    middle, low, high = values
    color = look.color("estimated")
    fit_log_axis(ax.xaxis, x)
    fit_log_axis(ax.yaxis, np.r_[y, middle])
    _draw_cloud(ax, x, y, look, label)
    ax.fill_between(
        line,
        low,
        high,
        color=color,
        alpha=0.22,
        lw=0,
        label=look.say("90% interval"),
    )
    for edge in (low, high):
        ax.plot(line, edge, color=color, lw=0.9, ls="--")
    ax.plot(
        line,
        middle,
        color=look.color("limit"),
        lw=look.line_width + 0.8,
        label=look.say("Curve"),
        zorder=4,
    )
    ax.set_ylabel(label_of(look, "concentration"))


def _draw_cloud(
    ax: Axes, x: np.ndarray, y: np.ndarray, look: Look, label: str
) -> None:
    """Draw points, or their number in small cells if many."""
    if len(x) <= _MANY:
        ax.plot(
            x,
            y,
            "o",
            ms=6,
            color=look.color("matter"),
            mec="white",
            mew=0.7,
            alpha=0.85,
            label=look.say(label),
            zorder=3,
        )
        return
    good = (x > 0) & (y > 0)
    cells = ax.hexbin(
        x[good],
        y[good],
        xscale="log",
        yscale="log",
        gridsize=70,
        mincnt=1,
        bins="log",
        cmap="Blues",
        linewidths=0.1,
        extent=np.log10([*ax.get_xlim(), *ax.get_ylim()]),
        zorder=2,
    )
    # Keep the light cells visible on white.
    cells.set_clim(0.35, None)
    bar = ax.inset_axes([0.66, 0.07, 0.3, 0.022])
    ax.figure.colorbar(cells, cax=bar, orientation="horizontal")
    bar.set_title(look.say(label), fontsize=look.font_size * 0.85)
    bar.tick_params(labelsize=look.font_size * 0.8)
    bar.minorticks_off()


# -- series ------------------------------------------------------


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


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the first and last place of each run of True."""
    edge = np.diff(np.r_[0, mask.astype(int), 0])
    return list(
        zip(
            np.flatnonzero(edge == 1),
            np.flatnonzero(edge == -1) - 1,
            strict=True,
        )
    )


def _draw_water(
    ax: Axes, table: pd.DataFrame, look: Look, unit: bool = True
) -> None:
    color = look.color("water")
    ax.fill_between(
        table["date"], 0, table["flow"], color=color, alpha=0.3, lw=0
    )
    ax.plot(
        table["date"], table["flow"], color=color, lw=look.line_width
    )
    top = np.nanmax(table["flow"].to_numpy(dtype=float))
    ax.set_ylim(0, 1.12 * top if top > 0 else 1)
    if unit:
        ax.set_ylabel(label_of(look, "flow"))


def _draw_rain(ax: Axes, table: pd.DataFrame, look: Look) -> None:
    """Draw the rain from the top, as hydrologists do."""
    ax.vlines(
        table["date"],
        0,
        table["rain"],
        color=look.color("water"),
        lw=max(0.5, min(3.0, 500 / len(table))),
    )
    top = np.nanmax(table["rain"].to_numpy(dtype=float))
    ax.set_ylim(1.1 * top if top > 0 else 1, 0)
    ax.set_ylabel(look.say("Rain (mm)"))


def _shade(
    ax: Axes, spans: list[tuple[Any, Any]], look: Look, role: str
) -> None:
    for first, last in spans[:200]:
        ax.axvspan(
            first,
            last,
            color=look.color(role),
            alpha=0.12,
            lw=0,
            zorder=0,
        )


def _mark_floods(
    ax: Axes,
    table: pd.DataFrame,
    name: str,
    look: Look,
    unit: str,
    number: int = 3,
) -> None:
    """Write the date and the value of the largest peaks."""
    if not look.notes:
        return
    values = table[name].to_numpy(dtype=float)
    filled = np.r_[-np.inf, np.nan_to_num(values), -np.inf]
    apart = max(1, len(values) // 9)
    peaks = find_peaks(filled, distance=apart)[0] - 1
    peaks = peaks[np.argsort(-values[peaks])][:number]
    peaks = peaks[values[peaks] > 2 * np.nanmedian(values)]
    shape = look.date_format or "%Y-%m-%d"
    low, high = ax.get_ylim()
    log = ax.get_yscale() == "log"
    # Leave room above the highest peak for the text.
    ax.set_ylim(
        low,
        high * (high / low) ** 0.18
        if log
        else high + 0.25 * (high - low),
    )
    for k in peaks:
        date = table["date"].iloc[k]
        late = k > 0.85 * len(values)
        ax.annotate(
            f"{short(values[k])} {unit}\n{date.strftime(shape)}",
            (date, values[k]),
            xytext=(-6 if late else 6, 3),
            textcoords="offset points",
            ha="right" if late else "left",
            va="bottom",
            fontsize=look.font_size * 0.78,
            color=INK,
            zorder=7,
        )
        ax.plot(date, values[k], "v", ms=5, color=INK, zorder=7)


def _draw_source(
    ax: Axes,
    table: pd.DataFrame,
    name: str,
    look: Look,
    role: str | None = None,
) -> None:
    """Draw a series, with the estimated parts in another color."""
    guess = (table["source"] != "measured").to_numpy()
    values = table[name].to_numpy(dtype=float)
    dates = table["date"].to_numpy()
    # A line reaches the measured values at both sides of a gap.
    wide = guess | np.r_[guess[1:], False] | np.r_[False, guess[:-1]]
    ax.plot(
        dates,
        np.where(guess, np.nan, values),
        color=look.color(role or _role(name)),
        lw=look.line_width,
        label=look.say("Measured"),
        zorder=4,
    )
    if np.isfinite(values[guess]).any():
        ax.plot(
            dates,
            np.where(wide, values, np.nan),
            color=look.color("estimated"),
            lw=look.line_width + 0.2,
            label=look.say("Estimated"),
            zorder=3,
        )


def _gap_spans(table: pd.DataFrame) -> list[tuple[Any, Any]]:
    guess = (table["source"] != "measured").to_numpy()
    dates = table["date"].reset_index(drop=True)
    last = len(dates) - 1
    return [
        (dates[max(a - 1, 0)], dates[min(b + 1, last)])
        for a, b in _runs(guess)
    ]


def _strips(
    table: pd.DataFrame, target: str
) -> list[tuple[str, float]]:
    """Return what to draw above a series, with its height."""
    out = []
    for name, height in (("rain", 0.55), ("flow", 0.9)):
        if name in table and name != target:
            values = table[name].to_numpy(dtype=float)
            if np.isfinite(values).any():
                out.append((name, height))
    return out


def _stack_above(
    table: pd.DataFrame, target: str, look: Look, size: Any
) -> tuple[list[Axes], Axes]:
    """Return the strips already drawn, and the main axes."""
    strips = _strips(table, target)
    ratios = (*(h for _, h in strips), 2.2)
    _, axes = look.stack(ratios, size, sharex=True)
    for axis, (name, _) in zip(axes, strips, strict=False):
        draw = _draw_rain if name == "rain" else _draw_water
        draw(axis, table, look)
        look.finish(axis, legend=False)
    look.mark(axes)
    return axes[:-1], axes[-1]


def plot_gaps(
    filler: GapFiller,
    start: str | None,
    end: str | None,
    ax: Axes | None,
    look: Look,
) -> Axes:
    table = _between(filler.data_, start, end)
    above: list[Axes] = []
    if ax is None:
        above, ax = _stack_above(table, filler.target, look, (11, 6.4))
    spans = _gap_spans(table)
    guess = (table["source"] != "measured").to_numpy()
    if guess.any():
        ax.fill_between(
            table["date"],
            table["low"].where(guess),
            table["high"].where(guess),
            color=look.color("estimated"),
            alpha=0.28,
            lw=0,
            label=look.say("90% interval"),
        )
    _draw_source(ax, table, filler.target, look)
    values = table[filler.target].to_numpy(dtype=float)
    look.values(ax.yaxis, np.r_[values, table["high"][guess]])
    for axis in (*above, ax):
        _shade(axis, spans, look, "estimated")
    if look.notes and len(spans) <= 6:
        step = table["date"].diff().median()
        for first, last in spans:
            # A span goes from the last value to the next one.
            days = (last - first - step).total_seconds() / 86400
            ax.annotate(
                look.say("{n:.0f} days", n=days)
                if days >= 2
                else f"{24 * days:.0f} h",
                (first + (last - first) / 2, 1),
                xycoords=("data", "axes fraction"),
                xytext=(0, -4),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=look.font_size * 0.85,
                color=QUIET,
            )
    ax.set_ylabel(label_of(look, filler.target))
    look.dates(ax)
    title = look.heading(
        look.say(
            "{p:.0f}% of the series is estimated (method: {m})",
            p=filler.filled_,
            m=look.name(filler.method_),
        )
    )
    if above:
        above[0].set_title(title, loc="left", color=INK)
        apply_look(above[0], frame=False, grid=False)
        title = ""
    return look.finish(ax, title)


def plot_test(filler: GapFiller, ax: Axes | None, look: Look) -> Axes:
    ax = look.one(ax, (7, 7))
    table = filler._tables[filler.method_]
    true = table["measured"].to_numpy()
    found = table["estimate"].to_numpy()
    both = np.r_[true, found]
    fit_log_axis(ax.xaxis, both)
    fit_log_axis(ax.yaxis, both)
    _draw_cloud(ax, true, found, look, "Hidden values")
    ends = np.array(ax.get_xlim())
    ax.plot(ends, ends, color=INK, lw=1.4, label=look.say("Equal"))
    for k, factor in enumerate((2, 0.5)):
        ax.plot(
            ends,
            factor * ends,
            color=QUIET,
            lw=1,
            ls="--",
            label=look.say("Twice or half") if k == 0 else None,
        )
    ax.set(xlim=ends, ylim=ends)
    ax.set_aspect("equal")
    ax.set_xlabel(
        f"{label_of(look, filler.target)}: "
        + look.say("Measured").lower()
    )
    ax.set_ylabel(look.say("Estimated without them"))
    score = filler.scores_.loc[filler.method_]
    near = 100 * np.mean((found < 2 * true) & (found > true / 2))
    inside = 100 * np.mean(
        (true >= table["low"]) & (true <= table["high"])
    )
    look.note(
        ax,
        look.say("Method: {m}", m=look.name(filler.method_))
        + "\n"
        + look.say("usual error x{x:.2f}", x=score["error_factor"])
        + f"\nNSE = {score['nse']:.2f}\n"
        + look.say("{p:.0f}% between half and twice", p=near)
        + "\n"
        + look.say("{p:.0f}% inside the interval", p=inside),
    )
    return look.finish(
        ax, look.heading(look.say("Test on hidden periods"))
    )


def plot_methods(
    filler: GapFiller,
    start: str | None,
    end: str | None,
    ax: Axes | None,
    look: Look,
) -> Axes:
    """Draw the measured values, and what each method gave."""
    data = filler.data_
    if start is None and end is None:
        # The largest measured flood, with some days around it.
        measured = data[filler.target].where(
            data["source"] == "measured"
        )
        peak = data["date"].iloc[int(np.nanargmax(measured))]
        day = pd.Timedelta("1D")
        near = data["date"].between(peak - 20 * day, peak + 25 * day)
        table = data[near]
    else:
        table = _between(data, start, end)
    above: list[Axes] = []
    if ax is None:
        above, ax = _stack_above(table, filler.target, look, (11, 6.4))
    real = table[filler.target].where(table["source"] == "measured")
    ax.plot(
        table["date"],
        real,
        color=INK,
        lw=look.line_width + 0.8,
        label=look.say("Measured"),
        zorder=5,
    )
    names = list(filler.scores_.index)
    if len(names) == 1 and "season" in filler._tables:
        names = list(dict.fromkeys((*names, "season")))
    colors = look.color_of(["rating", "trees", "season"])
    every = [real.to_numpy(dtype=float)]
    for name in names:
        found = filler._tables[name]["estimate"].reindex(table.index)
        score = filler._factors[name]
        ax.plot(
            table["date"],
            found,
            color=colors[name],
            lw=look.line_width + 0.2,
            label=f"{look.name(name)} (x{score:.2f})",
        )
        every.append(found.to_numpy(dtype=float))
    look.values(ax.yaxis, np.concatenate(every))
    ax.set_ylabel(label_of(look, filler.target))
    look.dates(ax)
    title = look.heading(
        look.say(
            "Each value estimated without its period, by method "
            "(usual error)"
        )
    )
    if above:
        above[0].set_title(title, loc="left", color=INK)
        apply_look(above[0], frame=False, grid=False)
        title = ""
    return look.finish(ax, title)


# -- flux --------------------------------------------------------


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


def _holes(flux: SedimentFlux) -> list[tuple[Any, Any]]:
    dates = flux._dates
    return [
        (dates.iloc[k], dates.iloc[k + 1])
        for k in np.flatnonzero(flux._seconds == 0)
    ]


def plot_flux(
    flux: SedimentFlux,
    start: str | None,
    end: str | None,
    ax: Any,
    look: Look,
) -> np.ndarray:
    if ax is None:
        _, ax = look.stack((1, 1, 1.15), (11, 8.2), sharex=True)
    ax = np.asarray(ax, dtype=object).ravel()
    if len(ax) != 3:
        raise ValidationError(
            "`ax` must hold 3 axes for the view 'series', got "
            f"{len(ax)}."
        )
    table = _between(_with_breaks(flux), start, end)
    first, last = table["date"].iloc[[0, -1]]
    holes = [
        (max(a, first), min(b, last))
        for a, b in _holes(flux)
        if b > first and a < last
    ]
    target = (
        flux._filler.target
        if flux._filler is not None
        else "concentration"
    )
    guess = _gap_spans(table[table["source"] != "missing"])
    for axis, name, role, title, unit in (
        (ax[0], "flow", "water", "Flow", "m$^3$/s"),
        (ax[1], "concentration", "matter", "Suspended matter", "mg/L"),
        (ax[2], "flux", "flux", "Flux = flow x suspended matter",
         "t/d"),
    ):  # fmt: skip
        if name == "flow" and target != "flow":
            _draw_water(axis, table, look, unit=False)
        elif name == target or name == "flux":
            _draw_source(axis, table, name, look, role)
        else:
            axis.plot(
                table["date"],
                table[name],
                color=look.color(role),
                lw=look.line_width,
            )
        values = table[name].to_numpy(dtype=float)
        if name != "flow":
            look.values(axis.yaxis, values)
            axis.fill_between(
                table["date"],
                axis.get_ylim()[0],
                values,
                color=look.color(role),
                alpha=0.16,
                lw=0,
            )
        _shade(axis, holes, look, "none")
        if name != "flow":
            _shade(axis, guess, look, "estimated")
        _mark_floods(axis, table, name, look, unit)
        axis.set_ylabel(unit)
        look.finish(axis, look.say(title), legend=False)
    look.dates(ax[-1])
    ax[-1].set_xlim(first, last)
    handles = ax[-1].get_legend_handles_labels()[0]
    if holes:
        handles.append(
            Patch(
                color=look.color("none"),
                alpha=0.25,
                label=look.say("No data"),
            )
        )
    if len(handles) > 1:
        look.finish(ax[-1], look.say(title), handles=handles)
    if isinstance(look.title, str):
        ax[0].figure.suptitle(
            look.title, x=0.01, ha="left", fontweight="bold"
        )
    look.mark(ax)
    return ax


def draw_bars(
    ax: Axes,
    known: np.ndarray,
    guess: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    look: Look,
    texts: tuple[str, str] = ("Measured", "Estimated"),
) -> None:
    """Draw loads, their estimated part, interval and value."""
    x, load = np.arange(len(known)), known + guess
    color = look.color("matter")
    ax.bar(x, known, 0.72, color=color, label=look.say(texts[0]))
    if (guess > 0).any():
        ax.bar(
            x,
            guess,
            0.72,
            bottom=known,
            color=look.color("estimated"),
            edgecolor="white",
            hatch=_HATCH,
            lw=0,
            label=look.say(texts[1]),
        )
    draw_interval(ax, x, load, low, high, look)
    if look.numbers and len(x) <= 14:
        for place, value, top in zip(
            x, load, np.fmax(load, high), strict=True
        ):
            ax.annotate(
                short(value),
                (place, top),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=look.font_size * 0.85,
                color=INK,
            )
    ax.set_ylim(0, 1.14 * np.nanmax(np.fmax(load, high)))


def draw_interval(
    ax: Axes,
    x: np.ndarray,
    load: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    look: Look,
) -> None:
    ax.errorbar(
        x,
        load,
        yerr=np.fmax([load - low, high - load], 0),
        fmt="none",
        ecolor=INK,
        elinewidth=1.2,
        capsize=3.5,
        label=look.say("90% interval"),
        zorder=5,
    )


def _month_or_year(look: Look, names: Any) -> list[str]:
    return [look.name(str(n)) for n in names]


def plot_loads(
    flux: SedimentFlux, period: str, ax: Axes | None, look: Look
) -> Axes:
    table = flux.by(period)
    above = None
    if ax is None:
        _, (above, ax) = look.stack(
            (1, 2.8), (max(7.5, 0.7 * len(table) + 2), 6), sharex=True
        )
    unit, scale = _unit(table["high"].max())
    load = table["load"].to_numpy() / scale
    guess = load * table["estimated"].fillna(0).to_numpy() / 100
    draw_bars(
        ax,
        load - guess,
        guess,
        table["low"].to_numpy() / scale,
        table["high"].to_numpy() / scale,
        look,
    )
    x = np.arange(len(table))
    if period == "year" and len(table) > 1:
        ax.axhline(
            load.mean(),
            color=look.color("flux"),
            lw=1.3,
            ls="--",
            label=look.say("Mean: {v} {u}", v=short(load.mean()),
                           u=look.say(unit)),
        )  # fmt: skip
    names = _month_or_year(look, table.index)
    part = table["covered"].to_numpy() < 95
    if part.any() and len(names) <= 14 and look.notes:
        names = [
            f"{n}\n{c:.0f}%" if p else n
            for n, c, p in zip(
                names, table["covered"], part, strict=True
            )
        ]
        ax.set_xlabel(look.say("% = part of the time with data"))
    every = max(1, -(-len(names) // 16))
    ax.set_xticks(x[::every], names[::every])
    ax.set_ylabel(f"{look.say('Suspended matter')} ({look.say(unit)})")
    title = look.heading(
        look.say(
            "Load of each year"
            if period == "year"
            else "Load of each month, all years together"
        )
    )
    if above is not None:
        water = table["water"].to_numpy()
        big, power = ("km$^3$", 1e9) if water.max() >= 1e9 else (
            "Mm$^3$", 1e6)  # fmt: skip
        above.bar(x, water / power, 0.72, color=look.color("water"))
        above.set_ylabel(f"{look.say('Water')} ({big})")
        look.finish(above, title, legend=False, grid="y")
        look.mark((above, ax))
        title = ""
    drop = 40 + 16 * (part.any() and len(names) <= 14 and look.notes)
    return look.finish(ax, title, grid="y", drop=drop)


def plot_regime(
    parts: dict[str, np.ndarray],
    months: list[str],
    lines: list[str],
    ax: Axes | None,
    look: Look,
) -> Axes:
    """Draw the part of the year that passes in each month.

    Percent put the water, the matter and the contaminants on one
    scale, so that no second axis is needed.
    """
    ax = look.one(ax, (10, 5))
    x = np.arange(len(months))
    for shift, (name, role) in zip(
        (-0.2, 0.2),
        (("Water", "water"), ("Suspended matter", "matter")),
        strict=True,
    ):
        ax.bar(
            x + shift,
            parts[name],
            0.38,
            color=look.color(role),
            label=look.say(name),
        )
    colors = look.color_of(lines, _LINES)
    marks = "osD^vPX"
    for k, name in enumerate(lines):
        ax.plot(
            x,
            parts[name],
            color=colors[name],
            lw=look.line_width + 0.4,
            marker=marks[k % len(marks)],
            ms=5,
            mec="white",
            label=look.name(name),
        )
    ax.axhline(
        100 / 12,
        color=QUIET,
        lw=1,
        ls="--",
        label=look.say("Same in every month"),
    )
    ax.set_xticks(x, _month_or_year(look, months))
    ax.set_ylabel(look.say("Part of the year (%)"))
    ax.set_ylim(
        0, 1.14 * np.nanmax([np.nanmax(p) for p in parts.values()])
    )
    for name in ("Water", "Suspended matter"):
        top = int(np.nanargmax(parts[name]))
        if look.numbers and not lines:
            ax.annotate(
                f"{parts[name][top]:.0f}%",
                (top + (0.2 if name != "Water" else -0.2),
                 parts[name][top]),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=look.font_size * 0.85,
            )  # fmt: skip
    title = look.heading(look.say("Water and matter of each month"))
    return look.finish(ax, title, grid="y")


def regime_of(flux: SedimentFlux) -> dict[str, np.ndarray]:
    """Return the percent of water and matter of each month.

    The mean of each month corrects the days without data.
    """
    table = flux.by("month of the year")
    names = flux._place("month of the year")[0]
    table = table.reindex(names)
    days = np.array([_DAYS[n] for n in names])
    time = table["load"].to_numpy() / table["daily"].to_numpy()
    out = {}
    for name, column in (
        ("Water", "water"),
        ("Suspended matter", "load"),
    ):
        mean = table[column].to_numpy() / time * days
        out[name] = 100 * mean / np.nansum(mean)
    return out


_DAYS = dict(
    zip(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
         "Sep", "Oct", "Nov", "Dec"),
        (31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31),
        strict=True,
    )
)  # fmt: skip


def plot_total(
    flux: SedimentFlux,
    start: str | None,
    end: str | None,
    ax: Axes | None,
    look: Look,
) -> Axes:
    ax = look.one(ax, (11, 5))
    table = _between(flux.series_, start, end)
    total = table["total"] - table["total"].iloc[0]
    unit, scale = _unit(total.max())
    dates = table["date"]
    joined = _between(_with_breaks(flux), start, end)
    color = look.color("matter")
    line = (joined["total"] - table["total"].iloc[0]) / scale
    ax.fill_between(
        dates, total / scale, color=color, alpha=0.18, lw=0
    )
    ax.plot(
        joined["date"],
        line,
        color=color,
        lw=look.line_width + 0.8,
        label=look.say("Carried since the start"),
    )
    # The line is flat and dotted where nothing is known.
    jump = np.flatnonzero(flux._seconds[table.index[:-1]] == 0)
    for k, place in enumerate(jump):
        ax.plot(
            dates.iloc[[place, place + 1]],
            total.iloc[[place, place]] / scale,
            color=look.color("none"),
            lw=1.2,
            ls=":",
            label=look.say("No data") if k == 0 else None,
        )
    ax.set_ylim(0, 1.1 * total.max() / scale)
    ax.set_xlim(dates.iloc[0], dates.iloc[-1])
    ends = total.groupby(dates.dt.year).last()
    if look.notes and 1 < len(ends) <= 12:
        before = 0.0
        for year, value in ends.items():
            part = dates[dates.dt.year == year]
            ax.axvline(part.iloc[0], color="#b8bec6", lw=0.8)
            ax.annotate(
                f"+{short((value - before) / scale)}",
                (part.iloc[0] + (part.iloc[-1] - part.iloc[0]) / 2, 1),
                xycoords=("data", "axes fraction"),
                xytext=(0, -5),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=look.font_size * 0.85,
                color=color,
                fontweight="bold",
            )
            before = value
    ax.set_ylabel(f"{look.say('Suspended matter')} ({look.say(unit)})")
    look.dates(ax)
    title = look.heading(
        look.say("Suspended matter carried since the start")
    )
    return look.finish(ax, title)


def plot_double(
    flux: SedimentFlux, ax: Axes | None, look: Look
) -> Axes:
    """Draw the matter against the water, both since the start."""
    ax = look.one(ax, (7.4, 6.2))
    table = flux.series_
    water = np.r_[0.0, np.cumsum(flux._pairs(flux._flow))]
    total = table["total"].to_numpy()
    unit, scale = _unit(total[-1])
    big, power = (
        ("km$^3$", 1e9) if water[-1] >= 1e9 else ("Mm$^3$", 1e6)
    )
    water = water / power
    ax.plot(
        [0, water[-1]],
        [0, total[-1] / scale],
        color=QUIET,
        lw=1.2,
        ls="--",
        label=look.say(
            "Same concentration all the time: {v} mg/L",
            v=short(flux.concentration_),
        ),
    )
    ax.plot(
        water,
        total / scale,
        color=look.color("matter"),
        lw=look.line_width + 0.8,
        label=look.say("The river"),
    )
    years = table["date"].dt.year.to_numpy()
    for k in np.flatnonzero(np.diff(years)) + 1:
        ax.plot(
            water[k], total[k] / scale, "o", color=INK, ms=6, mec="w"
        )
        ax.annotate(
            str(years[k]),
            (water[k], total[k] / scale),
            xytext=(7, -3),
            textcoords="offset points",
            va="top",
            fontsize=look.font_size * 0.85,
        )
    ax.set(xlim=(0, None), ylim=(0, None))
    ax.set_xlabel(f"{look.say('Water since the start')} ({big})")
    ax.set_ylabel(f"{look.say('Suspended matter')} ({look.say(unit)})")
    title = look.heading(look.say("Matter against water"))
    return look.finish(ax, title, columns=1)


def plot_half_time(
    flux: SedimentFlux, ax: Axes | None, look: Look
) -> Axes:
    ax = look.one(ax, (7.4, 6))
    tons = np.diff(flux.series_["total"].to_numpy())
    share, load = flux._spread(tons)
    water, passed = flux._spread(flux._pairs(flux._flow))
    color = look.color("matter")
    ax.fill_between(share, load, share, color=color, alpha=0.14, lw=0)
    ax.plot(
        share,
        load,
        color=color,
        lw=look.line_width + 0.8,
        label=look.say("Suspended matter"),
    )
    ax.plot(
        water,
        passed,
        color=look.color("water"),
        lw=look.line_width + 0.8,
        label=look.say("Water"),
    )
    ax.plot(
        [0, 100],
        [0, 100],
        color=QUIET,
        lw=1,
        ls="--",
        label=look.say("Same all the time"),
    )
    for part in (50, 90):
        when = float(np.interp(part, load, share))
        ax.plot([0, when, when], [part, part, 0], color=INK, lw=0.9,
                ls=":")  # fmt: skip
        ax.plot(when, part, "o", color=color, ms=8, mec="white")
        ax.annotate(
            look.say(
                "{p}% of the matter\nin {t:.2g}% of the time",
                p=part,
                t=when,
            ),
            (when, part),
            xytext=(10, -5),
            textcoords="offset points",
            va="top",
            fontsize=look.font_size * 0.9,
            bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1},
        )
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_xlabel(
        look.say("Part of the time, highest values first (%)")
    )
    ax.set_ylabel(look.say("Part of the total (%)"))
    return look.finish(
        ax,
        look.heading(
            look.say("Time that carries the suspended matter")
        ),
    )


def _unit(largest: float) -> tuple[str, float]:
    """Choose tonnes, thousands or millions of tonnes."""
    if largest >= 2e6:
        return "Mt", 1e6
    if largest >= 2e4:
        return "thousand t", 1e3
    return "t", 1.0
