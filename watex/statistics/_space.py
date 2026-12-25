"""Tables and figures of the values along the line."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

from ..exceptions import ValidationError
from ..plotting import MARK, data_color
from ..plotting._look import read_look
from ..processing._work import Option, Work
from ._common import (
    LINES,
    QUANTITIES,
    enough,
    is_log,
    known_quantities,
    number,
    patterns,
    pick,
    quantity,
    set_axis,
    split,
)
from ._registry import view
from ._values import COLUMN, read_values

_ALONG = ("profile", *LINES)
_FEWEST = 10

# -- variogram ------------------------------------------------------


def _rows_of_levels(work: Work) -> list[np.ndarray]:
    """Return the rows that can be compared along the line."""
    if work.kind == "profile":
        return [np.arange(len(work.table))]
    shape, _ = patterns(work.survey().data[list("abmn")].to_numpy())
    counts = np.bincount(shape)
    levels = [
        np.flatnonzero(shape == i) for i in np.flatnonzero(counts > 3)
    ]
    if sum(map(len, levels)) < len(shape) / 2:
        # The electrodes are not regular: take close depths.
        depth = quantity(work, "depth")
        levels = [np.flatnonzero(r) for _, r in split(depth)]
    return levels


def _variogram(
    work: Work, column: str, lags: int, robust: bool
) -> tuple[pd.DataFrame, bool]:
    every = read_values(work, column)
    values = work.table[column].to_numpy(dtype=float)
    log = column in ("resistivity", "resistance") and (every > 0).all()
    shown = np.log(np.where(values > 0, values, np.nan))
    shown = shown if log else values
    x = quantity(work, "position")
    good = work.use & np.isfinite(shown)
    if good.sum() < _FEWEST:
        raise ValidationError(
            f"A variogram needs {_FEWEST} measurements or more."
        )
    away, change = [], []
    for rows in _rows_of_levels(work):
        rows = rows[good[rows]]
        i, j = np.triu_indices(len(rows), 1)
        away.append(np.abs(x[rows[i]] - x[rows[j]]))
        change.append(np.abs(shown[rows[i]] - shown[rows[j]]))
    away, change = np.concatenate(away), np.concatenate(change)
    # Over half of the line, few pairs are left and they are not
    # independent.
    apart = away > 1e-6
    far = np.ptp(x[good]) / 2
    away, change = away[apart], change[apart]
    if not away.size:
        raise ValidationError("All the measurements are at one place.")
    step = max(far / lags, away.min())
    group = np.round(away / step).astype(int)
    rows = []
    for one in range(1, lags + 1):
        some = change[group == one]
        if len(some) < 5:
            continue
        if robust:
            # Cressie and Hawkins (1980).
            size = np.sqrt(some).mean() ** 4
            size /= 0.457 + 0.494 / len(some)
        else:
            size = np.mean(some**2)
        rows.append(
            {
                "distance": away[group == one].mean(),
                "pairs": len(some),
                "half_variance": size / 2,
            }
        )
    if len(rows) < 3:
        raise ValidationError(
            "There are too few pairs for a variogram. Use fewer "
            "distances."
        )
    return pd.DataFrame(rows), log


def _fit_spherical(table: pd.DataFrame) -> tuple[float, float, float]:
    """Return the nugget, the sill over it, and the range (m)."""
    away = table["distance"].to_numpy()
    size = table["half_variance"].to_numpy()
    weight = np.sqrt(table["pairs"].to_numpy()) / away
    best = (np.inf, 0.0, 0.0, away[-1])
    for reach in np.geomspace(away[0], 2 * away[-1], 120):
        part = np.minimum(away / reach, 1)
        shape = 1.5 * part - 0.5 * part**3
        base = np.column_stack([np.ones(len(away)), shape])
        found, left = nnls(base * weight[:, None], size * weight)
        if left < best[0] - 1e-12:
            best = (left, found[0], found[1], reach)
    return best[1:]


_LAGS = Option(
    "lags",
    "Distances",
    12,
    "whole",
    low=4,
    high=60,
    tip="Into how many distances the first half of the line is cut.",
)
_ROBUST = Option(
    "robust",
    "Robust",
    True,
    "yes",
    tip="A few wrong values do not change it (Cressie and Hawkins).",
)


def _can_vary(work: Work) -> bool:
    return bool(work.use.sum() >= _FEWEST)


@view(
    "variogram",
    "Variogram",
    group="Space",
    makes="table",
    kinds=_ALONG,
    options=(COLUMN, _LAGS, _ROBUST),
    when=_can_vary,
)
def variogram(
    work: Work, *, column: str, lags: int, robust: bool
) -> pd.DataFrame:
    """How different two measurements are, against their distance. For
    a line, both have the same depth. For a resistivity, it uses the
    logarithms, and the usual difference is in percent.
    """
    table, log = _variogram(work, column, lags, robust)
    usual = np.sqrt(2 * table["half_variance"])
    table["usual_difference"] = 100 * np.expm1(usual) if log else usual
    nugget, sill, reach = _fit_spherical(table)
    part = np.minimum(table["distance"] / reach, 1)
    table["model"] = nugget + sill * (1.5 * part - 0.5 * part**3)
    return table.set_index("distance")


@view(
    "variogram_plot",
    "Variogram",
    group="Space",
    makes="figure",
    kinds=_ALONG,
    options=(COLUMN, _LAGS, _ROBUST),
    when=_can_vary,
)
def variogram_plot(
    work: Work, ax: Any, *, column: str, lags: int, robust: bool
) -> None:
    """The curve starts at the noise, called nugget, and rises until
    the distance where two places have nothing in common. If it starts
    high, the noise hides the ground.
    """
    look = read_look({})
    table, _ = _variogram(work, column, lags, robust)
    nugget, sill, reach = _fit_spherical(table)
    ax.plot(
        table["distance"],
        table["half_variance"],
        linestyle="none",
        marker="o",
        color=data_color(),
        label=look.say("Pairs of measurements"),
    )
    line = np.linspace(0, table["distance"].max(), 200)
    part = np.minimum(line / reach, 1)
    ax.plot(
        line,
        nugget + sill * (1.5 * part - 0.5 * part**3),
        color=MARK,
        linewidth=look.line_width + 0.4,
        label=look.say("Spherical model"),
    )
    total = nugget + sill
    share = 100 * nugget / total if total > 0 else 100
    text = look.say("Noise and small details: {p:.0f} %", p=share)
    if sill > 0 and reach < line[-1]:
        ax.axvline(
            reach, color=look.color("none"), linestyle="--", lw=1
        )
        text += "\n" + look.say("Range: {v} m", v=number(reach))
    look.note(ax, text, "lower right")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel(look.say("Distance between two places (m)"))
    ax.set_ylabel(look.say("Half of the variance"))
    look.finish(ax, look.heading(look.say("Variogram")))


# -- trend ----------------------------------------------------------


def _profile(
    work: Work, column: str
) -> tuple[pd.DataFrame, bool, float]:
    """Return the median along the line, without that of each depth."""
    every = read_values(work, column)
    log = column in ("resistivity", "resistance") and (every > 0).all()
    values = work.table[column].to_numpy(dtype=float)
    good = work.use & np.isfinite(values)
    shown = np.full(len(values), np.nan)
    shown[good] = np.log(values[good]) if log else values[good]
    middle = np.median(shown[good])
    if work.is_line:
        for _, rows in split(quantity(work, "depth")):
            rows = rows & good
            if rows.any():
                shown[rows] -= np.median(shown[rows]) - middle
    x = quantity(work, "position").round(3)
    parts = pd.Series(shown[good]).groupby(x[good])
    table = pd.DataFrame(
        {
            "middle": parts.median(),
            "low": parts.quantile(0.25),
            "high": parts.quantile(0.75),
        }
    )
    if len(table) < 5:
        raise ValidationError("A trend needs 5 places or more.")
    return table, log, middle


def _slope(table: pd.DataFrame) -> dict[str, float]:
    x, y = table.index.to_numpy(float), table["middle"].to_numpy()
    if np.ptp(y) < 1e-12:
        return dict(slope=0.0, base=y[0], low=0.0, high=0.0, p=1.0)
    slope, base, low, high = stats.theilslopes(y, x)
    p = stats.kendalltau(x, y).pvalue
    return dict(slope=slope, base=base, low=low, high=high, p=p)


def _can_trend(work: Work) -> bool:
    x = quantity(work, "position")[work.use]
    return len(np.unique(x.round(3))) >= 5


@view(
    "trend",
    "Trend along the line",
    group="Space",
    makes="table",
    kinds=_ALONG,
    options=(COLUMN,),
    when=_can_trend,
)
def trend(work: Work, *, column: str) -> pd.DataFrame:
    """Change of the value for 100 m, with its 95 % interval (Theil
    and Sen) and the test of Kendall. For a line, the median of each
    depth is taken out first. Close places are alike, so a p just
    under 0.05 is not a proof.
    """
    table, log, _ = _profile(work, column)
    found = _slope(table)

    def change(slope: float) -> float:
        return 100 * np.expm1(100 * slope) if log else 100 * slope

    return pd.DataFrame(
        {
            "change_for_100_m": [change(found["slope"])],
            "low": [change(found["low"])],
            "high": [change(found["high"])],
            "unit": ["%" if log else "of the value"],
            "kendall_p": [found["p"]],
            "places": [len(table)],
        },
        index=pd.Index([column], name="value"),
    )


@view(
    "trend_plot",
    "Trend along the line",
    group="Space",
    makes="figure",
    kinds=_ALONG,
    options=(COLUMN,),
    when=_can_trend,
)
def trend_plot(work: Work, ax: Any, *, column: str) -> None:
    """The median along the line, half of the values around it, and
    the straight trend. For a line, the change with the depth is taken
    out first.
    """
    look = read_look({})
    table, log, _ = _profile(work, column)
    found = _slope(table)
    show = np.exp if log else np.asarray
    x = table.index.to_numpy(float)
    if work.is_line:
        ax.fill_between(
            x,
            show(table["low"]),
            show(table["high"]),
            color=data_color(),
            alpha=0.2,
            linewidth=0,
            label=look.say("Half of the measurements"),
        )
    ax.plot(
        x,
        show(table["middle"]),
        color=data_color(),
        marker="o",
        markersize=3.5,
        linewidth=look.line_width,
        label=look.say("Median" if work.is_line else "Measured"),
    )
    ax.plot(
        x,
        show(found["base"] + found["slope"] * x),
        color=MARK,
        linestyle="--",
        linewidth=look.line_width + 0.4,
        label=look.say("Trend"),
    )
    set_axis(ax.yaxis, column, show(table[["low", "high"]]), look)
    ax.set_xlabel(look.say("Distance (m)"))
    if log:
        size = 100 * np.expm1(100 * found["slope"])
        title = look.say("{p:+.0f} % for 100 m", p=size)
    else:
        size = 100 * found["slope"]
        title = look.say("{v:+.3g} for 100 m", v=size)
    look.finish(ax, look.heading(title))


# -- map of the quality ---------------------------------------------

_MAPPED = {
    name: QUANTITIES[name]
    for name in (
        *("neighbours", "error", "phase_error"),
        *("geometric_factor", "deviation", "contact"),
        *("voltage", "current", "stack"),
    )
}


@view(
    "quality_map",
    "Map of the quality",
    group="Space",
    makes="figure",
    kinds=LINES,
    options=(pick("column", "Color", _MAPPED, "neighbours"),),
    when=enough,
)
def quality_map(work: Work, ax: Any, *, column: str) -> None:
    """The quality on the pseudosection, dark where it is bad. A dark
    diagonal is an electrode, a dark bottom is a weak signal, and a
    dark column at the same place is a limit in the ground.
    """
    from matplotlib import colors

    look = read_look({})
    if column not in known_quantities(work):
        raise ValidationError(f"These data have no {column}.")
    values = np.abs(quantity(work, column))
    good = work.use & np.isfinite(values)
    if not good.any():
        raise ValidationError(f"No measurement has a {column}.")
    x, y = quantity(work, "position"), quantity(work, "depth")
    low, high = np.percentile(values[good], [2, 98])
    if column == "neighbours":
        # A good line must not look bad.
        low, high = 0, max(high, 10)
    high = high if high > low else low + max(abs(low), 1) * 0.1
    log = column != "neighbours" and is_log(column, values[good])
    scale = colors.LogNorm if log else colors.Normalize
    # Less voltage, current or stacks is worse.
    turned = column in ("voltage", "current", "stack")
    order = np.argsort(values[good])[:: -1 if turned else 1]
    drawn = ax.scatter(
        x[good][order],
        y[good][order],
        c=values[good][order],
        cmap="YlOrRd_r" if turned else "YlOrRd",
        norm=scale(low, high),
        s=34,
        marker="s",
        edgecolor="#8a919c",
        linewidth=0.3,
    )
    ax.set_ylim(1.06 * y.max(), 0)
    ax.set_xlabel(look.say("Distance (m)"))
    ax.set_ylabel(look.say("Pseudo-depth (m)"))
    ax.figure.colorbar(
        drawn,
        ax=ax,
        label=look.say(QUANTITIES[column]),
        extend="max",
        pad=0.02,
    )
    title = look.say(
        "Usual value {v}", v=number(float(np.median(values[good])))
    )
    look.finish(ax, look.heading(title), legend=False)
