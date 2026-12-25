"""Tables and figures of the values."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..exceptions import ValidationError
from ..plotting import MARK, data_color
from ..plotting._look import read_look
from ..processing._work import Option, Work
from ..survey._names import name_arrays
from ._common import (
    MAD,
    compare,
    enough,
    frame,
    is_log,
    number,
    quantity,
    set_axis,
    split,
)
from ._registry import VALUES, value_names, view

COLUMN = Option(
    "column",
    "Value",
    "resistivity",
    "choice",
    choices=VALUES,
)
_MOST_BARS = 60
_BY = Option(
    "by",
    "Groups",
    "auto",
    "choice",
    choices={
        "auto": "Usual for these data",
        "depth": "Pseudo-depth or AB/2",
        "spacing": "Length of MN",
        "position": "Distance",
        "array": "Electrode array",
    },
    tip="A group with other values than its neighbours often has an "
    "error in common.",
)


def read_values(work: Work, column: str) -> np.ndarray:
    """Return the values in use of one column."""
    if column not in work.table:
        raise ValidationError(f"These data have no {column}.")
    values = work.table.loc[work.use, column].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValidationError("No measurement is left in use.")
    return values


@view("summary", "Summary", group="Values", makes="table")
def summary(work: Work) -> pd.DataFrame:
    """Count, median, spread and limits of each measured value. The
    robust deviation does not change with a few wrong values. If the
    usual deviation is much larger, look for them.
    """
    rows = {}
    for name in value_names(work):
        values = work.table.loc[work.use, name].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            continue
        low, middle, high = np.percentile(values, [25, 50, 75])
        rows[name] = {
            "count": values.size,
            "least": values.min(),
            "quarter": low,
            "median": middle,
            "three_quarters": high,
            "most": values.max(),
            "mean": values.mean(),
            "deviation": values.std(ddof=1) if values.size > 1 else 0,
            "robust_deviation": MAD
            * np.median(np.abs(values - middle)),
        }
    return pd.DataFrame(rows).T.rename_axis("value")


@view(
    "histogram",
    "Histogram",
    group="Values",
    makes="figure",
    options=(
        COLUMN,
        Option(
            "bins",
            "Bars",
            None,
            "whole",
            low=3,
            high=200,
            empty="auto",
        ),
        Option("density", "Smooth curve", True, "yes"),
    ),
)
def histogram(
    work: Work,
    ax: Any,
    *,
    column: str,
    bins: int | None,
    density: bool,
) -> None:
    """How many measurements have each value. A second group far from
    the others is another ground, or an error.
    """
    look = read_look({})
    values = read_values(work, column)
    log = is_log(column, values)
    shown = np.log10(values) if log else values
    # One extreme value would make thousands of bars.
    edges = np.histogram_bin_edges(shown, bins or "auto")
    if bins is None and len(edges) > _MOST_BARS + 1:
        edges = np.histogram_bin_edges(shown, _MOST_BARS)
    ax.hist(
        values,
        10**edges if log else edges,
        color=data_color(),
        alpha=0.6,
        edgecolor="white",
        linewidth=0.8,
        label=look.say("Measurements in use"),
    )
    if density and len(values) > 4 and np.ptp(shown) > 0:
        line = np.linspace(edges[0], edges[-1], 200)
        curve = stats.gaussian_kde(shown)(line)
        curve *= len(values) * (edges[1] - edges[0])
        ax.plot(
            10**line if log else line,
            curve,
            color="#0a3d56",
            linewidth=look.line_width,
            label=look.say("Smooth curve"),
        )
    middle = np.median(values)
    ax.axvline(
        middle,
        color=MARK,
        linewidth=2,
        label=look.say("Median {v}", v=number(middle)),
    )
    set_axis(ax.xaxis, column, values, look)
    ax.set_ylabel(look.say("Number of measurements"))
    look.finish(
        ax,
        look.heading(look.say("{n} measurements", n=len(values))),
        grid="y",
    )


def _groups(work: Work, by: str) -> tuple[str, list[Any]]:
    """Return the name of the groups, and their rows."""
    if by == "auto":
        if work.kind == "sounding":
            known = work.table["mn2"].notna().all()
            by = "spacing" if known else "depth"
        else:
            by = "depth" if work.is_line else "position"
    if by == "array":
        if not work.is_line:
            raise ValidationError("Only a line has several arrays.")
        names = np.asarray(
            name_arrays(work.table[list("abmn")].to_numpy(float))
        )
        parts = [(str(n), names == n) for n in pd.unique(names)]
    else:
        parts = [
            (number(value), rows)
            for value, rows in split(quantity(work, by))
        ]
    parts = [(name, rows & work.use) for name, rows in parts]
    return by, [(name, rows) for name, rows in parts if rows.any()]


@view(
    "groups",
    "Groups of measurements",
    group="Values",
    makes="table",
    options=(COLUMN, _BY),
)
def groups(work: Work, *, column: str, by: str) -> pd.DataFrame:
    """Median and spread of each depth, length of MN, part of the line
    or electrode array.
    """
    read_values(work, column)
    values = work.table[column].to_numpy(dtype=float)
    noise = (
        compare(work, column).percent if enough(work, column) else None
    )
    name, parts = _groups(work, by)
    rows = []
    for label, inside in parts:
        some = values[inside & np.isfinite(values)]
        if not some.size:
            continue
        middle = np.median(some)
        row = {
            name: label,
            "count": some.size,
            "median": middle,
            "robust_deviation": MAD * np.median(np.abs(some - middle)),
            "least": some.min(),
            "most": some.max(),
        }
        if noise is not None:
            near = noise[inside]
            near = near[np.isfinite(near)]
            row["difference_percent"] = (
                np.median(near) if near.size else np.nan
            )
        rows.append(row)
    return frame(rows, name)


@view(
    "boxes",
    "Boxes by group",
    group="Values",
    makes="figure",
    options=(COLUMN, _BY),
)
def boxes(work: Work, ax: Any, *, column: str, by: str) -> None:
    """One box for each group: the line is the median, the box holds
    half of the values, and the points are far from the others.
    """
    look = read_look({})
    every = read_values(work, column)
    values = work.table[column].to_numpy(dtype=float)
    name, parts = _groups(work, by)
    parts = [(n, values[r & np.isfinite(values)]) for n, r in parts]
    parts = [(n, some) for n, some in parts if some.size]
    ax.boxplot(
        [some for _, some in parts],
        widths=0.6,
        patch_artist=True,
        boxprops={"facecolor": "#cfe1f8", "edgecolor": data_color()},
        whiskerprops={"color": data_color()},
        capprops={"color": data_color()},
        medianprops={"color": "#0a3d56", "linewidth": 2},
        flierprops={
            "marker": "o",
            "markersize": 4,
            "markerfacecolor": MARK,
            "markeredgecolor": "none",
        },
    )
    ax.set_xticks(
        range(1, len(parts) + 1),
        [n if len(some) > 4 else f"{n}*" for n, some in parts],
        rotation=30 if name == "array" else 0,
    )
    set_axis(ax.yaxis, column, every, look)
    label = {
        "depth": "AB/2 (m)"
        if work.kind == "sounding"
        else "Pseudo-depth (m)",
        "spacing": "Length of MN (m)",
        "position": "Distance (m)",
        "array": "Electrode array",
    }[name]
    ax.set_xlabel(look.say(label))
    if any(len(some) <= 4 for _, some in parts):
        look.note(ax, look.say("* 4 values or fewer"), "upper right")
    look.finish(
        ax,
        look.heading(look.say("Values of each group")),
        grid="y",
        legend=False,
    )


@view(
    "cumulative",
    "Cumulative curve",
    group="Values",
    makes="figure",
    options=(COLUMN,),
)
def cumulative(work: Work, ax: Any, *, column: str) -> None:
    """Part of the measurements under each value. A step is a value
    that comes back often, and a long tail can hold errors.
    """
    look = read_look({})
    values = np.sort(read_values(work, column))
    share = 100 * np.arange(1, len(values) + 1) / len(values)
    ax.step(
        values,
        share,
        where="post",
        color=data_color(),
        linewidth=look.line_width + 0.4,
        label=look.say("Measurements in use"),
    )
    points = np.percentile(values, [10, 50, 90])
    ax.plot(
        points,
        [10, 50, 90],
        linestyle="none",
        marker="o",
        color=MARK,
        label=look.say("10, 50 and 90 %"),
    )
    if look.numbers:
        for place, height in zip(points, (10, 50, 90), strict=True):
            ax.annotate(
                number(place),
                (place, height),
                xytext=(8, -4),
                textcoords="offset points",
                va="top",
            )
    set_axis(ax.xaxis, column, values, look)
    ax.set_ylim(0, 103)
    ax.set_ylabel(look.say("Measurements under this value (%)"))
    look.finish(ax, look.heading(look.say("Cumulative curve")))


def _shapes(values: np.ndarray) -> dict[str, np.ndarray]:
    out = {"normal": values}
    if (values > 0).all():
        out["lognormal"] = np.log(values)
    return out


def _quantiles(count: int) -> np.ndarray:
    """Return the values that a normal distribution announces."""
    return stats.norm.ppf(
        (np.arange(1, count + 1) - 0.375) / (count + 0.25)
    )


def _fit_shape(values: np.ndarray) -> float:
    """Return the correlation of the line of the Q-Q plot."""
    if np.ptp(values) <= 1e-9 * max(np.abs(values).max(), 1e-300):
        return np.nan
    line = _quantiles(len(values))
    return float(np.corrcoef(line, np.sort(values))[0, 1])


@view(
    "distribution",
    "Normal or lognormal",
    group="Values",
    makes="table",
    options=(COLUMN,),
)
def distribution(work: Work, *, column: str) -> pd.DataFrame:
    """Test if the values, or their logarithms, follow the normal
    distribution. The fit is 1 when they do. Resistivities are often
    lognormal, so their logarithms are the right values to average.
    """
    values = read_values(work, column)
    if len(values) < 3:
        raise ValidationError("This needs 3 measurements or more.")
    rows = []
    for name, shown in _shapes(values).items():
        fit = _fit_shape(shown)
        flat = np.isnan(fit)
        # The test is not made for more than 5000 values.
        some = shown[:: len(shown) // 5000 + 1]
        rows.append(
            {
                "shape": name,
                "count": len(shown),
                "fit": fit,
                "skewness": np.nan if flat else stats.skew(shown),
                "excess_kurtosis": np.nan
                if flat
                else stats.kurtosis(shown),
                "shapiro_p": np.nan
                if flat
                else stats.shapiro(some).pvalue,
            }
        )
    table = frame(rows, "shape")
    best = table["fit"].max()
    return table.assign(closest=table["fit"] == best)


@view(
    "quantiles",
    "Q-Q plot",
    group="Values",
    makes="figure",
    options=(COLUMN,),
    panels=2,
)
def quantiles(work: Work, axes: Any, *, column: str) -> None:
    """The values against those of a normal distribution, then their
    logarithms. Points on the line follow it. Points that leave it at
    the ends are too large or too small.
    """
    look = read_look({})
    values = read_values(work, column)
    shapes = _shapes(values)
    titles = {
        "normal": "Values: fit {r:.3f}",
        "lognormal": "Logarithms: fit {r:.3f}",
    }
    for ax, name in zip(axes, ("normal", "lognormal"), strict=True):
        if name not in shapes:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                look.say("No logarithm: some values are not positive"),
                ha="center",
                va="center",
                wrap=True,
                transform=ax.transAxes,
            )
            continue
        shown = np.sort(shapes[name])
        expected = _quantiles(len(shown))
        ax.plot(
            expected,
            shown,
            linestyle="none",
            marker="o",
            markersize=4,
            color=data_color(),
            label=look.say("Measurements in use"),
        )
        # The quartiles do not change with a few errors.
        low, high = np.percentile(shown, [25, 75])
        slope = (high - low) / (2 * stats.norm.ppf(0.75))
        ends = expected[[0, -1]] if len(shown) > 1 else np.zeros(2)
        ax.plot(
            ends,
            (low + high) / 2 + slope * ends,
            color=MARK,
            linewidth=look.line_width,
            label=look.say("Normal distribution"),
        )
        ax.set_xlabel(
            look.say("Expected (deviations from the middle)")
        )
        text = look.say(VALUES[column])
        if name == "lognormal":
            text = look.say("Logarithm: {name}", name=text)
        ax.set_ylabel(text)
        r = _fit_shape(shown)
        look.finish(ax, look.heading(look.say(titles[name], r=r)))
