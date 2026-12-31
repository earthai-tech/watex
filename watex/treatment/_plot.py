from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.dates as mdates
import numpy as np

from ..plotting import (
    FORBIDDEN,
    MARK,
    data_color,
    fit_log_axis,
    new_axes,
    points_style,
    tidy,
)
from ..utils.validation import check_option, short
from ._sensors import UNITS

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._jars import JarTest
    from ._sensors import SensorCheck

_ENOUGH = "#008a5a"
_WRONG = {
    "impossible": ("Impossible", "#c2185b", "X"),
    "saturated": ("At the top of the sensor", MARK, "^"),
    "stuck": ("Stuck", "#6a4ce2", "s"),
    "jump": ("Jump", "#d62728", "D"),
}


def name_of(quantity: str) -> str:
    """Return the label of an axis."""
    known = {
        "ph": "pH",
        "uv254": "UV absorbance at 254 nm",
        "turbidity": "Raw turbidity",
    }
    text = known.get(quantity, quantity.replace("_", " ").capitalize())
    unit = UNITS.get(quantity)
    return f"{text} ({unit})" if unit else text


def plot_test(
    model: JarTest, test: str | None, ax: Axes | None
) -> Axes:
    """Draw the jars of one test, the goal and the best dose."""
    if test is None:
        test = model.test_[0]
    check_option(test, list(model.test_), "test")
    i = int(np.flatnonzero(model.test_ == test)[0])
    jars = model.data_[model.data_["test"] == test]
    jars = jars.sort_values("dose")
    water = jars["settled_turbidity"].clip(lower=0.01)
    ax = new_axes(ax, (7, 4.4))
    base = {
        "marker": "o",
        "markersize": 8,
        "color": data_color(),
        "markeredgecolor": "white",
    }
    ax.plot(jars["dose"], water, label="Jars", **points_style(base))
    fit_log_axis(ax.yaxis, np.r_[water, model.goal])
    ax.axhline(
        model.goal,
        color=FORBIDDEN,
        linestyle="--",
        linewidth=1.2,
        label=f"Goal, {short(model.goal)} NTU",
    )
    dose = model.dose_[i]
    if np.isfinite(dose):
        ax.axvspan(
            model.low_[i],
            model.high_[i],
            color=_ENOUGH,
            alpha=0.13,
            linewidth=0,
            label="Between the two jars",
        )
        at_most = model.status_[i] == "try less"
        ax.axvline(
            dose,
            color=_ENOUGH,
            linewidth=1.8,
            label=f"{'At most' if at_most else 'Best dose,'} "
            f"{short(dose)} mg/L",
        )
    if np.isfinite(model.too_much_[i]):
        ax.axvline(
            model.too_much_[i],
            color=MARK,
            linestyle=":",
            linewidth=1.8,
            label="Too much product",
        )
    ax.set_xlabel("Dose of coagulant (mg/L)")
    ax.set_ylabel("Settled turbidity (NTU)")
    title = "Jar test" if len(model.test_) == 1 else f"Test {test}"
    return tidy(ax, title, below=None, columns=3)


def plot_doses(model: JarTest, ax: Axes | None) -> Axes:
    """Draw the best dose of each test against the raw turbidity."""
    table = model.to_frame()
    ax = new_axes(ax, (7.5, 4.8))
    against = "turbidity" in table and (table["turbidity"] > 0).any()
    if against:
        x = table["turbidity"].to_numpy(dtype=float)
    else:
        x = np.arange(1, len(table) + 1, dtype=float)
    known = np.isfinite(model.dose_) & np.isfinite(x) & (x > 0)
    found = known & (model.status_ == "found")
    less = known & (model.status_ == "try less")
    gap = np.array(
        [model.dose_ - model.low_, model.high_ - model.dose_]
    )
    ax.errorbar(
        x[found],
        model.dose_[found],
        yerr=np.maximum(gap[:, found], 0),
        fmt="none",
        ecolor="#a9b7c6",
        elinewidth=1.2,
        zorder=1,
    )
    base = {
        "marker": "o",
        "markersize": 6.5,
        "color": data_color(),
        "markeredgecolor": "white",
        "linestyle": "none",
    }
    ax.plot(
        x[found],
        model.dose_[found],
        label="Best dose, between two jars",
        **points_style(base),
    )
    if less.any():
        ax.plot(
            x[less],
            model.dose_[less],
            "v",
            color=_ENOUGH,
            markersize=8,
            label="At most: try less",
        )
    more = (model.status_ == "try more") & np.isfinite(x) & (x > 0)
    if more.any():
        ax.plot(
            x[more],
            model.low_[more],
            "^",
            color=MARK,
            markersize=8,
            label="At least: try more",
        )
    drawn = np.r_[
        model.low_[found | more],
        model.high_[found],
        model.dose_[known],
    ]
    drawn = drawn[drawn > 0]
    if against and len(drawn):
        fit_log_axis(ax.xaxis, x[known | more])
        fit_log_axis(ax.yaxis, drawn)
        ax.set_xlabel("Raw turbidity (NTU)")
    else:
        ax.set_xlabel("Test, in the order of the file")
    ax.set_ylabel("Best dose (mg/L)")
    return tidy(ax, f"Best dose of {len(table)} jar tests", below=None)


def plot_sensor(
    model: SensorCheck, sensor: str, ax: Axes | None
) -> Axes:
    """Draw a sensor in time, and mark its wrong values."""
    ax = new_axes(ax, (10, 4))
    date = model.data_["date"]
    values = model.data_[sensor].to_numpy(dtype=float)
    ax.plot(
        date,
        model.clean_[sensor],
        color=data_color(),
        linewidth=1.1,
        label="Good values",
    )
    marks = model._marks[sensor]
    for problem, (label, color, marker) in _WRONG.items():
        wrong = marks == problem
        if wrong.any():
            ax.plot(
                date[wrong],
                values[wrong],
                linestyle="none",
                marker=marker,
                markersize=5,
                color=color,
                label=f"{label} ({wrong.sum()})",
            )
    known = values[np.isfinite(values)]
    if sensor not in ("ph", "temperature") and len(known):
        above = known[known > 0]
        if len(above) and above.max() > 10 * np.median(above):
            fit_log_axis(ax.yaxis, above)
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_ylabel(name_of(sensor))
    return tidy(ax, "Check of a sensor", below=None)
