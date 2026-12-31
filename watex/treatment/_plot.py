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

    from ._dose import DoseAdvisor, DoseCurve
    from ._forecast import TurbidityForecast
    from ._jars import JarTest
    from ._plan import DosePlan
    from ._review import AdviceReview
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
    ax.plot(
        x[found],
        model.dose_[found],
        label="Best dose, between two jars",
        **_dots(),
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
    _in_time(ax)
    ax.set_ylabel(name_of(sensor))
    return tidy(ax, "Check of a sensor", below=None)


def plot_curve(model: DoseCurve, ax: Axes | None) -> Axes:
    """Draw the tests and the curve of the dose."""
    ax = new_axes(ax, (7.5, 4.8))
    water, dose = model.data_["turbidity"], model.data_["dose"]
    ax.plot(water, dose, label="Jar tests", **_dots())
    line = np.geomspace(*model.turbidity_range_, 100)
    ax.plot(
        line,
        model.predict(line),
        color=_ENOUGH,
        linewidth=2,
        label=f"{model.a_:.3g} × turbidity^{model.b_:.2f}",
    )
    fit_log_axis(ax.xaxis, water)
    fit_log_axis(ax.yaxis, dose)
    ax.set_xlabel("Raw turbidity (NTU)")
    ax.set_ylabel("Best dose (mg/L)")
    return tidy(ax, "Dose curve", below=None)


def plot_advice(model: DoseAdvisor, ax: Axes | None) -> Axes:
    """Draw the advised doses against those of the jar tests."""
    ax = new_axes(ax, (6.4, 5.6))
    table = model.tested_
    gap = np.array(
        [table["dose"] - table["low"], table["high"] - table["dose"]]
    )
    ax.errorbar(
        table["best"],
        table["dose"],
        yerr=np.nan_to_num(gap),
        fmt="none",
        ecolor="#a9b7c6",
        elinewidth=1.2,
        zorder=1,
        label=f"Range ({100 * model.coverage:.0f}% wanted, "
        f"{100 * model.covered_:.0f}% found)",
    )
    ax.plot(
        table["best"], table["dose"], label="Advised dose", **_dots()
    )
    both = np.r_[table["best"], table["dose"]]
    ends = [both.min(), both.max()]
    ax.plot(
        ends,
        ends,
        color=_ENOUGH,
        linewidth=1.5,
        label="Advice = jar test",
    )
    fit_log_axis(ax.xaxis, table["best"])
    fit_log_axis(ax.yaxis, np.r_[both, table[["low", "high"]].min()])
    ax.set_xlabel("Best dose of the jar test (mg/L)")
    ax.set_ylabel("Dose advised before the test (mg/L)")
    return tidy(ax, "Advice on later jar tests", below=None)


def _dots() -> dict:
    base = {
        "marker": "o",
        "markersize": 6.5,
        "color": data_color(),
        "markeredgecolor": "white",
        "linestyle": "none",
    }
    return points_style(base)


def plot_stock(model: DosePlan, ax: Axes | None) -> Axes:
    """Draw the stock that is left, day after day."""
    ax = new_axes(ax, (7, 4.2))
    for days, label, color in (
        (model.stock_days_, "Usual use", data_color()),
        (model.stock_days_worst_, "Highest use", MARK),
    ):
        ax.plot(
            [0, days],
            [model.stock, 0],
            color=color,
            linewidth=2,
            label=f"{label}: {days:.0f} days",
        )
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Days from now")
    ax.set_ylabel("Product left (kg)")
    return tidy(ax, "Stock of coagulant", below=None)


def plot_review(model: AdviceReview, ax: Axes | None) -> Axes:
    """Draw the advice, the applied dose and the jar tests."""
    ax = new_axes(ax, (10, 4.2))
    table, tests = model.table_, model.tests_
    ax.fill_between(
        table["date"],
        table["low"],
        table["high"],
        color=data_color(),
        alpha=0.18,
        linewidth=0,
        label="Range of the advice",
    )
    ax.plot(
        table["date"],
        table["dose"],
        color=data_color(),
        linewidth=1.4,
        label="Advised dose",
    )
    ax.plot(
        table["date"],
        table["applied"],
        color=MARK,
        linewidth=1.4,
        label="Applied dose",
    )
    if len(tests):
        base = _dots() | {"color": _ENOUGH, "zorder": 5}
        ax.plot(tests["date"], tests["best"], label="Jar test", **base)
    ax.set_ylim(bottom=0)
    _in_time(ax)
    ax.set_ylabel("Dose (mg/L)")
    return tidy(ax, "Advice and operator", below=None, columns=4)


def _in_time(ax: Axes) -> None:
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def plot_forecast(model: TurbidityForecast, ax: Axes | None) -> Axes:
    """Draw the largest flood of the tested part."""
    ax = new_axes(ax, (10, 4.2))
    table = model.tested_
    middle = table["date"][table["turbidity"].idxmax()]
    near = table["date"].between(
        middle - np.timedelta64(3, "D"),
        middle + np.timedelta64(5, "D"),
    )
    part = table[near]
    ax.fill_between(
        part["date"],
        part["low"],
        part["high"],
        color=MARK,
        alpha=0.18,
        linewidth=0,
        label="Range of the forecast",
    )
    ax.plot(
        part["date"],
        part["turbidity"],
        color=data_color(),
        linewidth=2,
        label="Measured",
    )
    ax.plot(
        part["date"],
        part["forecast"],
        color=MARK,
        linewidth=1.6,
        linestyle="--",
        label=f"Forecast {model.ahead} before",
    )
    ax.axhline(
        model.alert_,
        color=FORBIDDEN,
        linestyle=":",
        linewidth=1.4,
        label=f"Alert, {short(model.alert_)} NTU",
    )
    fit_log_axis(ax.yaxis, np.r_[part["turbidity"], part["low"]])
    _in_time(ax)
    ax.set_ylabel("Raw turbidity (NTU)")
    return tidy(ax, "Forecast of a flood", below=None, columns=4)
