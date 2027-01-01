from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..exceptions import SurveyError
from ..plotting import data_color, new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._cost import ServiceCost

_GOOD, _BAD = "#008a5a", "#c2185b"


def _scale(values: np.ndarray) -> tuple[float, str]:
    """Return a divisor and its word, for short numbers."""
    most = np.abs(values).max()
    if most >= 1e6:
        return 1e6, "million per year"
    if most >= 1e4:
        return 1e3, "thousand per year"
    return 1.0, "per year"


def plot_cost(model: ServiceCost, ax: Axes | None) -> Axes:
    """Draw the yearly result for each part of the capacity."""
    ax = new_axes(ax, (8, 4.4))
    load = np.linspace(0.02, 1, 50)
    amounts, loads = model._years
    usual = model.table_["amount"].to_numpy()
    line = np.array([model._result(usual, v) for v in load])
    band = np.quantile(
        [model._result(amounts, v) for v in load], [0.05, 0.95], axis=1
    )
    size, word = _scale(band)
    name, many, each = (
        ("Flow (m³/day)", "m³/day", "per m³")
        if model.unit == "m3"
        else (
            "Number of stations",
            "stations",
            "per station and month",
        )
    )
    flow = load * model.capacity
    ax.fill_between(
        flow, *band / size, color=data_color(), alpha=0.18, lw=0
    )
    ax.plot(
        flow,
        line / size,
        color=data_color(),
        linewidth=2.2,
        label="Usual costs",
    )
    if (band[1] > band[0]).any():
        ax.fill_between(
            [], [], color=data_color(), alpha=0.18, label="90 % range"
        )
    ax.axhline(0, color="#444444", linewidth=1)
    if model.break_even_ <= model.capacity:
        ax.axvline(
            model.break_even_,
            color=_GOOD,
            linestyle="--",
            linewidth=1.5,
            label=f"Costs covered: {model.break_even_:.0f} {many}",
        )
    if loads.min() < loads.max():
        ends = np.array([loads.min(), loads.max()]) * model.capacity
        ax.axvspan(
            *ends, color=_BAD, alpha=0.07, label="Expected flow"
        )
    ax.set_xlim(0, model.capacity)
    ax.set_xlabel(name)
    ax.set_ylabel(f"Result ({word})")
    title = f"Cost: {model.cost_:.0f} {each}"
    if not np.isnan(model.loss_chance_):
        title += (
            f", chance of a loss: {100 * model.loss_chance_:.0f} %"
        )
    return tidy(ax, title, below=None)


def plot_effects(model: ServiceCost, ax: Axes | None) -> Axes:
    """Draw a bar for each value with a range, the largest on top."""
    table = model.effects_[::-1]
    if table.empty:
        raise SurveyError(
            "No value has a range. Add `low` and `high` to a line."
        )
    ends = table[["low", "high"]].to_numpy()
    size, word = _scale(ends)
    ax = new_axes(ax, (8, 1.9 + 0.42 * len(table)))
    y = np.arange(len(table))
    for column, color, label in (
        (0, _BAD, "At its low value"),
        (1, _GOOD, "At its high value"),
    ):
        ax.barh(
            y,
            (ends[:, column] - model.result_) / size,
            0.6,
            left=model.result_ / size,
            color=color,
            label=label,
        )
    ax.axvline(model.result_ / size, color="#444444", linewidth=1.2)
    ax.axvline(0, color="#444444", linestyle=":", linewidth=1.2)
    ax.set_yticks(y, [n.capitalize() for n in table["name"]])
    ax.set_xlabel(f"Result ({word})")
    return tidy(ax, "What changes the result", below=None)
