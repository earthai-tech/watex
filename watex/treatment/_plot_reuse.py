from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.dates as mdates
import numpy as np

from ..exceptions import SurveyError
from ..plotting import FORBIDDEN, new_axes, tidy
from ..water._source import names_of

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._release import BatchRelease
    from ._shares import WaterShares
    from ._train import TreatmentTrain

_GOOD, _WAIT, _BAD = "#008a5a", "#e0a100", "#c2185b"
_COLORS = ("#2a6fbb", "#008a5a", "#6a4ce2", "#00a3a3", "#c2185b")
_LEFT = {"waste": "#8a6d3b", "released": "#c9d3dd"}


def plot_train(
    model: TreatmentTrain, site: str, ax: Axes | None
) -> Axes:
    """Draw each substance over its limit, after each step."""
    steps = model.steps_[model.steps_["site"] == site]
    table = model.table_[model.table_["site"] == site]
    table = table[
        table["limit"].gt(0) & table["substance"].ne("ph")
    ].set_index("substance")
    # The five that were the worst at the start.
    worst = (table["raw"] / table["limit"]).sort_values()[::-1]
    names = list(worst.index[worst > 1][:5]) or list(worst.index[:3])
    if not names:
        raise SurveyError("No substance has a limit to draw.")
    ax = new_axes(ax, (8, 4.8))
    x = np.arange(len(steps))
    ax.axhline(
        1,
        color=FORBIDDEN,
        linewidth=1.5,
        linestyle="--",
        label="Limit",
    )
    for color, name in zip(_COLORS, names, strict=False):
        line = table.loc[name]
        ax.plot(
            x,
            steps[name] / line["limit"],
            marker="o",
            markersize=7,
            markeredgecolor="white",
            linewidth=2,
            color=color,
            label=names_of([name])[0].capitalize(),
        )
        ax.errorbar(
            x[-1],
            line["treated"] / line["limit"],
            yerr=[
                [(line["treated"] - line["low"]) / line["limit"]],
                [(line["high"] - line["treated"]) / line["limit"]],
            ],
            color=color,
            capsize=4,
            linewidth=1.2,
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter("{x:g}")
    labels = [
        s.replace(" and ", " and\n").replace("raw water", "raw\nwater")
        for s in steps["step"]
    ]
    ax.set_xticks(x, labels)
    ax.set_ylabel("Value divided by its limit")
    status = model.status_[list(model.site_).index(site)]
    title = f"{str(site)[:1].upper()}{str(site)[1:]}: {status}"
    return tidy(ax, title, below=-0.3)


def plot_release(model: BatchRelease, ax: Axes | None) -> Axes:
    """Draw the batches that did not leave, by reason."""
    table = model.table_
    causes: dict[str, list[tuple[int, str]]] = {}
    for i, line in enumerate(table.itertuples()):
        for reason in filter(None, line.reason.split(", ")):
            words = reason.split(" ")
            name = words[1] if words[0] == "no" else words[0]
            causes.setdefault(name, []).append((i + 1, line.decision))
    ax = new_axes(ax, (8, 1.9 + 0.45 * max(len(causes), 1)))
    shown = set()
    for y, (_, marks) in enumerate(causes.items()):
        for x, decision in marks:
            color = _BAD if decision == "reject" else _WAIT
            label = None if decision in shown else decision
            shown.add(decision)
            ax.plot(
                x,
                y,
                "X" if decision == "reject" else "o",
                color=color,
                markersize=9,
                markeredgecolor="white",
                label=label.capitalize() if label else None,
            )
    ax.set_yticks(
        range(len(causes)), [names_of([n])[0] for n in causes]
    )
    ax.set_ylim(-0.6, max(len(causes), 1) - 0.4)
    ax.set_xlim(0, len(table) + 1)
    ax.set_xlabel("Batch")
    if not causes:
        ax.text(
            0.5,
            0.5,
            "Every batch was released",
            transform=ax.transAxes,
            ha="center",
            color=_GOOD,
        )
        ax.plot([], [], " ", label=" ")
    title = f"{model.released_} of {len(table)} batches released"
    return tidy(ax, title, below=None)


def plot_shares(model: WaterShares, ax: Axes | None) -> Axes:
    """Draw the uses and the rest, on top of each other."""
    table = model.table_
    names = [*model.uses, "waste", "released"]
    colors = [
        _LEFT.get(n, _COLORS[i % len(_COLORS)])
        for i, n in enumerate(names)
    ]
    labels = [n.replace("_", " ").capitalize() for n in names]
    dated = "date" in table
    x = table["date"] if dated else np.arange(1, len(table) + 1)
    ax = new_axes(ax, (8, 4.4))
    if len(table) > 12:
        ax.stackplot(
            x,
            *(table[n] for n in names),
            colors=colors,
            labels=labels,
        )
    else:
        foot = np.zeros(len(table))
        for name, color, label in zip(
            names, colors, labels, strict=True
        ):
            ax.bar(x, table[name], 0.6, foot, color=color, label=label)
            foot += table[name].to_numpy()
        if not dated:
            ax.set_xticks(x)
    if dated:
        ticks = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(ticks)
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(ticks)
        )
    else:
        ax.set_xlabel("Row")
    ax.set_ylabel("Flow")
    ax.set_ylim(0, None)
    return tidy(ax, "Where the water goes", below=None, columns=5)
