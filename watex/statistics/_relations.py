"""Tables and figures that compare several quantities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..exceptions import ValidationError
from ..plotting import MARK, data_color, fit_log_axis
from ..plotting._look import read_look
from ..processing._work import Work
from ._common import (
    MAD,
    QUANTITIES,
    SPECTRAL,
    compare,
    enough,
    known_quantities,
    label_of,
    pick,
    quantity,
    read_spectra,
    set_axis,
)
from ._registry import value_names, view
from ._values import COLUMN, read_values

#: Short names, for the sides of a table of colors.
_SHORT = {
    "resistivity": "Resistivity",
    "resistance": "Resistance",
    "phase": "Phase",
    "chargeability": "Chargeability",
    "error": "Error",
    "phase_error": "Error of phase",
    "chargeability_error": "Error of chargeability",
    "depth": "Depth",
    "position": "Distance",
    "spacing": "Length of MN",
    "geometric_factor": "Geometric factor",
    "neighbours": "Neighbours",
    "current": "Current",
    "voltage": "Voltage",
    "contact": "Contact",
    "deviation": "Deviation",
    "ip_deviation": "Deviation of chargeability",
    "stack": "Stacks",
    "sp": "Self-potential",
}


def _compared(work: Work) -> pd.DataFrame:
    """Return the quantities that change, for the rows in use."""
    out = {}
    for name in known_quantities(work):
        values = quantity(work, name)[work.use]
        known = values[np.isfinite(values)]
        size = np.abs(known).max(initial=0)
        if len(known) > 4 and np.ptp(known) > 1e-9 * size:
            out[name] = values
    return pd.DataFrame(out)


def _can_compare(work: Work) -> bool:
    return _compared(work).shape[1] > 1


@view(
    "correlations",
    "Correlations",
    group="Relations",
    makes="table",
    when=_can_compare,
)
def correlations(work: Work) -> pd.DataFrame:
    """Rank correlation (Spearman) of each two quantities, from -1 to
    1. It does not need a straight line, and a few errors change it
    little.
    """
    table = _compared(work).corr(method="spearman", min_periods=5)
    return table.rename_axis("quantity")


@view(
    "correlation_map",
    "Correlations",
    group="Relations",
    makes="figure",
    when=_can_compare,
)
def correlation_map(work: Work, ax: Any) -> None:
    """Rank correlation of each two quantities. Orange, they grow
    together. Blue, one falls when the other grows. The difference
    from the neighbours must be related to nothing else than depth.
    """
    from matplotlib.colors import LinearSegmentedColormap

    look = read_look({})
    table = correlations(work)
    short = dict(_SHORT)
    if work.kind == "sounding":
        short["depth"] = "AB/2"
    names = [look.say(short[n]) for n in table]
    colors = LinearSegmentedColormap.from_list(
        "relation", ["#1f5fa8", "#ffffff", "#d95f0e"]
    )
    size = len(table)
    values = table.to_numpy()
    ax.imshow(values, cmap=colors, vmin=-1, vmax=1, aspect="auto")
    for i in range(size):
        for j in range(size):
            if np.isfinite(values[i, j]):
                ax.text(
                    j,
                    i,
                    f"{values[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize="small" if size < 9 else "x-small",
                    color="white"
                    if abs(values[i, j]) > 0.7
                    else "#222222",
                )
    ax.set_xticks(range(size), names, rotation=40, ha="right")
    ax.set_yticks(range(size), names)
    ax.tick_params(length=0)
    look.finish(
        ax,
        look.heading(look.say("Rank correlations")),
        grid="y",
        legend=False,
    )
    ax.grid(False, which="both")
    ax.spines[:].set_visible(False)


_AXIS = {"auto": "Usual for these data", **QUANTITIES}


@view(
    "cross_plot",
    "One value against another",
    group="Relations",
    makes="figure",
    options=(
        pick("x", "Across", _AXIS, "auto"),
        pick("y", "Up", QUANTITIES, "resistivity"),
    ),
)
def cross_plot(work: Work, ax: Any, *, x: str, y: str) -> None:
    """Any two quantities, such as the error against the geometric
    factor. Two clouds are two rocks, or two parts of the survey.
    """
    look = read_look({})
    if x == "auto":
        x = "position" if work.kind == "profile" else "depth"
    one, two = quantity(work, x), quantity(work, y)
    use = work.use & np.isfinite(one) & np.isfinite(two)
    if not use.any():
        raise ValidationError(f"No measurement has {x} and {y}.")
    one, two = one[use], two[use]
    set_axis(ax.xaxis, x, one, look, label_of(work, x))
    set_axis(ax.yaxis, y, two, look, label_of(work, y))
    ax.plot(
        one,
        two,
        linestyle="none",
        marker="o",
        markersize=4,
        alpha=0.7,
        color=data_color(),
        label=look.say("Measurements in use"),
    )
    title = look.say("{n} measurements", n=len(one))
    if len(one) > 4 and np.ptp(one) > 0 and np.ptp(two) > 0:
        rank = stats.spearmanr(one, two).statistic
        title += ", " + look.say("rank correlation {r:.2f}", r=rank)
    look.finish(ax, look.heading(title))


# -- before and after -----------------------------------------------


def _describe(work: Work, column: str) -> dict[str, float]:
    values = read_values(work, column)
    middle = np.median(values)
    out = {
        "count": values.size,
        "median": middle,
        "robust_deviation": MAD * np.median(np.abs(values - middle)),
        "least": values.min(),
        "most": values.max(),
    }
    ground = ("resistivity", "phase", "chargeability")
    if column in ground and enough(work, column):
        near = compare(work, column)
        out["difference_percent"] = near.usual_percent
        out["suspicious"] = int(near.suspects()[work.use].sum())
    return out


@view(
    "changes",
    "Before and after",
    group="Relations",
    makes="table",
    compares=True,
)
def changes(work: Work, *, before: Work) -> pd.DataFrame:
    """The data before and after the steps. The difference from the
    neighbours must fall, and the median must not move much.
    """
    rows = {}
    for name in value_names(work):
        if name not in before.table:
            continue
        for state, one in (("before", before), ("after", work)):
            if one.table.loc[one.use, name].notna().any():
                rows[name, state] = _describe(one, name)
    table = pd.DataFrame(rows).T
    return table.rename_axis(["value", "state"])


@view(
    "before_after",
    "Before and after",
    group="Relations",
    makes="figure",
    options=(COLUMN,),
    panels=2,
    compares=True,
)
def before_after(
    work: Work, axes: Any, *, before: Work, column: str
) -> None:
    """Left, the share of the measurements under each value. Right,
    under each difference from the neighbours: the curve after the
    steps must be more to the left.
    """
    look = read_look({})
    states = (
        (before, "Before", look.color("none")),
        (work, "After", data_color()),
    )
    every = np.concatenate(
        [read_values(one, column) for one, _, _ in states]
    )
    for one, text, color in states:
        values = np.sort(read_values(one, column))
        share = 100 * np.arange(1, len(values) + 1) / len(values)
        axes[0].step(
            values,
            share,
            where="post",
            color=color,
            linewidth=look.line_width + 0.6,
            label=look.say(text),
        )
    set_axis(axes[0].xaxis, column, every, look)
    axes[0].set_ylabel(look.say("Measurements under this value (%)"))
    look.finish(axes[0], look.heading(look.say("Values")))
    if not all(enough(one, column) for one, _, _ in states):
        axes[1].axis("off")
        return
    shown = []
    for one, text, color in states:
        values = compare(one, column).percent
        values = np.sort(values[np.isfinite(values)])
        # Smaller differences say nothing more.
        values = np.maximum(values, 0.1)
        shown.append(values)
        share = 100 * np.arange(1, len(values) + 1) / len(values)
        axes[1].step(
            values,
            share,
            where="post",
            color=color,
            linewidth=look.line_width + 0.6,
            label=look.say(text),
        )
    fit_log_axis(axes[1].xaxis, np.concatenate(shown))
    axes[1].set_xlabel(look.say("Difference from the neighbours (%)"))
    look.finish(
        axes[1],
        look.heading(look.say("Difference from the neighbours")),
    )


# -- principal components -------------------------------------------


def _components(work: Work) -> dict[str, Any]:
    spectra = read_spectra(work)
    phase = spectra["phase"][work.use]
    if len(phase) < 5:
        raise ValidationError("This needs 5 measurements or more.")
    away = phase - np.median(phase, axis=0)
    usual = MAD * np.median(np.abs(away))
    if usual <= 0:
        raise ValidationError("All the spectra are the same.")
    # A few wrong spectra must not choose the components.
    calm = np.clip(away, -10 * usual, 10 * usual)
    calm = calm - calm.mean(axis=0)
    _, size, shapes = np.linalg.svd(calm, full_matrices=False)
    # The sign of a component is free: make most of it positive.
    turn = np.where(shapes.sum(axis=1) < 0, -1.0, 1.0)
    shapes = shapes * turn[:, None]
    return {
        "frequency": spectra["frequency"],
        "share": 100 * size**2 / (size**2).sum(),
        "shapes": shapes,
        "scores": away @ shapes.T,
    }


@view(
    "components",
    "Principal components",
    group="Relations",
    makes="table",
    kinds=SPECTRAL,
)
def components(work: Work) -> pd.DataFrame:
    """Shapes that together make all the spectra of phase, and the
    share of each one. If the first ones hold little, the frequencies
    do not agree with each other: this is noise.
    """
    found = _components(work)
    names = [f"{f:.4g} Hz" for f in found["frequency"]]
    table = pd.DataFrame(found["shapes"], columns=names)
    table.insert(0, "share_percent", found["share"])
    table.insert(1, "together_percent", found["share"].cumsum())
    table.index = pd.RangeIndex(1, len(table) + 1, name="component")
    return table


@view(
    "component_plot",
    "Principal components",
    group="Relations",
    makes="figure",
    kinds=SPECTRAL,
    panels=2,
)
def component_plot(work: Work, axes: Any) -> None:
    """Left, the first shapes: a flat one is the ground, and one that
    grows with the frequency is often the coupling of the cables.
    Right, each measurement: one far from the others is suspicious.
    """
    look = read_look({})
    found = _components(work)
    colors = (data_color(), MARK, "#00b894")
    count = min(3, len(found["share"]))
    for i in range(count):
        axes[0].plot(
            found["frequency"],
            found["shapes"][i],
            color=colors[i],
            marker="o",
            markersize=4,
            linewidth=look.line_width + 0.4,
            label=look.say(
                "Component {i}: {p:.0f} %",
                i=i + 1,
                p=found["share"][i],
            ),
        )
    fit_log_axis(axes[0].xaxis, found["frequency"])
    axes[0].axhline(0, color=look.color("none"), linewidth=1)
    axes[0].set_xlabel(look.say("Frequency (Hz)"))
    axes[0].set_ylabel(look.say("Shape"))
    look.finish(
        axes[0], look.heading(look.say("Shapes of the spectra"))
    )
    axes[1].plot(
        found["scores"][:, 0],
        found["scores"][:, 1],
        linestyle="none",
        marker="o",
        markersize=4,
        alpha=0.7,
        color=data_color(),
        label=look.say("Measurements in use"),
    )
    axes[1].set_xlabel(look.say("Component {i} (mrad)", i=1))
    axes[1].set_ylabel(look.say("Component {i} (mrad)", i=2))
    look.finish(
        axes[1], look.heading(look.say("Place of each measurement"))
    )
