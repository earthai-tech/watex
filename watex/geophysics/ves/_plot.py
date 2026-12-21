from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...plotting import (
    DATA,
    FORBIDDEN,
    MARK,
    fit_log_axis,
    new_axes,
    tidy,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._sounding import VerticalSounding


def plot_sounding(
    model: VerticalSounding, ax: Axes | None, xscale: str
) -> Axes:
    """Draw a fitted sounding."""
    ax = new_axes(ax, (8, 5.5))
    ax.set_xscale(xscale)
    spacing = model._curve.index.to_numpy()
    curve = model._curve.to_numpy()

    ax.plot(
        spacing,
        curve,
        linestyle="none",
        marker="o",
        markersize=6,
        color=DATA,
        label="Measured",
    )
    smooth = np.geomspace(spacing[0], spacing[-1], 100)
    ax.plot(
        smooth,
        model.predict(smooth),
        color=DATA,
        linewidth=2,
        label=f"Model, {model.misfit_:.1f}% misfit",
    )
    # The layers, with depth on the same axis as AB/2.
    top = spacing[0] / 2 if xscale == "log" else 0.0
    edges = [top, *model.depth_, spacing[-1] * 1.1]
    shown = [max(e, top) for e in edges]
    ax.stairs(
        model.resistivity_,
        shown,
        baseline=None,
        color=MARK,
        linewidth=2,
        label="Layers",
    )
    values = [curve, model.predict(smooth), model.resistivity_]
    if np.isfinite(model.ohmic_ratio_):
        start = model.search_depth
        x = np.geomspace(start, spacing[-1], 100)
        y = np.exp(
            np.interp(np.log(x), np.log(spacing), np.log(curve))
        )
        line = y[0] * x / start
        values.append(line)
        ax.plot(
            x,
            line,
            color=FORBIDDEN,
            linestyle="--",
            linewidth=1.5,
            label="Resistive basement",
        )
        ax.fill_between(
            x,
            y,
            line,
            where=line > y,
            interpolate=True,
            color=FORBIDDEN,
            alpha=0.15,
            linewidth=0,
            label="Ohmic area",
        )
    if xscale == "linear":
        ax.set_xlim(left=0)
    ax.set_xlabel("AB/2, or depth of the layers (m)")
    ax.set_ylabel("Resistivity (ohm.m)")
    title = f"{len(model.resistivity_)} layers"
    if np.isfinite(model.ohmic_ratio_):
        title += f", ohmic ratio {model.ohmic_ratio_:.2f}"
    fit_log_axis(ax.yaxis, np.concatenate(values))
    return tidy(ax, title, below=-0.27, full=True)
