from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import FORBIDDEN, data_color, new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._estimate import FieldEstimator


def plot_test(model: FieldEstimator, ax: Axes | None) -> Axes:
    """Draw the hidden samples, with the interval of each."""
    ax = new_axes(ax, (6.5, 5.2))
    table = model.test_
    x, y = (table[n].to_numpy() for n in ("measured", "estimated"))
    if np.isfinite(model._width):
        ax.vlines(
            x,
            table["low"],
            table["high"],
            color=data_color(),
            alpha=0.3,
            linewidth=2,
            label=f"{model.confidence:.0%} interval",
        )
    ax.plot(
        x,
        y,
        "o",
        color=data_color(),
        markeredgecolor="white",
        markersize=7,
        label="Sample, when hidden",
    )
    ends = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(ends, ends, "--", color=FORBIDDEN, label="Perfect")
    if model.scale == "log":
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel(f"{model._target}, measured")
    ax.set_ylabel(f"{model._target}, estimated")
    kept = " and ".join(model.predictors_) or "nothing useful"
    return tidy(
        ax,
        f"{model._target} from {kept}: skill {model.skill_:.2f}",
        below=None,
    )
