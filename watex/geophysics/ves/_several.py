from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from ...api.docs import SHARED_DOCS
from ...api.typing import SurveyLike
from ...compat.sklearn import YES_NO, StrOptions, validate_params
from ...decorators import with_docs
from ...exceptions import ValidationError
from ...io import read_soundings, read_ves
from ...plotting import (
    curve_size,
    fit_log_axis,
    new_axes,
    shape_curve,
    show_whole,
    style_axes,
    tidy,
)
from ._sounding import VerticalSounding

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_COLORS = (
    *("#d62728", "#1f5fa8", "#2e8b57", "#7b4bb3"),
    *("#00868b", "#b5477d", "#555555", "#e08a00"),
)
_MARKERS = "oXs^DvP*"


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "models": YES_NO,
        "xscale": [StrOptions(["linear", "log"])],
    }
)
def plot_soundings(
    soundings: Mapping[str, VerticalSounding | SurveyLike]
    | SurveyLike,
    ax: Axes | None = None,
    *,
    models: bool = True,
    xscale: str = "log",
    grid: str | Mapping[str, Any] | None = None,
    shape: str | float | None = None,
    axis_color: str | Mapping[str, str] | None = None,
) -> Axes:
    """Draw several soundings in one figure.

    Parameters
    ----------
    soundings : dict, str, path-like or DataFrame
        One name for each sounding: a fitted
        :class:`~watex.VerticalSounding`, a table or a file. Or one
        table or file that holds several soundings.
    %(ax)s
    models : bool, default=True
        Draw the model through the points of a fitted sounding. The
        points of the others are joined.
    xscale : {"log", "linear"}, default="log"
        Scale of AB/2.
    %(curve_look)s

    Returns
    -------
    matplotlib Axes

    Examples
    --------
    >>> import watex as wx
    >>> table = wx.datasets.load_boundiali(sounding=None)
    >>> ax = wx.plot_soundings(table, grid="paper")
    >>> len(ax.get_legend().get_texts())
    4
    """
    if not isinstance(soundings, Mapping):
        soundings = read_soundings(soundings)
    if not soundings:
        raise ValidationError("`soundings` is empty.")
    ax = new_axes(ax, curve_size(xscale, shape))
    ax.set_xscale(xscale)
    spacings, values = [], []
    for i, (name, item) in enumerate(soundings.items()):
        fitted = isinstance(item, VerticalSounding)
        if fitted:
            item._check_fitted()
            x = item._curve.index.to_numpy()
            y = item._curve.to_numpy()
        else:
            table = read_ves(item)
            x = table["ab2"].to_numpy()
            y = table["resistivity"].to_numpy()
        with_model = fitted and models
        color = _COLORS[i % len(_COLORS)]
        points = ax.plot(
            x,
            y,
            color=color,
            linestyle="none" if with_model else "-",
            linewidth=1.8,
            marker=_MARKERS[i % len(_MARKERS)],
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=str(name),
            zorder=4,
        )
        show_whole(*points)
        if with_model:
            smooth = np.geomspace(x[0], x[-1], 100)
            ax.plot(
                smooth, item.predict(smooth), color=color, linewidth=2
            )
        spacings.append(x)
        values.append(y)
    if xscale == "log":
        shape_curve(
            ax, np.concatenate(spacings), np.concatenate(values), shape
        )
    else:
        ax.set_xlim(0, 1.04 * np.concatenate(spacings).max())
        fit_log_axis(ax.yaxis, np.concatenate(values))
    ax.set_xlabel("AB/2 (m)")
    ax.set_ylabel("Apparent resistivity (ohm.m)")
    count = len(soundings)
    title = f"{count} soundings" if count > 1 else "1 sounding"
    tidy(ax, title, below=-0.27, full=True, look=False)
    return style_axes(ax, grid, axis_color)
