from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors

from ..api.typing import NDArray
from ._frame import apply_look
from ._style import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["draw_site"]


def draw_site(
    electrodes: NDArray,
    where: pd.DataFrame,
    values: NDArray | None,
    *,
    label: str,
    log: bool,
    ax: Axes | None = None,
) -> Axes:
    """Draw electrodes on a map, and what each measurement sees.

    Parameters
    ----------
    electrodes : ndarray of shape (n_electrodes, 3)
        Easting, northing and elevation (m).
    where : DataFrame
        ``easting``, ``northing`` and ``depth`` of the measurements.
    values : ndarray or None
        Their values. None draws the electrodes alone.
    label : str
        Title of the colors.
    log : bool
        Logarithmic colors.
    ax : matplotlib Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib Axes
    """
    ax = new_axes(ax, (7, 5.5))
    if values is not None:
        good = np.isfinite(values) & (values > 0 if log else True)
        low, high = np.percentile(values[good], [2, 98])
        norm = (colors.LogNorm if log else colors.Normalize)(low, high)
        # The deepest ones are below, and larger.
        deep = where["depth"].to_numpy()
        order = np.argsort(-np.where(good, deep, np.inf))
        order = order[good[order]]
        shown = ax.scatter(
            where["easting"].to_numpy()[order],
            where["northing"].to_numpy()[order],
            c=values[order],
            norm=norm,
            cmap="turbo",
            s=12 + 90 * deep[order] / deep.max(),
            linewidths=0,
        )
        plt.colorbar(shown, ax=ax, label=label, shrink=0.8)
    ax.plot(
        *electrodes[:, :2].T,
        "+",
        color="black",
        markersize=5,
        label="Electrodes",
    )
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    apply_look(ax)
    return ax
