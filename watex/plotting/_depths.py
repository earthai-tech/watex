from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm

from ..api.typing import ArrayLike, NDArray
from ..exceptions import ValidationError
from ._frame import apply_look
from ._section import section_colors, section_levels

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["draw_depths"]

# Parts of the depth of the volume that are shown by default.
_SHOWN = (0.08, 0.3, 0.6)


def draw_depths(
    block: Any,
    tables: Mapping[str, NDArray],
    *,
    depths: ArrayLike | None = None,
    levels: ArrayLike | None = None,
    label: str,
    log: bool = False,
    change: bool = False,
    electrodes: NDArray | None = None,
    axes: Sequence[Axes] | None = None,
) -> Figure:
    """Draw maps of a volume at several depths.

    Parameters
    ----------
    block : GroundBlock
        Its cells give the places.
    tables : mapping of str to ndarray
        Values of the cells, one column of maps for each.
    depths : array-like, optional
        Depths of the maps (m).
    levels : array-like, optional
        Limits between the colors.
    label : str
        Title of the colors.
    log : bool, default=False
        Colors that follow the logarithm.
    change : bool, default=False
        The same colors on both sides of 0, blue below.
    electrodes : ndarray, optional
        Easting and northing of the electrodes (m).
    axes : sequence of matplotlib Axes, optional
        Axes to draw on: for each table, one for each depth.

    Returns
    -------
    matplotlib Figure
    """
    if depths is None:
        depths = np.multiply(_SHOWN, block.depth[-1])
    depths = np.atleast_1d(np.asarray(depths, dtype=float))
    if not np.isfinite(depths).all() or depths.min() < 0:
        raise ValidationError("`depths` must be 0 or more (m).")
    rows = np.abs(block.depth[:, None] - depths).argmin(axis=0)
    rows = np.unique(rows)
    shown = [[values[i] for i in rows] for values in tables.values()]
    palette = colormaps["RdBu_r"] if change else None
    if levels is None:
        levels = _choose(np.array(shown), log, change)
    colors, _ = section_colors(levels, palette)
    levels = np.asarray(levels, dtype=float)
    norm = BoundaryNorm(levels, len(levels) + 1, extend="both")
    names = list(tables)
    if axes is None:
        long = np.ptp(block.easting) / max(np.ptp(block.northing), 1)
        # A long site is drawn wider, but not without end.
        wide = float(np.clip(3.2 * np.sqrt(long), 2.4, 6.5))
        high = wide / float(np.clip(long, 0.3, 4)) + 0.6
        figure, grid = plt.subplots(
            len(rows),
            len(names),
            figsize=(wide * len(names) + 1.2, high * len(rows) + 0.4),
            squeeze=False,
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        axes = grid.T.ravel()
    axes = list(axes)
    if len(axes) != len(names) * len(rows):
        raise ValidationError(
            f"{len(names) * len(rows)} axes are needed, got "
            f"{len(axes)}."
        )
    for i, name in enumerate(names):
        for j, row in enumerate(rows):
            ax = axes[i * len(rows) + j]
            drawn = ax.pcolormesh(
                block.easting,
                block.northing,
                np.ma.masked_invalid(shown[i][j]),
                cmap=colors,
                norm=norm,
                shading="nearest",
                rasterized=True,
            )
            if electrodes is not None:
                _add_electrodes(ax, block, electrodes)
            ax.set_aspect("equal")
            ax.set_title(f"{name}, {block.depth[row]:.2g} m deep")
            if j == len(rows) - 1:
                ax.set_xlabel("Easting (m)")
            if i == 0:
                ax.set_ylabel("Northing (m)")
            apply_look(ax)
    figure = axes[0].figure
    bar = figure.colorbar(
        drawn,
        ax=axes,
        label=label,
        shrink=0.7,
        ticks=levels,
        spacing="uniform",
    )
    bar.ax.set_yticks(
        levels, [f"{float(f'{v:.3g}'):g}" for v in levels]
    )
    bar.ax.minorticks_off()
    return figure


def _choose(values: NDArray, log: bool, change: bool) -> NDArray:
    """Return limits between the colors."""
    good = values[np.isfinite(values)]
    if not change:
        return section_levels(good, log=log)
    size = max(float(np.percentile(np.abs(good), 99)), 6.0)
    steps = np.outer(10.0 ** np.arange(4), [1, 2, 5]).ravel()
    step = steps[min(np.searchsorted(steps, size / 5.5), 11)]
    ends = step * (np.arange(5) + 0.5)
    return np.append(-ends[::-1], ends)


def _add_electrodes(ax: Axes, block: Any, place: NDArray) -> None:
    """Draw the electrodes that are over the volume."""
    x, y = place[:, 0], place[:, 1]
    side = block.cell[0]
    near = (x > block.easting[0] - 2 * side) & (
        x < block.easting[-1] + 2 * side
    )
    near &= (y > block.northing[0] - 2 * side) & (
        y < block.northing[-1] + 2 * side
    )
    size = 2.5 if near.sum() < 300 else 1.2
    ax.plot(x[near], y[near], ".", color="black", markersize=size)
