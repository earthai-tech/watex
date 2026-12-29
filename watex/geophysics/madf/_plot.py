from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import Colormap, LinearSegmentedColormap

from ...api.options import get_options
from ...api.typing import NDArray, Stations
from ...exceptions import ValidationError
from ...plotting import (
    draw_contours,
    plot_section,
    section_levels,
)
from ...utils.validation import check_option
from ._detectors import DETECTORS
from ._line import Line

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Gray for the usual ground, then blue, yellow and red.
_PALETTE = LinearSegmentedColormap.from_list(
    "madf",
    [
        (0.0, "#ebebeb"),
        (0.12, "#e0e0ee"),
        (0.25, "#8f95f5"),
        (0.4, "#1f35ee"),
        (0.52, "#5c68ac"),
        (0.6, "#a9a95a"),
        (0.7, "#ffee20"),
        (0.85, "#ff9a12"),
        (1.0, "#e31a10"),
    ],
)
_DOT = "#e8203a"
_SCORES = np.arange(1, 20) / 20
_LINES = np.arange(1, 10) / 10
_SCORE = "MADF score (0: usual, 1: unusual)"
_SETS = {
    "all": ("resistivity", "score"),
    "detectors": (*DETECTORS, "score"),
}
_VIEWS = ("score", *DETECTORS, "resistivity", "ratio")
# Size of the figure of several views (inches).
_WIDTH, _TALL = 10.0, 2.3
# Points of the smooth drawing, across and down.
_FINE = 260, 80


@dataclass(frozen=True)
class Drawing:
    """A line, what was found on it, and how to draw it."""

    line: Line
    table: pd.DataFrame
    threshold: float
    name: str
    smooth: float
    points: bool
    contours: bool
    colors: str | None
    stations: Stations

    @property
    def palette(self) -> Colormap:
        """Return the colors of the scores."""
        if self.colors is None:
            return _PALETTE
        if self.colors not in colormaps:
            raise ValidationError(
                f"Matplotlib has no colormap {self.colors!r}. "
                "`colors` can be 'jet' or 'viridis', for example."
            )
        return colormaps[self.colors]


def draw(
    drawing: Drawing,
    kind: str | Sequence[str],
    ax: Axes | Sequence[Axes] | None,
) -> Axes | Figure:
    """Draw one view, or several of them in one figure."""
    if not drawing.smooth >= 0:
        raise ValidationError(
            f"`smooth` can not be negative, got {drawing.smooth!r}."
        )
    if isinstance(kind, str):
        check_option(kind, (*_VIEWS, *_SETS), "kind")
        if kind not in _SETS:
            return _draw(drawing, kind, ax)
        kind = _SETS[kind]
    if not kind:
        raise ValidationError("`kind` has no view to draw.")
    for name in kind:
        check_option(name, _VIEWS, "kind")
    # Neighbors with the same unit share the scale of the last one.
    units = [n if n in ("resistivity", "ratio") else "" for n in kind]
    last = [
        i + 1 == len(units) or units[i + 1] != unit
        for i, unit in enumerate(units)
    ]
    axes = _panels(drawing, last) if ax is None else list(np.ravel(ax))
    if len(axes) != len(kind):
        raise ValidationError(
            f"{len(kind)} views need {len(kind)} axes, got "
            f"{len(axes)}."
        )
    for one, name, scale in zip(axes, kind, last, strict=True):
        _draw(drawing, name, one, scale)
    return axes[0].figure


def _panels(drawing: Drawing, scales: Sequence[bool]) -> list[Axes]:
    """Return axes with the room that each view needs."""
    options = get_options()
    hills = drawing.line.ground is not None
    over = 0.68 + options["ruler_gap"] / 72
    # The hills already have the distances, unless names replace them.
    axis = drawing.stations or (
        hills and options["section_distance"] == "both"
    )
    below = 0.5 * bool(axis)
    room = 0.9 if hills and not axis else 1.25
    under = [room if scale else 0.1 + below for scale in scales]
    height = sum(under) + len(scales) * (over + _TALL)
    fig = plt.figure(figsize=(_WIDTH, height))
    axes, top = [], height
    for room in under:
        top -= over + _TALL
        axes.append(
            fig.add_axes(
                (0.08, top / height, 0.9, _TALL / height),
            )
        )
        top -= room
    return axes


def _draw(
    drawing: Drawing, kind: str, ax: Axes | None, scale: bool = True
) -> Axes:
    line, table = drawing.line, drawing.table
    rated = kind not in ("resistivity", "ratio")
    values = table[kind].to_numpy(dtype=float)
    shown = values if rated else np.log(values)
    x, depth = line.x, line.depth
    if drawing.smooth > 0:
        x, depth, shown = spread(line, shown, drawing.smooth)
    if rated:
        levels, unit = _SCORES, _SCORE
    else:
        shown = np.exp(shown)
        if kind == "ratio":
            # The same colors on both sides of the usual value.
            far = np.abs(np.log(values))
            end = max(float(np.percentile(far, 98)), np.log(1.2))
            levels = np.exp(np.linspace(-end, end, 16))
            unit = "Resistivity / usual resistivity"
        else:
            levels, unit = (
                section_levels(values),
                "Resistivity (ohm.m)",
            )
    deep = "Pseudo-depth (m)" if line.source == "measured" else None
    text = _title(drawing, kind)
    gap = np.median(np.diff(line.electrodes))
    ax = plot_section(
        ax,
        x,
        depth,
        shown,
        levels,
        label=unit,
        title=f"{drawing.name}: {text}" if drawing.name else text,
        electrodes=line.electrodes,
        zone=line.zone,
        ground=line.ground,
        depth_name=deep or "Depth (m)",
        note=f"Electrode spacing {gap:g} m" if scale else "",
        scale=scale,
        stations=drawing.stations,
        palette=drawing.palette if rated else None,
    )
    if rated and drawing.contours:
        place = {
            "zone": line.zone,
            "ground": line.ground,
            "electrodes": line.electrodes,
        }
        draw_contours(
            ax,
            x,
            depth,
            shown,
            _LINES,
            colors="#3a3a3a",
            linewidths=0.35,
            alpha=0.7,
            zorder=2,
            **place,
        )
        if kind == "score" and shown.max() > drawing.threshold:
            draw_contours(
                ax,
                x,
                depth,
                shown,
                [drawing.threshold],
                colors="#111111",
                linewidths=1.5,
                zorder=2.5,
                **place,
            )
    if drawing.points and kind == "score":
        _draw_dots(ax, drawing)
    return ax


def _draw_dots(ax: Axes, drawing: Drawing) -> None:
    found = drawing.table["anomaly"].to_numpy()
    if not found.any():
        return
    line = drawing.line
    x, depth = line.x[found], line.depth[found]
    top = 0.0 if line.ground is None else np.interp(x, *line.ground)
    ax.scatter(
        x,
        top - depth,
        s=13,
        color=_DOT,
        edgecolors="#40000c",
        linewidths=0.4,
        zorder=4,
        gid="anomalies",
    )


def _title(drawing: Drawing, kind: str) -> str:
    if kind == "resistivity":
        measured = drawing.line.source == "measured"
        return (
            "Measured apparent resistivity"
            if measured
            else "Resistivity"
        )
    if kind == "ratio":
        return "Resistivity compared with its usual value"
    if kind in DETECTORS:
        return DETECTORS[kind]
    part = 100 * drawing.table["anomaly"].mean()
    return (
        f"MADF, {part:.1f} % of anomalies (score above "
        f"{drawing.threshold:.2f})"
    )


def spread(
    line: Line, values: NDArray, smooth: float
) -> tuple[NDArray, NDArray, NDArray]:
    """Return smooth values on a fine grid.

    Each place has the mean of the points around it. Distances are
    counted in points, because the rows are farther from each other
    where the line sees less.
    """
    number, depth = line.rows
    side, down = line.zone
    across = np.linspace(side.min(), side.max(), _FINE[0])
    last = max(down.max(), depth.max())
    rows = np.linspace(0, len(number) - 1, _FINE[1])
    deep = np.interp(rows, np.arange(len(number)), depth)
    deep = np.unique(np.concatenate([[0.0], deep, [last]]))
    level = np.interp(deep, depth, np.arange(len(number)))
    own = np.searchsorted(number, line.row)
    far_x = (across[:, None] - line.x) / (line.step * smooth)
    far_row = (level[:, None] - own) / smooth
    out = np.empty((len(deep), len(across)))
    for i, row in enumerate(far_row):
        weight = -(far_x**2 + row**2) / 2
        # Far from all the points, the nearest one still counts.
        weight = np.exp(weight - weight.max(axis=1, keepdims=True))
        out[i] = weight @ values / weight.sum(axis=1)
    grid_x, grid_depth = np.meshgrid(across, deep)
    return grid_x.ravel(), grid_depth.ravel(), out.ravel()
