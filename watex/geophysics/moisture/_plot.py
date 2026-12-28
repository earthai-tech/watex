"""Draw the water content of a section."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...api.typing import Stations
from ...exceptions import ValidationError
from ...plotting import plot_section, section_levels
from ...utils.validation import check_option
from ..madf._line import Line
from ..madf._plot import spread
from ..target._draw import panels

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_TITLES = {
    "water_content": "Water content",
    "low": "Water content, low end (5%)",
    "high": "Water content, high end (95%)",
    "resistivity": "Resistivity",
}
_ALL = ("resistivity", "low", "water_content", "high")
_PALETTE = "YlGnBu"


def draw(
    line: Line,
    table: pd.DataFrame,
    samples: pd.DataFrame | None,
    kind: str | Sequence[str],
    ax: Axes | Sequence[Axes] | None,
    **options: Any,
) -> Axes | Figure:
    """Draw one view, or several of them in one figure."""
    if not options["smooth"] >= 0:
        raise ValidationError("`smooth` can not be negative.")
    if isinstance(kind, str):
        check_option(kind, (*_TITLES, "all"), "kind")
        if kind != "all":
            return _draw(line, table, samples, kind, ax, **options)
        kind = _ALL
    if not kind:
        raise ValidationError("`kind` has no view to draw.")
    for name in kind:
        check_option(name, tuple(_TITLES), "kind")
    if ax is None:
        ax = panels(line, options["stations"], len(kind))
    axes = np.ravel(ax)
    if len(axes) != len(kind):
        raise ValidationError(
            f"{len(kind)} views need {len(kind)} axes, got "
            f"{len(axes)}."
        )
    for one, name in zip(axes, kind, strict=True):
        _draw(line, table, samples, name, one, **options)
    return axes[0].figure


def _draw(
    line: Line,
    table: pd.DataFrame,
    samples: pd.DataFrame | None,
    kind: str,
    ax: Axes | None,
    *,
    name: str,
    smooth: float,
    stations: Stations,
) -> Axes:
    values = table[kind].to_numpy()
    log = kind == "resistivity"
    more = {}
    if log:
        levels, unit = section_levels(values), "Resistivity (ohm.m)"
    else:
        # The same colors in all the views of the water.
        values = 100 * values
        top = 100 * np.percentile(table["high"], 99)
        step = 5 if top > 30 else 2
        levels = np.arange(step, top + step, step)
        unit = "Water (% of the volume)"
        more["palette"] = plt.get_cmap(_PALETTE)
    x, depth, shown = line.x, line.depth, values
    if smooth > 0:
        shown = np.log(shown) if log else shown
        x, depth, shown = spread(line, shown, smooth)
        shown = np.exp(shown) if log else shown
    text = _TITLES[kind]
    gap = np.median(np.diff(line.electrodes))
    ax = plot_section(
        ax,
        x,
        depth,
        shown,
        levels,
        label=unit,
        title=f"{name}: {text}" if name else text,
        electrodes=line.electrodes,
        zone=line.zone,
        ground=line.ground,
        note=f"Electrode spacing {gap:g} m",
        stations=stations,
        **more,
    )
    if samples is not None and not log:
        top = 0.0
        if line.ground is not None:
            top = np.interp(samples["x"], *line.ground)
        edges = np.append(levels, levels[-1] + 5)
        ax.scatter(
            samples["x"],
            top - samples["depth"],
            c=100 * samples["water_content"],
            cmap=_PALETTE,
            vmin=0,
            vmax=edges[-1],
            s=42,
            edgecolors="black",
            linewidths=1,
            zorder=5,
            gid="sample",
        )
    return ax
