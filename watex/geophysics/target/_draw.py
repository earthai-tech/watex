"""Draw a target on a section, with the wells."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import Colormap, LinearSegmentedColormap
from scipy.spatial import KDTree

from ...api.options import get_options
from ...api.typing import NDArray, Stations
from ...exceptions import ValidationError
from ...plotting import draw_contours, plot_section, section_levels
from ...utils.validation import check_option
from ..madf._line import Line
from ..madf._plot import spread

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Gray far from the target, then yellow, brown and dark red.
_PALETTE = LinearSegmentedColormap.from_list(
    "target",
    [
        (0.0, "#ececec"),
        (0.25, "#e3dfd0"),
        (0.5, "#f1cf5b"),
        (0.7, "#d98a2b"),
        (1.0, "#7a1f12"),
    ],
)
_TYPES = (
    *("#7a1f12", "#d9772b", "#f1cf5b", "#9fbf5a", "#3f9d7c"),
    *("#4c9ed9", "#3a5fa8", "#6b4f9e", "#b07fc0", "#8a8f96"),
    *("#c9ced4", "#4a4f55"),
)
_STEPS = np.arange(1, 20) / 20
_WIDTH, _TALL = 10.0, 2.3
_LABELS = {
    "chargeability": "Chargeability (mV/V)",
    "phase": "Minus phase (mrad)",
}


@dataclass(frozen=True)
class Drawing:
    """A line, where its target is, and how to draw it."""

    line: Line
    table: pd.DataFrame
    polarization: str | None
    threshold: float
    wells: pd.DataFrame | None
    types: pd.DataFrame | None
    target: str
    name: str
    smooth: float
    contours: bool
    colors: str | None
    stations: Stations

    @property
    def views(self) -> tuple[str, ...]:
        """Return the names of what can be drawn."""
        more = (
            ("polarization", "normalized") if self.polarization else ()
        )
        types = (
            ("type", "membership") if self.types is not None else ()
        )
        chance = ("chance",) if "chance" in self.table else ()
        return ("score", *chance, "resistivity", *more, *types)

    @property
    def palette(self) -> Colormap:
        """Return the colors of the score."""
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
    known = drawing.views
    if isinstance(kind, str):
        check_option(kind, (*known, "all"), "kind")
        if kind != "all":
            return _draw(drawing, kind, ax)
        kind = ["resistivity", "score"]
        if drawing.polarization:
            kind.insert(1, "polarization")
    if not kind:
        raise ValidationError("`kind` has no view to draw.")
    for name in kind:
        check_option(name, known, "kind")
    axes = (
        panels(drawing.line, drawing.stations, len(kind))
        if ax is None
        else np.ravel(ax)
    )
    if len(axes) != len(kind):
        raise ValidationError(
            f"{len(kind)} views need {len(kind)} axes, got "
            f"{len(axes)}."
        )
    for one, name in zip(axes, kind, strict=True):
        _draw(drawing, name, one)
    return axes[0].figure


def panels(line: Line, stations: Stations, count: int) -> list[Axes]:
    """Return axes with the room that each view needs."""
    options = get_options()
    hills = line.ground is not None
    over = 0.68 + options["ruler_gap"] / 72
    axis = stations or (
        hills and options["section_distance"] == "both"
    )
    under = (0.9 if hills and not axis else 1.25) + 0.5 * bool(axis)
    height = count * (over + _TALL + under)
    fig = plt.figure(figsize=(_WIDTH, height))
    axes, top = [], height
    for _ in range(count):
        top -= over + _TALL
        axes.append(
            fig.add_axes((0.08, top / height, 0.9, _TALL / height))
        )
        top -= under
    return axes


def _draw(drawing: Drawing, kind: str, ax: Axes | None) -> Axes:
    line, table = drawing.line, drawing.table
    column = drawing.polarization if kind == "polarization" else kind
    values = table[column].to_numpy(dtype=float)
    x, depth, shown = line.x, line.depth, values
    options: dict[str, object] = {}
    share = kind in ("score", "membership", "chance")
    if kind == "polarization":
        shown = np.abs(values)
        levels = section_levels(shown, log=False)
        unit, text = _LABELS[column], "Polarization"
    elif kind == "resistivity":
        levels, unit = section_levels(values), "Resistivity (ohm.m)"
        text = "Resistivity"
    elif kind == "normalized":
        levels, unit = section_levels(values), "mS/m"
        text = "Polarization divided by the resistivity"
    elif kind == "type":
        count = len(drawing.types)
        levels = np.arange(1, count) + 0.5
        options["classes"] = [
            (_name_type(drawing.types, i), _TYPES[i % len(_TYPES)])
            for i in range(count)
        ]
        options["grid"], shown = _paint(line, values)
        unit, text = "Type of ground (ohm.m)", "Types of ground"
    elif kind == "membership":
        levels, unit = _STEPS, "How much a block is of its type"
        text = "Membership"
    elif kind == "chance":
        levels = _STEPS
        unit = "Part of the sections where the block is found"
        text = f"Chance of {drawing.target}"
    else:
        levels, unit = _STEPS, "Score (0: other ground, 1: target)"
        part = 100 * table["found"].mean()
        text = f"Score of {drawing.target}, {part:.1f} % of the blocks"
    if share:
        options["palette"] = drawing.palette
    if drawing.smooth > 0 and kind != "type":
        log = not share and kind != "polarization"
        shown = np.log(shown) if log else shown
        x, depth, shown = spread(line, shown, drawing.smooth)
        shown = np.exp(shown) if log else shown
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
        note=f"Electrode spacing {gap:g} m",
        stations=drawing.stations,
        **options,
    )
    if drawing.contours and kind == "score":
        if shown.min() < drawing.threshold < shown.max():
            draw_contours(
                ax,
                x,
                depth,
                shown,
                [drawing.threshold],
                colors="#111111",
                linewidths=1.6,
                zorder=2.5,
                zone=line.zone,
                ground=line.ground,
                electrodes=line.electrodes,
            )
        _draw_doubt(ax, drawing)
    if drawing.wells is not None:
        _draw_wells(ax, drawing)
    return ax


def _paint(
    line: Line, values: NDArray
) -> tuple[tuple[NDArray, NDArray], NDArray]:
    """Return small cells that take the type of the nearest point."""
    side, down = line.zone
    x = np.linspace(side.min(), side.max(), 301)
    depth = np.linspace(0, max(down.max(), line.depth.max()), 121)
    number, middle = line.rows
    level = np.arange(len(number))
    cells = np.meshgrid(
        (x[1:] + x[:-1]) / 2 / line.step,
        np.interp((depth[1:] + depth[:-1]) / 2, middle, level),
    )
    place = np.column_stack(
        [line.x / line.step, np.searchsorted(number, line.row)]
    )
    near = KDTree(place).query(
        np.column_stack([c.ravel() for c in cells])
    )[1]
    side, down = np.meshgrid(x, depth)
    return (side, _height(line, side) - down), values[near]


def _name_type(types: pd.DataFrame, i: int) -> str:
    return f"{types['resistivity'].iloc[i]:.3g}"


def _height(line: Line, x: NDArray) -> NDArray:
    if line.ground is None:
        return np.zeros_like(np.asarray(x, dtype=float))
    return np.interp(x, *line.ground)


def _draw_doubt(ax: Axes, drawing: Drawing) -> None:
    """Mark the ground that no well met."""
    if "known" not in drawing.table:
        return
    lost = ~drawing.table["known"].to_numpy()
    line = drawing.line
    x, depth = line.x[lost], line.depth[lost]
    ax.scatter(
        x,
        _height(line, x) - depth,
        s=9,
        marker="x",
        color="#5b6470",
        linewidths=0.6,
        zorder=3,
        gid="not_decided",
    )


def _draw_wells(ax: Axes, drawing: Drawing) -> None:
    """Draw the wells, dark where they met the target."""
    for _, rows in drawing.wells.groupby("site", sort=False):
        x = float(rows["x"].iloc[0])
        top = float(_height(drawing.line, np.array([x]))[0])
        ends = [0.0, float(rows["bottom"].max())]
        ax.plot(
            [x, x],
            [top - ends[0], top - ends[1]],
            color="#111111",
            lw=6,
            solid_capstyle="butt",
            zorder=4,
        )
        for _, row in rows.iterrows():
            ax.plot(
                [x, x],
                [top - row["top"], top - row["bottom"]],
                color="#b3262e" if row["target"] else "white",
                lw=3.6,
                solid_capstyle="butt",
                zorder=5,
                gid="well",
            )
