"""Figures that help to choose the settings and check a section."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator

from ...api.typing import NDArray
from ...mesh import Mesh2D
from ...plotting import apply_look, data_color, new_axes
from ...survey import ElectricalSurvey
from ._blocks import Blocks
from ._plot import draw_boreholes, draw_buried
from ._settings import KnownZone, SectionSettings

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._section import ERT

_INK, _GRAY, _RED = "#222222", "#9aa5ad", "#c0392b"
_KNOWN = "#f2c14e"


def draw_blocks(
    ax: Axes | None,
    survey: ElectricalSurvey,
    mesh: Mesh2D,
    blocks: Blocks,
    settings: SectionSettings,
) -> Axes:
    """Draw the blocks, and the measurements over them."""
    ax = new_axes(ax, (10, 3.8))

    def height(x: NDArray, depth: NDArray) -> NDArray:
        return np.interp(x, mesh.x, mesh.elevation) - depth

    side, row = np.meshgrid(blocks.x, blocks.depth)
    z = mesh.height(side, row)
    grid = np.stack([side, z], axis=2)
    ax.add_collection(
        LineCollection(
            [*grid, *grid.swapaxes(0, 1)], colors=_GRAY, linewidths=0.5
        )
    )
    notes = []
    for zone in settings.zones:
        corners = _corners(zone)
        ax.add_patch(
            Polygon(
                np.column_stack([corners[0], height(*corners)]),
                facecolor=_KNOWN,
                edgecolor=_INK,
                alpha=0.7,
                linewidth=0.8,
            )
        )
    if settings.zones:
        notes.append(Patch(color=_KNOWN, label="Known zone"))
    for i, line in enumerate(settings.borders):
        x, depth = np.array(line).T
        notes += ax.plot(
            x,
            height(x, depth),
            color=_RED,
            lw=2,
            label="Border" if i == 0 else None,
        )[: i == 0]
    draw_boreholes(ax, mesh.x, mesh.elevation, settings.boreholes)
    place = survey.pseudo_position()
    x, depth = place["x"].to_numpy(), place["depth"].to_numpy()
    notes += ax.plot(
        x,
        height(x, depth),
        ".",
        color=data_color(),
        ms=2.5,
        label="Measurement",
    )
    if survey.buried:
        draw_buried(ax, survey)
    top = survey.electrodes[survey.depth == 0]
    ax.plot(top["x"], top["elevation"], "|", color=_INK, ms=7)
    ax.set_xlim(blocks.x[0], blocks.x[-1])
    low, high = z.min(), z.max()
    ax.set_ylim(low, high + 0.03 * (high - low))
    ax.set_xlabel("Distance (m)")
    flat = np.ptp(mesh.elevation) == 0
    ax.set_ylabel("Depth (m)" if flat else "Elevation (m)")
    if flat:
        ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
    ax.spines[["top", "right"]].set_visible(False)
    rows, columns = len(blocks.depth) - 1, len(blocks.x) - 1
    ax.set_title(
        f"{rows * columns} blocks in {rows} rows, "
        f"{len(survey)} measurements",
        loc="left",
        fontsize="medium",
        pad=20,
    )
    ax.legend(
        handles=notes,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncols=3,
        frameon=False,
        fontsize="small",
    )
    return apply_look(ax, frame=False, grid=False)


def _corners(zone: KnownZone) -> tuple[NDArray, NDArray]:
    if zone.corners is not None:
        x, depth = np.array(zone.corners).T
        return x, depth
    (left, right), (top, bottom) = zone.x, zone.depth
    return (
        np.array([left, right, right, left]),
        np.array([top, top, bottom, bottom]),
    )


def draw_errors(
    ert: ERT, ax: Axes | None, limit: float | None
) -> Axes:
    """Draw how many measurements have each difference."""
    ax = new_axes(ax, (7, 3.6))
    away = ert.differences_
    steps = np.linspace(0, max(np.percentile(away, 99), 1), 31)
    # What is beyond the last step is in the last bar.
    shown = np.minimum(away, steps[-1])
    if limit is None:
        ax.hist(
            shown, steps, color=data_color(), edgecolor="white", lw=0.6
        )
        text = f"half of them within {np.median(away):.2g}%"
    else:
        far = away > limit
        ax.hist(
            [shown[~far], shown[far]],
            steps,
            stacked=True,
            color=[data_color(), _RED],
            edgecolor="white",
            lw=0.6,
        )
        ax.axvline(min(limit, steps[-1]), color=_INK, lw=1, ls="--")
        text = f"{far.sum()} of {len(away)} above {limit:g}%"
    ax.set_xlabel("Difference between measured and calculated (%)")
    ax.set_ylabel("Measurements")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(
        f"Errors of the resistivity: {text}",
        loc="left",
        fontsize="medium",
    )
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def draw_progress(ert: ERT, ax: Axes | None) -> Axes:
    """Draw the RMS after each iteration."""
    ax = new_axes(ax, (6, 3.4))
    count = np.arange(1, len(ert.history_) + 1)
    ax.plot(count, ert.history_, "o-", color=data_color())
    ax.set_xlabel("Iteration")
    ax.set_ylabel("RMS (%)")
    ax.set_ylim(0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.25)
    ax.set_title(
        f"RMS {ert.history_[-1]:.1f}% after {count[-1]} iterations",
        loc="left",
        fontsize="medium",
    )
    ax.spines[["top", "right"]].set_visible(False)
    return apply_look(ax)
