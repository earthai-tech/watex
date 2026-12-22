from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from ...api.typing import ArrayLike, NDArray
from ...plotting import plot_section, section_levels

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ._section import ERT

_RHO = "Resistivity (ohm.m)"


def _covered(ert: ERT) -> tuple[NDArray, NDArray]:
    """Return the zone that the measurements describe."""
    place = ert.survey_.pseudo_position()
    return place["x"].to_numpy(), place["depth"].to_numpy()


def visible(ert: ERT) -> NDArray:
    """Tell which blocks are in the zone that is drawn."""
    x, depth = _covered(ert)
    table = ert.section_
    inside = table["x"].between(x.min(), x.max())
    return (inside & (table["depth"] < depth.max())).to_numpy()


def _ground(ert: ERT) -> tuple[NDArray, NDArray] | None:
    mesh = ert.mesh_
    flat = np.ptp(mesh.elevation) == 0
    return None if flat else (mesh.x, mesh.elevation)


def _spacing(ert: ERT) -> str:
    unit = np.median(np.diff(ert.survey_.electrodes["x"]))
    return f"Electrode spacing {unit:g} m"


def draw(
    ert: ERT,
    ax: Axes | None,
    values: NDArray,
    levels: ArrayLike,
    label: str,
    title: str,
) -> Axes:
    """Draw one value for each block."""
    table = ert.section_
    return plot_section(
        ax,
        table["x"].to_numpy(),
        table["depth"].to_numpy(),
        np.asarray(values),
        levels,
        label=label,
        title=title,
        electrodes=ert.survey_.electrodes["x"].to_numpy(),
        zone=_covered(ert),
        ground=_ground(ert),
        note=_spacing(ert),
    )


def _headline(ert: ERT, title: str | None) -> str:
    name = title or ert._name
    text = (
        f"Iteration {ert.n_iter_}, weighted RMS = {ert.misfit_:.1f}%, "
        f"abs. error = {ert.abs_error_:.1f}%"
    )
    return (
        f"{name}: {text}" if name else f"Resistivity section: {text}"
    )


def plot_model(
    ert: ERT,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
) -> Axes:
    """Draw the resistivity of the ground."""
    if levels is None:
        levels = section_levels(
            ert.section_["resistivity"][visible(ert)]
        )
    return draw(
        ert,
        ax,
        ert.section_["resistivity"],
        levels,
        _RHO,
        _headline(ert, title),
    )


def plot_coverage(
    ert: ERT,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
) -> Axes:
    """Draw where the data say something about the ground."""
    if levels is None:
        levels = np.geomspace(1e-4, 0.5, 9)
    return draw(
        ert,
        ax,
        ert.section_["coverage"],
        levels,
        "Coverage (1 is the best seen block)",
        title or "What the measurements can see",
    )


def pseudo(
    ert: ERT,
    ax: Axes | None,
    values: NDArray,
    levels: ArrayLike,
    title: str,
    label: str = _RHO,
    *,
    points: bool = False,
    scale: bool = True,
) -> Axes:
    """Draw one value for each measurement."""
    x, depth = _covered(ert)
    return plot_section(
        ax,
        x,
        depth,
        values,
        levels,
        label=label,
        title=title,
        electrodes=ert.survey_.electrodes["x"].to_numpy(),
        depth_name="Pseudo-depth (m)",
        points=points,
        scale=scale,
    )


def plot_misfit(
    ert: ERT,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
) -> Axes:
    """Draw how far each measurement is from the section."""
    if levels is None:
        levels = np.array(
            [-100, -50, -20, -10, -5, 5, 10, 20, 50, 100]
        )
    return pseudo(
        ert,
        ax,
        100 * (ert.measured_ / ert.predicted_ - 1),
        levels,
        title or "Measured minus calculated",
        "Difference (%)",
        points=True,
    )


def plot_all(
    ert: ERT,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
) -> Figure:
    """Draw measured, calculated and section with the same colors."""
    if levels is None:
        both = np.concatenate(
            [
                ert.measured_,
                ert.predicted_,
                ert.section_["resistivity"][visible(ert)],
            ]
        )
        levels = section_levels(both)
    del ax
    return three_panels(
        ert,
        ert.measured_,
        ert.predicted_,
        levels,
        "apparent resistivity",
        lambda axes: plot_model(ert, axes, levels, title),
    )


def three_panels(
    ert: ERT,
    measured: NDArray,
    predicted: NDArray,
    levels: ArrayLike,
    name: str,
    draw_section: Callable[[Axes], Axes],
) -> Figure:
    """Draw two pseudosections over a section."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 9.2))
    fig.subplots_adjust(
        left=0.08, right=0.98, top=0.93, bottom=0.09, hspace=0.45
    )
    pseudo(
        ert, axes[0], measured, levels, f"Measured {name}", scale=False
    )
    pseudo(
        ert,
        axes[1],
        predicted,
        levels,
        f"Calculated {name}",
        scale=False,
    )
    draw_section(axes[2])
    return fig


KINDS = {
    "section": plot_model,
    "all": plot_all,
    "coverage": plot_coverage,
    "misfit": plot_misfit,
}
