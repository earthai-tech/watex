from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...api.typing import ArrayLike, NDArray
from ...plotting import section_levels
from ..ert import _plot as ert_plot

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ._section import IP

_LABELS = {
    "chargeability": "Chargeability (mV/V)",
    "phase": "Minus phase (mrad)",
}
_NAMES = {"chargeability": "Chargeability", "phase": "Phase"}


def _shown(ip: IP, values: ArrayLike) -> NDArray:
    """Return values that increase with the polarization."""
    values = np.asarray(values, dtype=float)
    return -values if ip.ip_ == "phase" else values


def plot_ip(
    ip: IP,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
) -> Axes:
    """Draw the chargeability or the phase of the ground."""
    values = _shown(ip, ip.section_[ip.ip_])
    if levels is None:
        seen = ert_plot.visible(ip)
        levels = section_levels(values[seen], log=False)
    unit = "mrad" if ip.ip_ == "phase" else "mV/V"
    name = title or ip._name
    text = f"{_NAMES[ip.ip_]}, misfit = {ip.ip_misfit_:.2g} {unit}"
    return ert_plot.draw(
        ip,
        ax,
        values,
        levels,
        _LABELS[ip.ip_],
        f"{name}: {text}" if name else text,
    )


def plot_normalized(
    ip: IP,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
) -> Axes:
    """Draw the polarization without the effect of the fluid."""
    values = ip.section_["normalized"].to_numpy()
    if levels is None:
        levels = section_levels(values[ert_plot.visible(ip)])
    return ert_plot.draw(
        ip,
        ax,
        values,
        levels,
        "Normalized polarization (mS/m)",
        title or "Polarization divided by the resistivity",
    )


def plot_misfit(
    ip: IP,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
) -> Axes:
    """Draw how far each measurement is from the section."""
    away = _shown(ip, ip.survey_.data[ip.ip_] - ip.ip_predicted_)
    if levels is None:
        size = max(float(ip.ip_misfit_), 1e-3)
        steps = np.array([1, 2, 3, 5, 10])
        levels = size * np.concatenate([-steps[::-1], steps])
    return ert_plot.pseudo(
        ip,
        ax,
        away,
        levels,
        title or "Measured minus calculated",
        _LABELS[ip.ip_],
        points=True,
    )


def plot_all(
    ip: IP,
    ax: Axes | None,
    levels: ArrayLike | None,
    title: str | None,
) -> Figure:
    """Draw measured, calculated and section with the same colors."""
    del ax
    measured = _shown(ip, ip.survey_.data[ip.ip_])
    predicted = _shown(ip, ip.ip_predicted_)
    if levels is None:
        ground = _shown(ip, ip.section_[ip.ip_])
        both = [measured, predicted, ground[ert_plot.visible(ip)]]
        levels = section_levels(np.concatenate(both), log=False)
    return ert_plot.three_panels(
        ip,
        measured,
        predicted,
        levels,
        f"apparent {ip.ip_}",
        lambda axes: plot_ip(ip, axes, levels, title),
    )


KINDS = {
    "ip": plot_ip,
    "normalized": plot_normalized,
    "all": plot_all,
    "ip_misfit": plot_misfit,
    "section": ert_plot.plot_model,
    "coverage": ert_plot.plot_coverage,
    "misfit": ert_plot.plot_misfit,
}
