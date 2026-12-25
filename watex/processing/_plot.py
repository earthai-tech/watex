from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import MARK, data_color, new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..survey import Shot
    from ._spread import _Fit


def plot_phase(
    shot: Shot, fit: _Fit, channel: int, ax: Axes | None
) -> Axes:
    """Draw the measured phases of a channel and what they mean."""
    ax = new_axes(ax, (8, 5))
    f = shot.frequency
    smooth = (fit.ground(f) + fit.coupling(f))[channel]
    value = fit.ratio[channel]
    phase = np.angle(smooth) + np.angle(value / smooth)
    error = np.minimum(fit.error[channel] / np.abs(value), np.pi)
    ax.errorbar(
        f,
        -1000 * phase,
        yerr=1000 * error,
        color=data_color(),
        linestyle="none",
        marker="o",
        markersize=6,
        elinewidth=1,
        label="Measured",
    )
    fine = np.linspace(f.min(), f.max(), 50)
    ground = fit.ground(fine)
    total = ground + fit.coupling(fine)
    for ratio, style, label in (
        (total, "-", "Ground and cables"),
        (ground, "--", "Ground alone"),
    ):
        ax.plot(
            fine,
            -1000 * np.angle(ratio[channel]),
            color=MARK,
            linewidth=2,
            linestyle=style,
            label=label,
        )
    ax.set_xlim(0, 1.03 * f.max())
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Minus phase (mrad)")
    title = (
        f"Current at {shot.a:g} m, voltage from "
        f"{shot.m[channel]:g} to {shot.n[channel]:g} m"
    )
    return tidy(ax, title, below=-0.26, full=True)
