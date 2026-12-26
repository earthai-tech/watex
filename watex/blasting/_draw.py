"""Figures of the vibrations of a blast."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._vibration import BlastVibration

_BLUE, _RED, _GREY = "#15458f", "#c92a2a", "#8a8f98"


def draw_law(law: BlastVibration, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (7.6, 5.2))
    blasts = law.blasts_
    seen = [8.0, 80.0]
    if blasts is not None:
        x = blasts["scaled_distance"]
        seen = [min(8, 0.8 * x.min()), max(80, 1.25 * x.max())]
        ax.plot(
            x,
            blasts["speed"],
            "o",
            color=_BLUE,
            mec="white",
            ms=6,
            label="Recorded blasts",
        )
    x = np.geomspace(*seen, 200)
    found = law.predict(x, 1.0)
    ax.fill_between(
        x,
        found["speed_low"],
        found["speed_high"],
        color=_BLUE,
        alpha=0.15,
        lw=0,
        label="90 blasts in 100",
    )
    ax.plot(x, found["speed"], color=_BLUE, label="Middle")
    ax.axhline(
        law.rules_.speed,
        color=_RED,
        ls="--",
        label=f"Limit, {law.rules_.speed:g} mm/s",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Scaled distance (m/kg$^{1/2}$)")
    ax.set_ylabel("Speed of the ground (mm/s)")
    title = f"V = {law.constant_:,.0f} SD$^{{-{law.exponent_:.2f}}}$"
    return tidy(ax, title, below=-0.18, columns=4)


def draw_charge(law: BlastVibration, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (7.6, 5.2))
    least = law.rules_.house_distance
    x = np.linspace(50, max(1000, 2 * least), 200)
    found = law.max_charge(x)
    good = found["allowed"]
    ax.plot(
        x[good],
        found["charge"][good],
        color=_BLUE,
        label=f"{100 * law.chance:g} blasts in 100 pass the limit",
    )
    ax.plot(
        x,
        found["charge_middle"],
        color=_GREY,
        ls="--",
        label="Middle of the law: one in two",
    )
    if least > x[0]:
        ax.axvspan(
            x[0],
            least,
            color=_RED,
            alpha=0.12,
            lw=0,
            label=f"No blast under {least:g} m",
        )
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1.05 * found["charge_middle"].iloc[-1])
    ax.set_xlabel("Distance to the nearest house (m)")
    ax.set_ylabel("Charge at the same time (kg)")
    title = f"Highest charge, rules: {law.rules_.name}"
    return tidy(ax, title, below=-0.18, columns=3)
