"""Figures of the zones of a blast."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import new_axes, tidy
from ._draw_around import draw_around, draw_ring

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._zones import BlastZones

_COLORS = {"people": "#c92a2a", "machines": "#e8590c"}
_BLUE = "#15458f"


def draw_zones(
    zones: BlastZones, background: str | None, ax: Axes | None
) -> Axes:
    around = 1.15 * zones.people_
    ax = draw_around(
        zones.near_, background, around, ax, to_do=zones._to_do
    )
    limits = (*ax.get_xlim(), *ax.get_ylim())
    for zone, color in _COLORS.items():
        distance = getattr(zones, f"{zone}_")
        draw_ring(ax, zones._corners, limits, distance, color)
        ax.plot(
            *([], []),
            "--",
            color=color,
            label=f"{zone.capitalize()}, {distance:,.0f} m",
        )
    if zones._corners is not zones.near_._corners:
        ax.fill(
            *zones._corners.T,
            facecolor="none",
            edgecolor=_BLUE,
            hatch="////",
            lw=1.8,
            zorder=7,
            label="This blast",
        )
    tidy(ax, "", below=None)
    if background is not None:
        ax.grid(False)
    return ax


def draw_throw(zones: BlastZones, ax: Axes | None) -> Axes:
    ax = new_axes(ax, (7.6, 5.0))
    far, throw = zones._far, zones._throw
    end = 1.25 * max(zones.people_, throw.reach(far, 0.002))
    x = np.linspace(1, end, 400)
    ax.plot(
        x,
        100 * throw.chance(far, x),
        color=_BLUE,
        lw=2,
        label="Farthest rock",
    )
    ax.axvline(far, color="#8a8f98", ls=":", label="Careful formula")
    for zone, color in _COLORS.items():
        ax.axvline(
            getattr(zones, f"{zone}_"),
            color=color,
            ls="--",
            label=f"Zone of the {zone}",
        )
    ax.set_yscale("log")
    ax.set_ylim(0.1, 110)
    ax.set_xlim(0, end)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.set_xlabel("Distance from the blast (m)")
    ax.set_ylabel("Blasts that throw farther (in 100)")
    return tidy(ax, "", below=-0.3, columns=2)
