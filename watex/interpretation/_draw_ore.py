"""Figures of an ore body: map, body in 3D, curves and range."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.ndimage import uniform_filter

from ..plotting import new_axes, section_colors, section_levels, tidy
from ._block import edges
from ._draw import (
    _add,
    _add_scale,
    _draw_box,
    _draw_lines,
    _finish,
    _height,
    _new,
)
from ._draw_quarry import _round

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d import Axes3D

    from ..api.typing import NDArray
    from ._ore import OreEstimate

_BLUE, _RED = "#15458f", "#c92a2a"
# How light the sides of a cell are: up or down, north or south, and
# east or west.
_LIGHT = (1.0, 0.72, 0.86)


def draw_map(
    found: OreEstimate, ax: Axes | None, holes: pd.DataFrame | None
) -> Axes:
    block = found.block_
    side, height = block.cell
    x, y = edges(block.easting, side), edges(block.northing, side)
    ax = new_axes(ax, (8.6, 6.0))
    known = np.isfinite(found.chance_).any(axis=0)
    thick = np.nansum(found.chance_, axis=0) * height
    drawn = ax.pcolormesh(
        x, y, np.where(known, thick, np.nan), cmap="YlOrRd"
    )
    bar = ax.figure.colorbar(drawn, ax=ax, shrink=0.8, pad=0.03)
    bar.set_label(f"Ore over {_name(found)}, expected thickness (m)")
    for i, sheet in enumerate(block.sheets.values()):
        ax.plot(
            *sheet.place.T,
            color="#333333",
            lw=0.9,
            ls="--",
            label=None if i else "Lines",
        )
    pieces = found.pieces_
    names = {True: "Pieces with ore", False: "Pieces without ore"}
    for ore, color in ((False, "white"), (True, _BLUE)):
        some = pieces[(pieces["grade"] >= found.cutoff) == ore]
        if len(some):
            ax.plot(
                *(some["easting"], some["northing"]),
                "o",
                ms=5,
                mfc=color,
                mec="black",
                mew=0.6,
                label=names[ore],
                zorder=5,
            )
    if holes is not None and len(holes):
        _draw_holes(ax, holes)
    ax.set(xlabel="Easting (m)", ylabel="Northing (m)")
    ax.set_aspect("equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    low, high = (
        f"{_round(v) / 1e6:.3g}"
        for v in (found.tonnage_low_, found.tonnage_high_)
    )
    title = f"Ore over {_name(found)}: {low} to {high} Mt"
    return tidy(ax, title, below=-0.28, columns=4)


def _draw_holes(ax: Axes, holes: pd.DataFrame) -> None:
    side = np.radians(holes["azimuth"])
    long = holes["length"] * np.cos(np.radians(holes["dip"]))
    x, y = holes["easting"], holes["northing"]
    ends = x + long * np.sin(side), y + long * np.cos(side)
    ax.plot([x, ends[0]], [y, ends[1]], color=_RED, lw=2.2, zorder=6)
    ax.plot(
        *(x, y),
        "o",
        ms=13,
        mfc=_RED,
        mec="white",
        label="Boreholes to drill",
        zorder=7,
    )
    for n, place in enumerate(zip(x, y, strict=True), 1):
        ax.annotate(
            f"{n}",
            place,
            ha="center",
            va="center",
            color="white",
            fontsize="small",
            zorder=8,
        )


def draw_body(
    found: OreEstimate,
    ax: Axes3D | None,
    holes: pd.DataFrame | None,
    height: float | None,
    view: tuple[float, float],
) -> Axes3D:
    """Draw the cells that are likely ore, colored by their grade."""
    ax = _new(ax, view)
    block = found.block_
    scale = _height(block) if height is None else height
    ore = np.nan_to_num(found.chance_) >= 0.5
    levels = None
    if ore.any():
        faces, values, light = _find_sides(found, ore)
        # One single grade has no scale of colors.
        top = 1.05 * values.min()
        levels = section_levels(np.append(values, top), log=False)
        tint, norm = section_colors(levels)
        paint = tint(norm(values))
        paint[:, :3] *= light[:, None]
        _add(ax, faces, paint)
    _draw_box(ax, block)
    _draw_lines(ax, block)
    _draw_drilled(ax, found)
    if holes is not None:
        _draw_planned(ax, holes)
    # The view fills the figure, so a legend of the axes goes out.
    alone = len(ax.figure.axes) == 1
    (ax.figure if alone else ax).legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        frameon=False,
        fontsize="small",
    )
    _finish(ax, block, scale)
    if levels is not None:
        name = found.pieces_.attrs["name"]
        _add_scale(ax, levels, f"Expected grade ({found.unit} {name})")
    return ax


def _find_sides(
    found: OreEstimate, ore: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the sides of the cells that touch poorer ground."""
    block = found.block_
    side, tall = block.cell
    size = np.array([side, side, tall]) / 2
    padded = np.pad(ore, 1)
    # The mean with the next cells, to see the richer parts and not
    # the chance of the 200 deposits.
    part = uniform_filter(ore.astype(float), 3)
    grades = uniform_filter(np.where(ore, found.grades_, 0), 3)
    grades = grades / np.where(ore, part, 1)
    faces, values, light = [], [], []
    for axis, bright in enumerate(_LIGHT):
        # The axes of the block are down, north and east.
        up = 2 - axis
        one, two = (n for n in range(3) if n != up)
        for way in (-1, 1):
            near = np.roll(padded, -way, axis)[1:-1, 1:-1, 1:-1]
            k, i, j = np.nonzero(ore & ~near)
            middle = np.column_stack(
                [
                    *(block.easting[j], block.northing[i]),
                    block.elevation[i, j] - block.depth[k],
                ]
            )
            corners = np.zeros((4, 3))
            corners[:, up] = -way if axis == 0 else way
            corners[:, one] = -1, 1, 1, -1
            corners[:, two] = -1, -1, 1, 1
            faces.append(middle[:, None] + corners * size)
            values.append(grades[k, i, j])
            light.append(np.full(len(k), bright))
    return tuple(map(np.concatenate, (faces, values, light)))


def _draw_drilled(ax: Axes3D, found: OreEstimate) -> None:
    """Draw the pieces of the boreholes, over and under the cut-off."""
    pieces = found.pieces_
    level = _find_ground(found, pieces) - pieces["depth"]
    first = True
    for _, rows in pieces.groupby("hole", sort=False):
        ax.plot(
            *(rows["easting"], rows["northing"], level[rows.index]),
            color="#111111",
            lw=1.2,
            zorder=20,
            label="Boreholes" if first else None,
        )
        first = False
    rich = pieces["grade"] >= found.cutoff
    if rich.any():
        ax.plot(
            *(pieces.loc[rich, n] for n in ("easting", "northing")),
            level[rich],
            "o",
            ms=4,
            mfc=_BLUE,
            mec="white",
            mew=0.5,
            zorder=21,
            label="Pieces with ore",
        )


def _find_ground(found: OreEstimate, places: pd.DataFrame) -> NDArray:
    """Return the elevation of the ground over these places."""
    block = found.block_
    i, j = (
        np.abs(places[name].to_numpy()[:, None] - axis).argmin(axis=1)
        for name, axis in (
            ("northing", block.northing),
            ("easting", block.easting),
        )
    )
    return block.elevation[i, j]


def _draw_planned(ax: Axes3D, holes: pd.DataFrame) -> None:
    for n, hole in enumerate(holes.itertuples(), 1):
        dip, side = np.radians([hole.dip, hole.azimuth])
        along = np.array([0, hole.length])
        x = hole.easting + along * np.cos(dip) * np.sin(side)
        y = hole.northing + along * np.cos(dip) * np.cos(side)
        z = hole.elevation - along * np.sin(dip)
        ax.plot(
            *(x, y, z),
            color=_RED,
            lw=2.4,
            zorder=22,
            label="Boreholes to drill" if n == 1 else None,
        )
        ax.text(
            *(x[0], y[0], z[0]),
            f" {n}",
            color=_RED,
            weight="bold",
            zorder=25,
        )


def _name(found: OreEstimate) -> str:
    return (
        f"{found.cutoff:g} {found.unit} {found.pieces_.attrs['name']}"
    )


def draw_curve(found: OreEstimate, ax: Axes | None) -> Axes:
    table = found.curve()
    ax = new_axes(ax, (8.0, 4.8))
    cutoff = table["cutoff"]
    ax.fill_between(
        cutoff,
        table["tonnage_low"] / 1e6,
        table["tonnage_high"] / 1e6,
        color=_BLUE,
        alpha=0.18,
        lw=0,
    )
    ax.plot(
        cutoff, table["tonnage"] / 1e6, color=_BLUE, label="Tonnes"
    )
    ax.axvline(found.cutoff, color="black", lw=0.9, ls=":")
    ax.set_ylim(0)
    ax.set_xlim(cutoff.min(), cutoff.max())
    name = found.pieces_.attrs["name"]
    ax.set(
        xlabel=f"Cut-off grade ({found.unit} {name})",
        ylabel="Ore (Mt)",
    )
    other = ax.twinx()
    other.plot(cutoff, table["grade"], color=_RED, ls="--")
    # In the legend of the first axes, which is the one that is kept.
    ax.plot([], [], color=_RED, ls="--", label="Mean grade")
    other.set_ylim(0)
    other.set_ylabel(f"Mean grade of the ore ({found.unit})")
    other.grid(False)
    return tidy(ax, "Tonnes and grade, with their 90 % range")


def draw_range(found: OreEstimate, ax: Axes | None) -> Axes:
    table = found._find_progress()
    ax = new_axes(ax, (8.0, 4.8))
    count = table["boreholes"]
    middle = table["middle"] / 1e6
    ends = np.abs(table[["low", "high"]].to_numpy().T / 1e6 - [middle])
    ax.errorbar(
        *(count, middle),
        yerr=ends,
        fmt="o",
        color=_BLUE,
        capsize=5,
        lw=2,
        label="Middle and 90 % range",
    )
    top = float(table["high"].max()) / 1e6
    if len(table) > 1 and top > 20 * max(middle.iloc[-1], 1e-9):
        # One very wide range at the start would hide all the others.
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:g}")
        )
    else:
        ax.set_ylim(0)
    ax.set_xticks(count)
    ax.set(
        xlabel="Number of boreholes",
        ylabel=f"Ore over {_name(found)} (Mt)",
    )
    return tidy(ax, "What the boreholes bring to the range")
