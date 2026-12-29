"""Smooth curves for a print, that stay true to the values.

A section and a map are made of triangles between the points, and a
large print shows their corners. Curves replace them here. A curve
can go over the values around it, and draw a ring that nobody
measured: each value is kept between those of its neighbors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.tri import (
    CubicTriInterpolator,
    Triangulation,
    UniformTriRefiner,
)
from scipy.interpolate import (
    CloughTocher2DInterpolator,
    PchipInterpolator,
)
from scipy.spatial import Delaunay

from ..api.typing import NDArray

__all__ = ["close_gaps", "fine_ground", "fine_map", "fine_section"]

#: Triangles of a map after the division, at most.
_MOST = 150_000


def close_gaps(drawn: Any) -> None:
    """Give each color a thin side of the same color.

    Without it, a PDF or an SVG shows a white hair between two colors
    that touch.
    """
    drawn.set_edgecolor("face")
    drawn.set_linewidth(0.3)


def fine_ground(
    ground: tuple[NDArray, NDArray], electrodes: NDArray | None
) -> tuple[NDArray, NDArray]:
    """Return the surface as a curve through its known points.

    The mesh of an inversion has points on the straight lines between
    the electrodes. They are left out, or the curve would follow these
    lines. A point that is not on such a line was measured, and stays.
    """
    x, first = np.unique(np.asarray(ground[0], float), True)
    z = np.asarray(ground[1], float)[first]
    if len(x) < 3 or np.ptp(z) == 0:
        return ground
    knots = x[[0, -1]]
    if electrodes is not None:
        inside = (electrodes > x[0]) & (electrodes < x[-1])
        knots = np.unique([*knots, *np.asarray(electrodes)[inside]])
    while True:
        straight = np.interp(x, knots, np.interp(knots, x, z))
        bent = x[np.abs(z - straight) > 1e-3 * np.ptp(z)]
        if len(bent) == 0:
            break
        knots = np.unique([*knots, *bent])
    # Two points at almost the same place would make a step.
    apart = np.diff(knots, prepend=-np.inf) > 1e-6 * np.ptp(x)
    knots = knots[apart]
    if len(knots) < 3:
        return ground
    curve = PchipInterpolator(knots, np.interp(knots, x, z))
    fine = np.unique([*knots, *np.linspace(x[0], x[-1], 2000)])
    return fine, curve(fine)


def _ranges(
    triangles: NDArray, values: NDArray
) -> tuple[NDArray, NDArray]:
    """Return the lowest and the highest value around each triangle."""
    low, high = values.copy(), values.copy()
    for corner in triangles.T:
        np.minimum.at(low, corner, values[triangles].min(axis=1))
        np.maximum.at(high, corner, values[triangles].max(axis=1))
    return low[triangles].min(axis=1), high[triangles].max(axis=1)


def fine_section(
    x: NDArray,
    y: NDArray,
    values: NDArray,
    place: tuple[NDArray, NDArray],
    straight: NDArray,
) -> NDArray:
    """Return the values on a grid, from curves between the points.

    ``straight`` are those of flat triangles: they stay where the
    curves know nothing.
    """
    mesh = Delaunay(np.column_stack([x, y]))
    values = np.asarray(values, float)
    grid = CloughTocher2DInterpolator(mesh, values)(*place)
    low, high = _ranges(mesh.simplices, values)
    inside = mesh.find_simplex(np.stack(place, axis=-1))
    grid = np.clip(grid, low[inside], high[inside])
    known = (inside >= 0) & np.isfinite(grid)
    return np.where(known, grid, straight)


def fine_map(
    mesh: Triangulation, values: NDArray
) -> tuple[Triangulation, NDArray]:
    """Return smaller triangles, with values from curves."""
    values = np.asarray(values, float)
    parts = np.log(_MOST / len(mesh.triangles)) / np.log(4)
    parts = int(np.clip(parts, 0, 4))
    if parts == 0:
        return mesh, values
    refiner = UniformTriRefiner(mesh)
    fine, parent = refiner.refine_triangulation(
        return_tri_index=True, subdiv=parts
    )
    # The curves have an error of rounding on the sides, so ask for
    # the values of the points that the same division gives.
    _, out = refiner.refine_field(
        values,
        triinterpolator=CubicTriInterpolator(mesh, values, "geom"),
        subdiv=parts,
    )
    low, high = np.full((2, len(mesh.triangles)), values.mean())
    shown = (
        np.ones(len(low), bool) if mesh.mask is None else ~mesh.mask
    )
    low[shown], high[shown] = _ranges(mesh.triangles[shown], values)
    out = np.nan_to_num(np.ma.filled(out, np.nan), nan=values.mean())
    return fine, np.clip(out, low[parent], high[parent])
