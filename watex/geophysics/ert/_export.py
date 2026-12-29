"""Write a section for Surfer, or as a table."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.interpolate import (
    LinearNDInterpolator,
    NearestNDInterpolator,
)
from scipy.spatial import ConvexHull, cKDTree

from ...api.typing import NDArray, PathLike
from ...exceptions import ValidationError
from ._plot import _covered, _visible

if TYPE_CHECKING:
    from ...io import MapGrid
    from ._section import ERT

# Columns that change by factors, not by differences.
_LOG = {"resistivity", "conductivity", "low", "median", "high"}


def section_table(ert: ERT) -> pd.DataFrame:
    """Return the blocks that the measurements describe."""
    table = ert.section_[_visible(ert)].reset_index(drop=True)
    place = table.columns.get_loc("resistivity") + 1
    table.insert(place, "conductivity", 1000 / table["resistivity"])
    points = ert.survey_.coordinates
    if points is not None:
        order = points.sort_values("x")
        for i, name in enumerate(n for n in order if n != "x"):
            table.insert(
                1 + i,
                name,
                _follow(table["x"], order["x"], order[name]),
            )
    return table


def _follow(
    x: pd.Series, known: pd.Series, value: pd.Series
) -> NDArray:
    """Return values along the line, and beyond its known points."""
    x, known, value = (
        one.to_numpy(float) for one in (x, known, value)
    )
    out = np.interp(x, known, value)
    if len(known) > 1:
        for side, i, j in (
            (x < known[0], 0, 1),
            (x > known[-1], -1, -2),
        ):
            slope = (value[i] - value[j]) / (known[i] - known[j])
            out[side] = value[i] + slope * (x[side] - known[i])
    return out


def section_grid(ert: ERT, value: str, step: float | None) -> MapGrid:
    """Return the section on a regular grid of x and elevation."""
    from ...io import MapGrid

    table = ert.section_.assign(
        conductivity=1000 / ert.section_["resistivity"]
    )
    names = [n for n in table if n not in ("x", "depth", "elevation")]
    if value not in names:
        raise ValidationError(
            f"`value`={value!r} is not in this section. Use one of "
            f"{', '.join(names)}."
        )
    values = table[value].to_numpy(float)
    if step is None:
        step = ert.survey_.spacing / 4
    elif step <= 0:
        raise ValidationError("`step` must be more than 0.")
    mesh = ert.mesh_
    side, deep = _covered(ert)
    surface = np.interp(side, mesh.x, mesh.elevation)
    top = mesh.elevation[
        (mesh.x >= side.min()) & (mesh.x <= side.max())
    ]
    x = np.arange(side.min(), side.max() + step / 2, step)
    y = np.arange((surface - deep).min(), top.max() + step, step)
    if len(x) * len(y) > 4e6:
        raise ValidationError(
            f"A `step` of {step:g} m gives {len(x) * len(y):.0f} "
            "points. Use a larger one."
        )
    across, up = np.meshgrid(x, y)
    depth = np.interp(across, mesh.x, mesh.elevation) - up
    out = _between(table, values, value in _LOG, across, depth)
    # Outside of the measurements and above the ground, it is empty.
    corners = np.vstack(
        [
            [[side.min(), 0], [side.max(), 0]],
            np.column_stack([side, deep]),
        ]
    )
    hull = ConvexHull(corners)
    inside = np.ones(across.shape, dtype=bool)
    for a, b, c in hull.equations:
        inside &= a * across + b * depth + c <= 1e-9 * step
    out[~inside | (depth < -1e-9)] = np.nan
    return MapGrid(x, y, out, name=value)


def _between(
    table: pd.DataFrame,
    values: NDArray,
    log: bool,
    x: NDArray,
    depth: NDArray,
) -> NDArray:
    """Return values between the middles of the blocks."""
    place = table[["x", "depth"]].to_numpy(float)
    good = np.isfinite(values)
    place, values = place[good], values[good]
    # The columns are wider than the rows are high near the surface.
    near = cKDTree(place).query(place, k=2)[0][:, 1]
    scale = np.array([1.0, 3.0]) / np.median(near)
    shown = np.log(values) if log else values
    wanted = np.column_stack([x.ravel(), depth.ravel()]) * scale
    out = LinearNDInterpolator(place * scale, shown)(wanted)
    empty = np.isnan(out)
    if empty.any():
        nearest = NearestNDInterpolator(place * scale, shown)
        out[empty] = nearest(wanted[empty])
    out = np.exp(out) if log else out
    return out.reshape(x.shape)


def save_section(
    ert: ERT, path: PathLike, value: str, step: float | None
) -> Path:
    """Write a grid or a table. See ``ERT.save_section``."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".grd":
        return section_grid(ert, value, step).save(
            path, format="surfer"
        )
    table = section_table(ert)
    if suffix == ".csv":
        table.to_csv(path, index=False, float_format="%.8g")
    elif suffix in (".xyz", ".dat", ".txt"):
        table.to_csv(path, index=False, sep=" ", float_format="%.8g")
    elif suffix == ".xlsx":
        table.to_excel(path, index=False)
    else:
        raise ValidationError(
            f"WATex cannot write a section as {path.suffix!r}. Use "
            ".grd for a grid of Surfer, or .xyz, .csv or .xlsx for a "
            "table."
        )
    return path
