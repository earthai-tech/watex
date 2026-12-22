"""Potential of natural currents in a section."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.linalg import splu

from ..api.typing import ArrayLike, NDArray
from ..exceptions import ValidationError
from ..mesh import Mesh2D
from ._section import _elements

__all__ = ["source_response"]


def source_response(
    mesh: Mesh2D, resistivity: ArrayLike, stations: ArrayLike
) -> NDArray[np.float64]:
    """Return the potential on the ground of a current in each cell.

    The current is the same all across the line, as where water flows
    along a contact or under a river bank. The potential is zero far
    from the line.

    Parameters
    ----------
    mesh : Mesh2D
        The section.
    resistivity : float or array-like
        Resistivity of each cell (ohm.m).
    stations : array-like
        Positions on the line where the potential is measured (m).

    Returns
    -------
    ndarray of shape (n_stations, n_cells)
        Potential (mV) for a current of 1 mA in each metre across the
        line.
    """
    rho = np.broadcast_to(
        np.asarray(resistivity, dtype=float), (mesh.n_cells,)
    )
    if not (np.isfinite(rho).all() and (rho > 0).all()):
        raise ValidationError("`resistivity` must be more than 0.")
    place = np.asarray(stations, dtype=float)
    if place.min() < mesh.x[0] or place.max() > mesh.x[-1]:
        raise ValidationError("Some stations are outside of the mesh.")
    rows, columns = mesh.shape
    first = np.arange(rows)[:, None] * (columns + 1)
    corner = (first + np.arange(columns)).ravel()
    corners = corner[:, None] + np.array(
        [0, 1, columns + 1, columns + 2]
    )
    stiff = _elements(mesh.nodes[corners])[0] / rho[:, None, None]
    count = (rows + 1) * (columns + 1)
    matrix = coo_array(
        (
            stiff.ravel(),
            (
                np.repeat(corners, 4, axis=1).ravel(),
                np.tile(corners, (1, 4)).ravel(),
            ),
        ),
        shape=(count, count),
    ).tocsc()
    across = np.tile(np.arange(columns + 1), rows + 1)
    down = np.repeat(np.arange(rows + 1), columns + 1)
    free = np.flatnonzero(
        (across > 0) & (across < columns) & (down < rows)
    )
    # A current at a station gives the same potential in a cell as a
    # current in the cell gives at the station.
    right = np.clip(np.searchsorted(mesh.x, place), 1, columns)
    part = (place - mesh.x[right - 1]) / (
        mesh.x[right] - mesh.x[right - 1]
    )
    push = np.zeros((count, len(place)))
    each = np.arange(len(place))
    push[right - 1, each] = 1 - part
    push[right, each] = part
    field = np.zeros_like(push)
    field[free] = splu(matrix[free][:, free]).solve(push[free])
    return field[corners].mean(axis=1).T
