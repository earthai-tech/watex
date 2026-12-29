"""Drawdown around a pumped interval, once it is steady."""

from __future__ import annotations

import numpy as np

from ..api.typing import NDArray
from ..mesh import Mesh2D
from ._section import SectionSolver

__all__ = ["FlowSolver"]


class FlowSolver(SectionSolver):
    """Drawdown at some points when water is pumped at others.

    Water flows as electrical current does: the hydraulic conductivity
    has the place of the electrical one, and the drawdown that of the
    voltage. So one solver serves both. The points are in the ground,
    and no water comes from above the water table.

    Parameters
    ----------
    mesh : Mesh2D
        Its top is the water table. The points must be on its nodes.
    place : ndarray of shape (n_points, 2)
        Position along the line and depth under the water table (m).
    pumped, observed : ndarray of int
        Points of each measurement.

    Attributes
    ----------
    factor : ndarray
        Drawdown for a flow of 1 m3/s in a uniform aquifer of 1 m/s
        (m). The drawdown is ``flow * factor * response(1 / k)``.
    """

    def __init__(
        self,
        mesh: Mesh2D,
        place: NDArray,
        pumped: NDArray,
        observed: NDArray,
    ) -> None:
        self.mesh = mesh
        self._pumped, self._observed = pumped, observed
        x, depth = place.T
        self._sources = np.abs(mesh.x[:, None] - x).argmin(axis=0)
        rows = np.abs(mesh.depth[:, None] - depth).argmin(axis=0)
        apart = x[pumped] - x[observed]
        direct = np.hypot(apart, depth[pumped] - depth[observed])
        # The water table is like a mirror: no water crosses it.
        mirror = np.hypot(apart, depth[pumped] + depth[observed])
        self._prepare(rows, near=direct.min(), far=mirror.max())
        self._uniform = self._combine(
            self._potentials(np.ones(mesh.n_cells))
        )
        self.factor = (1 / direct + 1 / mirror) / (4 * np.pi)

    def _combine(self, table: NDArray) -> NDArray:
        """Return the drawdown of each measurement."""
        return table[..., 0, self._observed, self._pumped]
