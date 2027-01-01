"""First arrivals of a wave in a section, with the rays."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.sparse import coo_array, csr_array
from scipy.sparse.csgraph import dijkstra

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..mesh import Mesh2D

#: Nodes inside each side of a cell. More is more precise and slower.
_NODES = 4
_NEAR = 1e-6


class RaySolver:
    """First arrivals between places of a mesh.

    The wave takes the quickest way over a network of nodes on the
    sides of the cells (Moser, 1991). The time is never too short, and
    with four nodes it is about 0.3 % too long.

    Parameters
    ----------
    mesh : Mesh2D
        The cells, under the topography.
    places : ndarray of shape (n_places, 2)
        ``x`` and depth under the ground of the shots and geophones
        (m).
    pairs : ndarray of int of shape (n_data, 2)
        Shot and geophone of each measurement, as rows of ``places``.
    nodes : int, default=4
        Nodes inside each side of a cell.
    """

    def __init__(
        self,
        mesh: Mesh2D,
        places: NDArray,
        pairs: NDArray,
        nodes: int = _NODES,
    ) -> None:
        self.mesh, self.nodes = mesh, nodes
        self._make_network()
        self._place(np.asarray(places, dtype=float))
        self._order()
        pairs = self._where[np.asarray(pairs, dtype=int)]
        # A way is as long in both directions, so the side with the
        # fewest places is the shot.
        if len(np.unique(pairs[:, 1])) < len(np.unique(pairs[:, 0])):
            pairs = pairs[:, ::-1]
        self._pairs = pairs
        self._shots, self._of = np.unique(
            pairs[:, 0], return_inverse=True
        )

    def _make_network(self) -> None:
        """Put nodes on the sides of the cells, and join them."""
        mesh, inner = self.mesh, self.nodes
        rows, columns = mesh.shape
        part = np.arange(1, inner + 1) / (inner + 1)
        corner = np.arange((rows + 1) * (columns + 1)).reshape(
            rows + 1, columns + 1
        )
        flat = corner.size + np.arange(
            (rows + 1) * columns * inner
        ).reshape(rows + 1, columns, inner)
        up = (
            corner.size
            + flat.size
            + np.arange(rows * (columns + 1) * inner).reshape(
                rows, columns + 1, inner
            )
        )
        x, row = np.meshgrid(mesh.x, mesh.depth)
        between = mesh.x[:-1, None] + np.diff(mesh.x)[:, None] * part
        below = (
            mesh.depth[:-1, None] + np.diff(mesh.depth)[:, None] * part
        )
        place = [
            np.concatenate(
                [
                    x.ravel(),
                    np.tile(between.ravel(), rows + 1),
                    np.broadcast_to(
                        mesh.x[:, None], (rows, columns + 1, inner)
                    ).ravel(),
                ]
            ),
            np.concatenate(
                [
                    row.ravel(),
                    np.repeat(mesh.depth, columns * inner),
                    np.broadcast_to(
                        below[:, None], (rows, columns + 1, inner)
                    ).ravel(),
                ]
            ),
        ]
        self._x, self._row = place
        # The four sides of a cell, each from one corner to another.
        sides = [
            np.dstack([corner[:-1, :-1], flat[:-1], corner[:-1, 1:]]),
            np.dstack([corner[1:, :-1], flat[1:], corner[1:, 1:]]),
            np.dstack([corner[:-1, :-1], up[:, :-1], corner[1:, :-1]]),
            np.dstack([corner[:-1, 1:], up[:, 1:], corner[1:, 1:]]),
        ]
        sides = [s.reshape(mesh.n_cells, inner + 2) for s in sides]
        cell = np.arange(mesh.n_cells)
        start, end, where = [], [], []
        for one, two in combinations(range(4), 2):
            for i in range(inner + 2):
                for j in range(inner + 2):
                    a, b = sides[one][:, i], sides[two][:, j]
                    # Two corners of the same side come from it.
                    if i in (0, inner + 1) and j in (0, inner + 1):
                        continue
                    start.append(a)
                    end.append(b)
                    where.append(cell)
        # The two diagonals.
        for a, b in (
            (corner[:-1, :-1], corner[1:, 1:]),
            (corner[:-1, 1:], corner[1:, :-1]),
        ):
            start.append(a.ravel())
            end.append(b.ravel())
            where.append(cell)
        for side in sides:
            for i in range(inner + 1):
                start.append(side[:, i])
                end.append(side[:, i + 1])
                where.append(cell)
        self._sides = np.hstack(sides)
        self._links = [start, end, where]

    def _place(self, places: NDArray) -> None:
        """Join the shots and the geophones to the network."""
        mesh = self.mesh
        x, depth = places.T
        if (
            (x < mesh.x[0] - _NEAR)
            | (x > mesh.x[-1] + _NEAR)
            | (depth < -_NEAR)
        ).any():
            raise ValidationError(
                "Some shots or geophones are out of the mesh."
            )
        ground = np.interp(x, mesh.x, mesh.elevation)
        # Rows of the mesh, which can differ from the true depth.
        row = depth.copy()
        if mesh.deep is not None and depth.any():
            levels = np.array([mesh.height(x, d) for d in mesh.depth])
            row = np.array(
                [
                    np.interp(d, g - levels[:, i], mesh.depth)
                    for i, (d, g) in enumerate(
                        zip(depth, ground, strict=True)
                    )
                ]
            )
        across = np.clip(
            np.searchsorted(mesh.x, x, "right") - 1,
            0,
            mesh.shape[1] - 1,
        )
        down = np.clip(
            np.searchsorted(mesh.depth, row, "right") - 1,
            0,
            mesh.shape[0] - 1,
        )
        cells = down * mesh.shape[1] + across
        self._where = np.zeros(len(x), dtype=int)
        start, end, where = self._links
        for i, cell in enumerate(cells):
            around = np.unique(self._sides[cell])
            away = np.hypot(
                self._x[around] - x[i], self._row[around] - row[i]
            )
            if away.min() < _NEAR:
                self._where[i] = around[away.argmin()]
                continue
            self._where[i] = new = len(self._x)
            self._x = np.append(self._x, x[i])
            self._row = np.append(self._row, row[i])
            start.append(np.full(len(around), new))
            end.append(around)
            where.append(np.full(len(around), cell))

    def _order(self) -> None:
        """Sort the links once: only their times change."""
        start, end, where = map(np.concatenate, self._links)
        height = self.mesh.height(self._x, self._row)
        self.places = np.column_stack([self._x, height])
        low, high = np.minimum(start, end), np.maximum(start, end)
        size = len(self._x)
        key, first, turn = np.unique(
            low.astype(np.int64) * size + high,
            return_index=True,
            return_inverse=True,
        )
        # A side between two cells belongs to both.
        last = np.zeros(len(key), dtype=int)
        last[turn] = np.arange(len(turn))
        self._cells = np.column_stack([where[first], where[last]])
        low, high = low[first], high[first]
        self._long = np.hypot(
            *(self.places[low] - self.places[high]).T
        )
        number = np.arange(1, len(key) + 1)
        both = csr_array(
            (
                np.concatenate([number, number]),
                (
                    np.concatenate([low, high]),
                    np.concatenate([high, low]),
                ),
            ),
            shape=(size, size),
        )
        both.sort_indices()
        # Older versions of SciPy need this type in the search.
        both.indices = both.indices.astype(np.int32)
        both.indptr = both.indptr.astype(np.int32)
        self._graph = both
        self._of_link = both.data - 1
        rows = np.repeat(np.arange(size), np.diff(both.indptr))
        self._keys = rows.astype(np.int64) * size + both.indices

    def _run(
        self, velocity: NDArray, *, rays: bool
    ) -> tuple[NDArray, NDArray | None, NDArray]:
        slow = 1 / np.asarray(velocity, dtype=float)
        both = slow[self._cells]
        quick = both.argmin(axis=1)
        pick = np.arange(len(quick))
        cost = self._long * both[pick, quick]
        graph = csr_array(
            (
                cost[self._of_link],
                self._graph.indices,
                self._graph.indptr,
            ),
            shape=self._graph.shape,
        )
        found = dijkstra(
            graph, indices=self._shots, return_predecessors=rays
        )
        times, before = found if rays else (found, None)
        return times, before, self._cells[pick, quick]

    def times(self, velocity: NDArray) -> NDArray:
        """Return the first arrival of each measurement (s).

        Parameters
        ----------
        velocity : ndarray of shape (n_cells,)
            Velocity of the wave in each cell (m/s).
        """
        times, _, _ = self._run(velocity, rays=False)
        return times[self._of, self._pairs[:, 1]]

    def paths(self, velocity: NDArray) -> tuple[NDArray, csr_array]:
        """Return the first arrivals and the length in each cell.

        Returns
        -------
        times : ndarray of shape (n_data,)
        lengths : csr_array of shape (n_data, n_cells)
            Way of each ray in each cell (m).
        """
        times, before, cells = self._run(velocity, rays=True)
        data = np.arange(len(self._pairs))
        now = self._pairs[:, 1].copy()
        row, cell, long = [], [], []
        size = len(self._x)
        while len(data):
            back = before[self._of[data], now].astype(np.int64)
            going = back >= 0
            data, now, back = data[going], now[going], back[going]
            link = self._of_link[
                np.searchsorted(self._keys, back * size + now)
            ]
            row.append(data)
            cell.append(cells[link])
            long.append(self._long[link])
            now = back
        lengths = coo_array(
            (
                np.concatenate(long),
                (np.concatenate(row), np.concatenate(cell)),
            ),
            shape=(len(self._pairs), self.mesh.n_cells),
        ).tocsr()
        return times[self._of, self._pairs[:, 1]], lengths
