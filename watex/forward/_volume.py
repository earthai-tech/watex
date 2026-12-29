"""Electrical response of a volume, for lines side by side.

The ground changes in all directions. Finite elements with eight
corners give the potential.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import coo_array, csr_array
from threadpoolctl import threadpool_limits

from ..api.typing import NDArray
from ..mesh import Mesh3D
from ._dissect import GridMatrix

__all__ = ["VolumeSolver"]

# Corners of a cell: along, across and down.
_CORNERS = np.array(
    [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
)
# Where a cell is looked at, from -1 to 1. The usual points of Gauss,
# at 0.58, give voltages 5 to 12 percent too high two cells from an
# electrode. With these ones, the error is below 2 percent.
_POINTS = np.array([-0.7, 0.7])
# Cells whose derivatives are found together.
_TOGETHER = 4096
# Numbers in one table of the derivatives.
_ROOM = 40_000_000
# With more electrodes than this in a group, the derivatives are found
# one block at a time, which is then faster.
_GATHER = 60
# With more pairs than this for one measurement, only the measured ones
# are looked at.
_SPARSE = 200
# Place of a node between its 27 neighbors.
_SELF = 13
# Conductivity of the film over dry ground, and of a metal casing,
# compared with that of the ground.
_AIR, _METAL = 1e-4, 1e4


class VolumeSolver:
    """Potentials between the electrodes of several lines.

    Parameters
    ----------
    mesh : Mesh3D
        The cells.
    place : ndarray of shape (n_electrodes, 2) or (n_electrodes, 3)
        Distances along and across the mesh, and depth under the
        ground (m).
    group : ndarray of int of shape (n_electrodes,)
        Electrodes that are measured together, such as a line.
    abmn : ndarray of int of shape (n_data, 4)
        Electrodes of each measurement, -1 for one that is far away.
        They must be in the same group.
    water : float, optional
        Resistivity of the water over the ground (ohm.m).
    casings : ndarray, optional
        Length of the metal casing that is a part of each electrode
        (m), 0 without one.

    Attributes
    ----------
    uniform : ndarray
        Resistance of each measurement over a uniform ground of
        1 ohm.m, with the hills.
    """

    def __init__(
        self,
        mesh: Mesh3D,
        place: NDArray,
        group: NDArray,
        abmn: NDArray,
        water: float | None = None,
        casings: NDArray | None = None,
    ) -> None:
        self.mesh = mesh
        if place.shape[1] == 2:
            place = np.column_stack([place, np.zeros(len(place))])
        self._abmn = np.where(abmn < 0, len(place), abmn)
        self._group, self._data = _sort(group, self._abmn)
        self._corners = _find_corners(mesh)
        long, wide, deep = (n + 1 for n in mesh.shape)
        self._grid = GridMatrix((long, wide, deep), self._corners)
        self._element = _stiffness(mesh.nodes[self._corners])
        if not mesh.closed:
            self._element += _leak(mesh, place[:, :2].mean(axis=0))
        self._put = _spread(mesh, place)
        self._pipes = np.empty((0, 3))
        if casings is not None and np.any(casings):
            self._put, self._pipes = _add_casings(
                mesh, place, casings, self._put
            )
        self._water = 1.0
        self.uniform = self.measure(np.ones(mesh.n_cells))
        self._water = 1.0 if water is None else float(water)

    def _conduct(self, resistivity: NDArray) -> NDArray:
        """Return the conductivity of all the cells."""
        mesh = self.mesh
        if not mesh.n_over:
            return 1 / resistivity
        out = np.empty(np.prod(mesh.shape))
        out[:] = _AIR / resistivity.max()
        out[mesh.wet] = 1 / self._water
        out[mesh.under] = 1 / resistivity
        return out

    def measure(self, resistivity: NDArray) -> NDArray:
        """Return the resistance of each measurement (ohm)."""
        field = self._solve(self._conduct(resistivity))
        return self._combine(self._put.T @ field)

    def sensitivity(
        self, resistivity: NDArray, blocks: NDArray, count: int
    ) -> tuple[NDArray, NDArray]:
        """Return the resistances and their derivatives.

        Parameters
        ----------
        resistivity : ndarray of shape (n_cells,)
        blocks : ndarray of int of shape (n_cells,)
            Block of each cell.
        count : int
            Number of blocks.

        Returns
        -------
        resistance : ndarray of shape (n_data,)
        derivatives : ndarray of float32 of shape (n_data, count)
            Change of the logarithm of the resistance for a change of
            the logarithm of the resistivity of each block.
        """
        current = self._conduct(resistivity)
        field = self._solve(current)
        voltage = self._combine(self._put.T @ field)
        out = np.zeros((len(self._abmn), count), dtype=np.float32)
        order = np.argsort(blocks, kind="stable")
        blocks, order = blocks[order], self.mesh.under[order]
        element = self._element * current[:, None, None]
        element = element.astype(np.float32)
        alone = len(self._group) == 1
        for some, rows, where in self._groups():
            many = len(some) > _GATHER
            change = self._each if many else self._pairs
            near = field if alone else field[:, some]
            found = change(near, element, order, blocks, where)
            found /= voltage[rows, None].astype(np.float32)
            if alone and found.shape == out.shape:
                out = found
            else:
                out[rows] = found
        return voltage, out

    def _pairs(
        self,
        near: NDArray,
        element: NDArray,
        order: NDArray,
        blocks: NDArray,
        where: NDArray,
    ) -> NDArray:
        """Return the derivatives, from all pairs of electrodes."""
        size = near.shape[1]
        a, b, m, n = where.T
        found = self._empty(len(where), blocks)
        step = max(min(_TOGETHER, _ROOM * 8 // (size + 1) ** 2), 64)
        for start in range(0, len(order), step):
            cells = order[start : start + step]
            local = near[self._corners[cells]]
            push = element[cells] @ local
            # The cells of a block follow each other.
            block, first = np.unique(
                blocks[start : start + step], return_index=True
            )
            last = np.append(first[1:], len(cells))
            pairs = np.zeros(
                (len(block), size + 1, size + 1), np.float32
            )
            for i, (one, two) in enumerate(
                zip(first, last, strict=True)
            ):
                pairs[i, :-1, :-1] = local[one:two].reshape(
                    -1, size
                ).T @ push[one:two].reshape(-1, size)
            # With the blocks last, each row is copied at once.
            pairs = pairs.transpose(1, 2, 0).copy()
            change = pairs[m, a]
            change -= pairs[n, a]
            change += pairs[n, b]
            change -= pairs[m, b]
            found[:, block[0] : block[-1] + 1][
                :, block - block[0]
            ] += change
        return found

    def _each(
        self,
        near: NDArray,
        element: NDArray,
        order: NDArray,
        blocks: NDArray,
        where: NDArray,
    ) -> NDArray:
        """Return the derivatives, for one block at a time.

        Faster when there are many electrodes, as in a large grid.
        """
        size = near.shape[1]
        rows = np.arange(len(where))
        found = self._empty(len(where), blocks)
        block, first = np.unique(blocks, return_index=True)
        last = np.append(first[1:], len(blocks))
        a, b, m, n = where.T
        # Places of the four pairs in a table of all of them.
        places = [i * (size + 1) + j for i in (m, n) for j in (a, b)]
        few = size**2 > _SPARSE * len(where)
        total = len(self.mesh.nodes)

        def work(some: NDArray) -> None:
            """Fill the columns of some blocks."""
            one, two = first[some[0]], last[some[-1]]
            cells = order[one:two]
            # Each block, with every one of its nodes once.
            own = np.repeat(np.arange(len(some)), (last - first)[some])
            corners = self._corners[cells]
            node, at = np.unique(
                own[:, None] * total + corners, return_inverse=True
            )
            at = at.reshape(-1, 8)
            link = coo_array(
                (
                    element[cells].ravel(),
                    (
                        np.repeat(at, 8, axis=1).ravel(),
                        np.tile(at, (1, 8)).ravel(),
                    ),
                ),
                shape=(len(node), len(node)),
            ).tocsr()
            seen = np.zeros((len(node), size + 1), np.float32)
            seen[:, :-1] = near[node % total]
            push = link @ seen
            start = np.searchsorted(
                node, np.arange(len(some) + 1) * total
            )
            out = np.empty((len(some), len(where)), np.float32)
            for k in range(len(some)):
                part = slice(start[k], start[k + 1])
                left, right = seen[part], push[part]
                if few:
                    out[k] = np.einsum(
                        "ij,ij->j",
                        left[:, m] - left[:, n],
                        right[:, a] - right[:, b],
                    )
                    continue
                pairs = (left.T @ right).ravel()
                ma, mb, na, nb = (pairs[i] for i in places)
                out[k] = ma - mb - na + nb
            found[np.ix_(rows, block[some])] = out.T

        step = max(min(_TOGETHER, _ROOM // (64 * size)), 32)
        parts = np.searchsorted(
            last, np.arange(step, len(order) + step, step)
        )
        parts = np.split(np.arange(len(block)), np.unique(parts))
        threads = _find_threads()
        with (
            threadpool_limits(1),
            ThreadPoolExecutor(threads) as pool,
        ):
            list(pool.map(work, [p for p in parts if len(p)]))
        return found

    @staticmethod
    def _empty(count: int, blocks: NDArray) -> NDArray:
        return np.zeros((count, blocks[-1] + 1), dtype=np.float32)

    def _groups(self) -> Iterator[tuple[NDArray, NDArray, NDArray]]:
        """Yield electrodes, measurements and their own numbers."""
        for some, rows in zip(self._group, self._data, strict=True):
            own = np.full(self._put.shape[1] + 1, len(some))
            own[some] = np.arange(len(some))
            yield some, rows, own[self._abmn[rows]]

    def _combine(self, table: NDArray) -> NDArray:
        table = np.pad(table, (0, 1))
        a, b, m, n = self._abmn.T
        return table[m, a] - table[n, a] - table[m, b] + table[n, b]

    def _solve(self, conductivity: NDArray) -> NDArray:
        """Return the potential of each electrode at all the nodes."""
        matrix = self._grid.add(
            self._element * conductivity[:, None, None]
        )
        if len(self._pipes):
            one, two = self._pipes[:, :2].astype(int).T
            # As metal, but not so much that the precision is lost.
            flow = _METAL * conductivity.max() * self._pipes[:, 2]
            np.add.at(matrix, (one, _SELF), flow)
            np.add.at(matrix, (two, _SELF), flow)
            np.add.at(matrix, (one, _SELF + 1), -flow)
            np.add.at(matrix, (two, _SELF - 1), -flow)
        if self.mesh.closed:
            # Give the voltages a zero. A current that comes back by
            # the other electrode does not go there.
            matrix[-1, _SELF] *= 2
        factor = self._grid.factor(matrix, _find_threads())
        return factor.solve(self._put)


def _sort(
    group: NDArray, abmn: NDArray
) -> tuple[list[NDArray], list[NDArray]]:
    names = np.unique(group)
    first = np.append(group, np.int64(-1))[abmn].max(axis=1)
    return (
        [np.flatnonzero(group == n) for n in names],
        [np.flatnonzero(first == n) for n in names],
    )


def _stiffness(corner: NDArray) -> NDArray:
    """Return the matrix of each cell, for corners (n, 8, 3)."""
    sign = 2 * _CORNERS - 1
    out = np.zeros((len(corner), 8, 8))
    for u in _POINTS:
        for v in _POINTS:
            for w in _POINTS:
                part = 1 + sign * np.array([u, v, w])
                slope = np.stack(
                    [
                        sign[:, 0] * part[:, 1] * part[:, 2],
                        sign[:, 1] * part[:, 0] * part[:, 2],
                        sign[:, 2] * part[:, 0] * part[:, 1],
                    ]
                )
                slope /= 8
                frame = slope @ corner
                true = np.linalg.solve(
                    frame, np.broadcast_to(slope, (len(corner), 3, 8))
                )
                volume = np.abs(np.linalg.det(frame))
                out += (true.transpose(0, 2, 1) @ true) * volume[
                    :, None, None
                ]
    return out


def _leak(mesh: Mesh3D, middle: NDArray) -> NDArray:
    """Return what goes out of the buried sides of the mesh.

    Far away, a potential fades like 1 / distance.
    """
    out = np.zeros((np.prod(mesh.shape), 8, 8))
    cells = np.arange(len(out)).reshape(mesh.shape)
    node = mesh.nodes[_find_corners(mesh)]
    top = np.append(middle, mesh.elevation.mean())
    for axis, end in ((0, 0), (0, -1), (1, 0), (1, -1), (2, -1)):
        some = np.take(cells, end, axis=axis).ravel()
        pair = np.flatnonzero(_CORNERS[:, axis] == (end != 0))
        face = node[some][:, pair]
        one, two = face[:, 3] - face[:, 0], face[:, 2] - face[:, 1]
        normal = np.cross(one, two) / 2
        away = face.mean(axis=1) - top
        # cosine * area / distance
        flow = np.abs((normal * away).sum(axis=1)) / (away**2).sum(
            axis=1
        )
        out[np.ix_(some, pair, pair)] += flow[:, None, None] * _FACE
    return out


# Products of the four corners of a face, over the face.
_FACE = np.kron([[2, 1], [1, 2]], [[2, 1], [1, 2]]) / 36


def _find_corners(mesh: Mesh3D) -> NDArray:
    _, wide, deep = mesh.shape
    first = np.stack(
        np.meshgrid(*map(np.arange, mesh.shape), indexing="ij"),
        axis=-1,
    ).reshape(-1, 1, 3)
    i, j, k = np.moveaxis(first + _CORNERS, -1, 0)
    return (i * (wide + 1) + j) * (deep + 1) + k


def _find_threads() -> int:
    """Return how many threads to use, as for the linear algebra."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name, "").isdigit():
            return max(int(os.environ[name]), 1)
    return min(os.cpu_count() or 1, 8)


def _spread(mesh: Mesh3D, place: NDArray) -> csr_array:
    """Share each electrode between the eight nodes around it."""
    index, part = [], []
    for axis, values in zip(
        (mesh.along, mesh.across, mesh.depth), place.T, strict=True
    ):
        i = np.clip(
            np.searchsorted(axis, values) - 1, 0, len(axis) - 2
        )
        index.append(i)
        part.append((values - axis[i]) / (axis[i + 1] - axis[i]))
    rows, values = [], []
    wide, deep = len(mesh.across), mesh.shape[2] + 1
    for corner in _CORNERS:
        i, j, k = (n + c for n, c in zip(index, corner, strict=True))
        rows.append((i * wide + j) * deep + k + mesh.n_over)
        share = [
            p if c else 1 - p
            for p, c in zip(part, corner, strict=True)
        ]
        values.append(np.prod(share, axis=0))
    count = len(place)
    out = coo_array(
        (
            np.concatenate(values),
            (np.concatenate(rows), np.tile(np.arange(count), 8)),
        ),
        shape=(len(mesh.nodes), count),
    ).tocsr()
    out.eliminate_zeros()
    return out


def _add_casings(
    mesh: Mesh3D, place: NDArray, casings: NDArray, put: csr_array
) -> tuple[csr_array, NDArray]:
    """Return the electrodes with casings, and pieces of metal.

    A casing stands on the nearest column of nodes. Each piece has
    its two nodes, and how well a section as wide as the cells would
    conduct over its height.
    """
    wide, deep = len(mesh.across), mesh.shape[2] + 1
    put, pipes = put.tolil(), []
    for i in np.flatnonzero(casings):
        u, v = (
            int(np.argmin(np.abs(axis - value)))
            for axis, value in zip(
                (mesh.along, mesh.across), place[i], strict=False
            )
        )
        top, bottom = (
            int(np.argmin(np.abs(mesh.depth - d)))
            for d in (place[i, 2], place[i, 2] + casings[i])
        )
        bottom = max(bottom, top + 1)
        first = (u * wide + v) * deep + mesh.n_over
        put[:, [i]] = 0
        put[first + top, i] = 1
        size = np.diff(mesh.along)[min(u, len(mesh.along) - 2)]
        for k in range(top, bottom):
            high = mesh.depth[k + 1] - mesh.depth[k]
            pipes.append((first + k, first + k + 1, size**2 / high))
    return put.tocsr(), np.array(pipes)
