"""Electrical response of a volume, for lines side by side.

The ground changes in all directions. Finite elements with eight
corners give the potential. The mesh is long in one direction, so its
nodes are solved one plane after the other.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy.sparse import coo_array, csr_array

from ..api.typing import NDArray
from ..mesh import Mesh3D

__all__ = ["VolumeSolver"]

# Corners of a cell: along, across and down.
_CORNERS = np.array(
    [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
)
_GAUSS = np.array([-1, 1]) / np.sqrt(3)
# Cells whose derivatives are found together.
_TOGETHER = 4096
# Smaller than anything that a voltmeter could see.
_NOTHING = 1e-20


class VolumeSolver:
    """Potentials between the electrodes of several lines.

    Parameters
    ----------
    mesh : Mesh3D
        The cells.
    place : ndarray of shape (n_electrodes, 2)
        Distances along and across the mesh (m).
    group : ndarray of int of shape (n_electrodes,)
        Electrodes that are measured together, such as a line.
    abmn : ndarray of int of shape (n_data, 4)
        Electrodes of each measurement, -1 for one that is far away.
        They must be in the same group.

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
    ) -> None:
        self.mesh = mesh
        self._abmn = np.where(abmn < 0, len(place), abmn)
        self._group, self._data = _sort(group, self._abmn)
        _, wide, deep = mesh.shape
        self._size = (wide + 1) * (deep + 1)
        self._corners = _find_corners(mesh)
        self._element = _stiffness(mesh.nodes[self._corners])
        self._element += _leak(mesh, place.mean(axis=0))
        self._put = _spread(mesh, place)
        self.uniform = self.measure(np.ones(mesh.n_cells))

    def measure(self, resistivity: NDArray) -> NDArray:
        """Return the resistance of each measurement (ohm)."""
        field = self._solve(1 / resistivity)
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
        current = 1 / resistivity
        field = self._solve(current)
        voltage = self._combine(self._put.T @ field)
        out = np.zeros((len(self._abmn), count), dtype=np.float32)
        order = np.argsort(blocks, kind="stable")
        element = self._element * current[:, None, None]
        element = element.astype(np.float32)
        for some, rows, where in self._groups():
            near = field[:, some]
            size = len(some)
            a, b, m, n = where.T
            found = np.zeros((len(rows), count), dtype=np.float32)
            for start in range(0, len(order), _TOGETHER):
                cells = order[start : start + _TOGETHER]
                local = near[self._corners[cells]]
                push = element[cells] @ local
                # The cells of a block follow each other.
                block, first = np.unique(
                    blocks[cells], return_index=True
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
            out[rows] = found / voltage[rows, None]
        return voltage, out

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

    def _planes(
        self, conductivity: NDArray
    ) -> tuple[list[NDArray], list[csr_array]]:
        """Return the matrix of each plane, and those between them."""
        long, size = self.mesh.shape[0], self._size
        element = self._element * conductivity[:, None, None]
        element = element.reshape(long, -1, 8, 8)
        corners = self._corners.reshape(long, -1, 8)[0]
        near, far = corners[:, :4], corners[:, 4:] - size
        row = np.repeat(near, 4, axis=1).ravel()
        column = np.tile(near, (1, 4)).ravel()
        same = row * size + column
        across = (
            np.repeat(far, 4, axis=1).ravel(),
            np.tile(near, (1, 4)).ravel(),
        )
        own, links = [], []
        for i in range(long + 1):
            values = np.zeros(len(same))
            if i < long:
                values += element[i][:, :4, :4].ravel()
            if i:
                values += element[i - 1][:, 4:, 4:].ravel()
            matrix = np.bincount(same, values, size * size)
            own.append(matrix.reshape(size, size))
            if i < long:
                part = element[i][:, 4:, :4].ravel()
                links.append(
                    coo_array(
                        (part, across), shape=(size, size)
                    ).tocsr()
                )
        return own, links

    def _solve(self, conductivity: NDArray) -> NDArray:
        """Return the potential of each electrode at all the nodes."""
        own, links = self._planes(conductivity)
        size, count = self._size, self._put.shape[1]
        push = self._put.toarray().astype(np.float32)
        push = push.reshape(len(own), size, count)
        inverse = []
        for i, matrix in enumerate(own):
            if i:
                # A symmetric product, with a sparse matrix.
                link = links[i - 1]
                pull = link @ inverse[-1]
                matrix -= (link @ pull.T).T
                push[i] -= pull.astype(np.float32) @ push[i - 1]
                # Numbers close to zero are very slow to multiply.
                push[i][np.abs(push[i]) < _NOTHING] = 0
                # The exact one is not needed any more.
                inverse[-1] = inverse[-1].astype(np.float32)
            inverse.append(_invert(matrix))
        inverse[-1] = inverse[-1].astype(np.float32)
        field = push
        field[-1] = inverse[-1] @ push[-1]
        for i in range(len(own) - 2, -1, -1):
            link = links[i].T.astype(np.float32)
            field[i] = inverse[i] @ (push[i] - link @ field[i + 1])
            inverse[i] = None
        return field.reshape(-1, count)


def _invert(matrix: NDArray) -> NDArray:
    """Return the inverse of a symmetric matrix."""
    out = np.linalg.inv(matrix)
    return (out + out.T) / 2


def _sort(
    group: NDArray, abmn: NDArray
) -> tuple[list[NDArray], list[NDArray]]:
    names = np.unique(group)
    first = np.append(group, -1)[abmn].max(axis=1)
    return (
        [np.flatnonzero(group == n) for n in names],
        [np.flatnonzero(first == n) for n in names],
    )


def _stiffness(corner: NDArray) -> NDArray:
    """Return the matrix of each cell, for corners (n, 8, 3)."""
    sign = 2 * _CORNERS - 1
    out = np.zeros((len(corner), 8, 8))
    for u in _GAUSS:
        for v in _GAUSS:
            for w in _GAUSS:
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
    out = np.zeros((mesh.n_cells, 8, 8))
    cells = np.arange(mesh.n_cells).reshape(mesh.shape)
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


def _spread(mesh: Mesh3D, place: NDArray) -> csr_array:
    """Share each electrode between the four nodes around it."""
    index, part = [], []
    for axis, values in zip(
        (mesh.along, mesh.across), place.T, strict=True
    ):
        i = np.clip(
            np.searchsorted(axis, values) - 1, 0, len(axis) - 2
        )
        index.append(i)
        part.append((values - axis[i]) / (axis[i + 1] - axis[i]))
    rows, values = [], []
    wide, deep = len(mesh.across), len(mesh.depth)
    for i in (0, 1):
        for j in (0, 1):
            rows.append(((index[0] + i) * wide + index[1] + j) * deep)
            one = part[0] if i else 1 - part[0]
            two = part[1] if j else 1 - part[1]
            values.append(one * two)
    count = len(place)
    out = coo_array(
        (
            np.concatenate(values),
            (np.concatenate(rows), np.tile(np.arange(count), 4)),
        ),
        shape=(len(mesh.nodes), count),
    ).tocsr()
    out.eliminate_zeros()
    return out
