"""Exact solution of the equations of a grid, cut in smaller parts.

A line of columns cuts the grid in two halves that do not touch each
other. Each half is cut again, until the parts are small. The parts
are solved first, then the lines between them. Most of the zeros of
the matrix stay zeros, so it is much faster than one plane of the grid
after the other, and needs less memory.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.linalg import lapack
from scipy.sparse import csr_array
from threadpoolctl import threadpool_limits

from ..api.typing import NDArray

__all__ = ["GridFactor", "GridMatrix"]

# A part with fewer unknowns than this is solved at once.
_SMALL = 400
# Columns that are solved at once by a thread.
_TOGETHER = 128
# Columns of the matrix that are solved at once.
_STEP = 96
# Neighbors of a node: along, across and down.
_NEAR = tuple(product((-1, 0, 1), repeat=3))


@dataclass(eq=False)
class _Part:
    """Columns that are solved together, and those around them."""

    own: NDArray
    around: NDArray
    parts: list[_Part] = field(default_factory=list)
    number: int = 0
    weight: int = 0


class GridMatrix:
    """A symmetric matrix between the nodes of a grid.

    Parameters
    ----------
    shape : (int, int, int)
        Nodes along, across and down. The numbers of the nodes grow
        down first, then across.
    corners : ndarray of int of shape (n_cells, 8)
        Nodes of each cell.
    """

    def __init__(
        self, shape: tuple[int, int, int], corners: NDArray
    ) -> None:
        self.shape = shape
        long, wide, deep = shape
        self.size = long * wide * deep
        place = np.stack(np.unravel_index(corners[:1], shape))[:, 0]
        # The same for all the cells: which neighbor is each corner.
        gap = place[:, None, :] - place[:, :, None] + 1
        near = np.ravel_multi_index(tuple(gap), (3, 3, 3))
        self._entry = (corners[:, :, None] * 27 + near).ravel()
        self._order: list[_Part] = []
        self._cut(0, long, 0, wide)

    def _cut(self, i: int, j: int, k: int, m: int) -> _Part:
        """Cut the columns from i to j and from k to m."""
        long, wide, deep = self.shape
        columns = np.arange(long * wide).reshape(long, wide)
        some = columns[i:j, k:m]
        ring = columns[
            max(i - 1, 0) : j + 1, max(k - 1, 0) : m + 1
        ].ravel()
        around = np.setdiff1d(ring, some, assume_unique=True)
        if some.size * deep <= _SMALL or max(some.shape) < 3:
            part = _Part(some.ravel(), around)
        elif some.shape[0] >= some.shape[1]:
            at = (i + j) // 2
            parts = [
                self._cut(i, at, k, m),
                self._cut(at + 1, j, k, m),
            ]
            part = _Part(columns[at, k:m], around, parts)
        else:
            at = (k + m) // 2
            parts = [
                self._cut(i, j, k, at),
                self._cut(i, j, at + 1, m),
            ]
            part = _Part(columns[i:j, at], around, parts)
        # The parts inside come before.
        part.number, part.weight = len(self._order), some.size
        self._order.append(part)
        return part

    def add(self, element: NDArray) -> NDArray:
        """Return the matrix, with 27 values for each node.

        Parameters
        ----------
        element : ndarray of shape (n_cells, 8, 8)
            Matrix of each cell.
        """
        out = np.bincount(
            self._entry, element.ravel(), minlength=27 * self.size
        )
        return out.reshape(self.size, 27)

    def factor(self, matrix: NDArray, threads: int = 1) -> GridFactor:
        """Prepare the solution.

        Parameters
        ----------
        matrix : ndarray
            From :meth:`add`.
        threads : int, default=1
            Parts to solve at the same time.
        """
        long, wide, deep = self.shape
        # The entries of each pair of columns are three diagonals.
        table = matrix.reshape(long * wide, deep, 9, 3)
        last: list[_Part] = []
        first = [self._order[-1]]
        # The parts under these ones do not touch each other.
        while len(first) < 2 * threads and threads > 1:
            wider = [p for p in first if p.parts]
            if not wider:
                break
            one = max(wider, key=lambda p: p.weight)
            first.remove(one)
            last.append(one)
            first += one.parts
        out: dict[int, tuple] = {}
        corners: dict[int, NDArray] = {}

        with threadpool_limits(1):
            if threads == 1:
                self._descend(first[0], table, corners, out)
            else:
                first.sort(key=lambda p: -p.weight)
                with ThreadPoolExecutor(threads) as pool:
                    jobs = [
                        pool.submit(
                            self._descend, part, table, corners, out
                        )
                        for part in first
                    ]
                    for job in jobs:
                        job.result()
        # The last ones are large: each one uses all the threads.
        with threadpool_limits(threads):
            for part in reversed(last):
                out[part.number] = self._eliminate(
                    part, table, corners
                )
        return GridFactor([out[i] for i in range(len(out))], threads)

    def _descend(
        self,
        part: _Part,
        table: NDArray,
        corners: dict[int, NDArray],
        out: dict[int, tuple],
    ) -> None:
        """Solve a part after those inside."""
        for inner in part.parts:
            self._descend(inner, table, corners, out)
        out[part.number] = self._eliminate(part, table, corners)

    def _eliminate(
        self, part: _Part, table: NDArray, corners: dict[int, NDArray]
    ) -> tuple[NDArray, NDArray, NDArray, list[NDArray]]:
        """Solve the columns of a part, and correct those around."""
        long, wide, deep = self.shape
        down = np.arange(deep)
        own, around = part.own, part.around
        both = np.append(own, around)
        order = np.argsort(both)
        size, rest = len(own) * deep, len(around) * deep

        def find(columns: NDArray) -> NDArray:
            """Return the places of columns here, or -1."""
            at = np.searchsorted(both, columns, sorter=order)
            at = order[np.minimum(at, len(both) - 1)]
            return np.where(both[at] == columns, at, -1)

        full = np.zeros((size + rest, size), order="F")
        i, j = np.divmod(own, wide)
        for near, (di, dj) in enumerate(product((-1, 0, 1), repeat=2)):
            u, v = i + di, j + dj
            good = (u >= 0) & (u < long) & (v >= 0) & (v < wide)
            here = np.flatnonzero(good)
            # The columns that are not here were solved before.
            other = find((u * wide + v)[good])
            here, other = here[other >= 0], other[other >= 0]
            values = table[own[here], :, near]
            for dk in (-1, 0, 1):
                rows = down[max(-dk, 0) : deep - max(dk, 0)]
                full[
                    other[:, None] * deep + rows + dk,
                    here[:, None] * deep + rows,
                ] = values[:, rows, dk + 1]
        after = []
        for inner in part.parts:
            some = corners.pop(inner.number)
            runs = _find_runs(find(inner.around), len(own), deep)
            mine = [r for r in runs if r[1].start < size]
            for here, there in mine:
                for rows, at in runs:
                    # A symmetric table, read in its fast direction.
                    full[at, there] += some[here, rows].T
            others = [r for r in runs if r[1].start >= size]
            after.append((some, others))
        small = _halve(full, size)
        if rest:
            link = full[size:]
            corner = link @ link.T
            np.negative(corner, out=corner)
            for some, runs in after:
                for here, there in runs:
                    into = corner[
                        there.start - size : there.stop - size
                    ]
                    piece = some[here]
                    for rows, at in runs:
                        into[:, at.start - size : at.stop - size] += (
                            piece[:, rows]
                        )
            corners[part.number] = corner
        nodes = (own[:, None] * deep + down).ravel()
        edge = (around[:, None] * deep + down).ravel()
        return nodes, edge, full, small


class GridFactor:
    """The parts of a matrix, ready to solve."""

    def __init__(self, parts: list[tuple], threads: int) -> None:
        self._parts, self._threads = parts, threads

    def solve(self, right: csr_array) -> NDArray[np.float32]:
        """Return the solution, a column for each of ``right``."""
        count = right.shape[1]
        out = np.empty(right.shape, dtype=np.float32)
        parts = max(-(-count // _TOGETHER), min(self._threads, count))
        parts = np.array_split(np.arange(count), parts)

        table = right.tocsc()

        def work(some: NDArray) -> None:
            out[:, some[0] : some[-1] + 1] = self._solve(
                table[:, some].toarray()
            )

        with (
            threadpool_limits(1),
            ThreadPoolExecutor(self._threads) as pool,
        ):
            list(pool.map(work, parts))
        return out

    def _solve(self, out: NDArray) -> NDArray:
        for nodes, edge, full, small in self._parts:
            some = out[nodes]
            if not some.any():
                continue
            size = len(nodes)
            for one, inverse in zip(_steps(size), small, strict=True):
                if one.start:
                    some[one] -= (
                        full[one, : one.start] @ some[: one.start]
                    )
                some[one] = inverse @ some[one]
            out[nodes] = some
            if len(edge):
                out[edge] -= full[size:] @ some
        for nodes, edge, full, small in reversed(self._parts):
            some, size = out[nodes], len(nodes)
            if len(edge):
                some -= full[size:].T @ out[edge]
            for one, inverse in zip(
                _steps(size)[::-1], small[::-1], strict=True
            ):
                if one.stop < size:
                    after = slice(one.stop, size)
                    some[one] -= full[after, one].T @ some[after]
                some[one] = inverse.T @ some[one]
            out[nodes] = some
        return out


def _find_runs(
    at: NDArray, count: int, deep: int
) -> list[tuple[slice, slice]]:
    """Return the columns that follow each other here and there.

    Adding pieces of a table is faster than adding its numbers one by
    one. The first ``count`` columns stay apart from the others.
    """
    cut = (np.diff(at) != 1) | ((at[:-1] < count) != (at[1:] < count))
    first = np.flatnonzero(np.append(True, cut))
    last = np.append(first[1:], len(at))
    return [
        (
            slice(i * deep, j * deep),
            slice(at[i] * deep, (at[i] + j - i) * deep),
        )
        for i, j in zip(first, last, strict=True)
    ]


def _steps(size: int) -> list[slice]:
    return [
        slice(i, min(i + _STEP, size)) for i in range(0, size, _STEP)
    ]


def _halve(full: NDArray, size: int) -> list[NDArray]:
    """Replace columns by those of the triangle of Cholesky.

    Made of products of matrices, which run in several threads, as
    the functions of LAPACK in SciPy do not. The inverses of the small
    triangles of the diagonal are returned.
    """
    out = []
    for one in _steps(size):
        here = full[one.start :, one]
        if one.start:
            before = full[one.start :, : one.start]
            here -= before @ before[: here.shape[1]].T
        wide = here.shape[1]
        half, failed = lapack.dpotrf(here[:wide], lower=1, clean=1)
        if failed:
            raise np.linalg.LinAlgError("The mesh is not valid.")
        inverse, _ = lapack.dtrtri(half, lower=1)
        here[:wide] = half
        here[wide:] = here[wide:] @ inverse.T
        out.append(inverse)
    return out
