"""Factor of a matrix that only ties neighbors."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import csr_array
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ..api.typing import NDArray

# Fewer rows in a part would spend the time in Python.
_ROWS = 64


class BandFactor:
    """Cholesky factor of a symmetric matrix with few values.

    A block has links with its neighbors only. Once the blocks are
    well ordered, the values are close to the diagonal, and the matrix
    is solved in small parts. The result is that of a full matrix.

    Parameters
    ----------
    matrix : sparse array of shape (n, n)
        Positive definite.
    """

    def __init__(self, matrix: csr_array) -> None:
        # SciPy takes no index of 64 bits here.
        order = reverse_cuthill_mckee(
            csr_array(matrix), symmetric_mode=True
        )
        near = csr_array(matrix)[order][:, order].tocoo()
        width = int(np.abs(near.row - near.col).max(initial=0))
        near = near.tocsr()
        size = near.shape[0]
        # Each part then has links with the part before it only.
        steps = [*range(0, size, max(width, _ROWS)), size]
        self.order = order
        self.parts = [
            slice(a, b)
            for a, b in zip(steps[:-1], steps[1:], strict=True)
        ]
        self.own: list[NDArray] = []
        self.links: list[NDArray] = []
        for k, here in enumerate(self.parts):
            own = near[here][:, here].toarray()
            if k:
                link = near[here][:, self.parts[k - 1]].toarray()
                link = solve_triangular(
                    self.own[-1], link.T, lower=True
                ).T
                own -= link @ link.T
                self.links.append(link)
            self.own.append(cholesky(own, lower=True))

    def solve_lower(self, values: NDArray) -> NDArray:
        """Solve with the factor, for a vector or for columns."""
        out = np.array(values[self.order], dtype=float)
        for k, here in enumerate(self.parts):
            if k:
                out[here] -= self.links[k - 1] @ out[self.parts[k - 1]]
            out[here] = solve_triangular(
                self.own[k], out[here], lower=True
            )
        return out

    def solve_upper(self, values: NDArray) -> NDArray:
        """Solve with the transpose of the factor."""
        near = np.array(values, dtype=float)
        for k in range(len(self.parts) - 1, -1, -1):
            here = self.parts[k]
            if k + 1 < len(self.parts):
                near[here] -= self.links[k].T @ near[self.parts[k + 1]]
            near[here] = solve_triangular(
                self.own[k], near[here], lower=True, trans="T"
            )
        out = np.empty_like(near)
        out[self.order] = near
        return out
