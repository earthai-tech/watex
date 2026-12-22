from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...api.typing import NDArray
from ...mesh import Mesh2D

# The first row is this part of a block width, and each row is
# thicker than the one above, because the detail is lost with depth.
_FIRST, _THICKER = 0.5, 1.18


@dataclass(frozen=True)
class Blocks:
    """Groups of cells that have the same resistivity.

    Attributes
    ----------
    x, depth : ndarray
        Limits of the columns and of the rows (m).
    cell : ndarray of int
        Block of each cell of the mesh.
    links : ndarray of shape (n_links, n_blocks)
        Differences between neighbors.
    """

    x: NDArray
    depth: NDArray
    cell: NDArray
    links: NDArray

    @property
    def centers(self) -> tuple[NDArray, NDArray]:
        """Position and depth of the middle of each block."""
        x = (self.x[1:] + self.x[:-1]) / 2
        depth = (self.depth[1:] + self.depth[:-1]) / 2
        columns, rows = np.meshgrid(x, depth)
        return columns.ravel(), rows.ravel()


def make_blocks(mesh: Mesh2D, width: float, flatness: float) -> Blocks:
    """Group the cells under the survey in blocks.

    The cells around the survey belong to the nearest block.
    """
    inside = mesh.inside.reshape(mesh.shape)
    columns = np.flatnonzero(inside.any(axis=0))
    rows = np.flatnonzero(inside.any(axis=1))
    x = _group(mesh.x[columns[0] : columns[-1] + 2], width, 1.0)
    depth = _group(
        mesh.depth[rows[0] : rows[-1] + 2], _FIRST * width, _THICKER
    )
    place = mesh.centers
    across = np.searchsorted(x[1:-1], place["x"])
    down = np.searchsorted(depth[1:-1], place["depth"])
    return Blocks(
        x=x,
        depth=depth,
        cell=down * (len(x) - 1) + across,
        links=_links(np.diff(x), np.diff(depth), flatness),
    )


def _group(limits: NDArray, size: float, growth: float) -> NDArray:
    """Keep the limits that are at least ``size`` apart."""
    out = [limits[0]]
    for limit in limits[1:]:
        if limit - out[-1] >= 0.99 * size:
            out.append(limit)
            size *= growth
    # The rest is too small for a block of its own.
    out[-1] = limits[-1]
    return np.array(out)


def _links(wide: NDArray, tall: NDArray, flatness: float) -> NDArray:
    """Return the differences, whose squares add up to a slope.

    A limit between two blocks counts more when it is long and the
    blocks are close. So the section does not depend on their shape,
    and thick blocks make no vertical stripes at depth.
    """
    rows, columns = len(tall), len(wide)
    number = np.arange(rows * columns).reshape(rows, columns)
    sides = number[:, :-1].ravel(), number[:, 1:].ravel()
    levels = number[:-1].ravel(), number[1:].ravel()
    apart = (wide[1:] + wide[:-1]) / 2, (tall[1:] + tall[:-1]) / 2
    size = np.concatenate(
        [
            flatness
            * np.sqrt(np.divide.outer(tall, apart[0])).ravel(),
            np.sqrt(np.divide.outer(wide, apart[1])).T.ravel(),
        ]
    )
    out = np.zeros((len(size), number.size))
    line = np.arange(len(out))
    out[line, np.concatenate([sides[0], levels[0]])] = -size
    out[line, np.concatenate([sides[1], levels[1]])] = size
    return out
