from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ...api.typing import NDArray
from ...mesh import Mesh2D, through

if TYPE_CHECKING:
    from ._settings import SectionSettings

# The first row is this part of a block width, and each row is
# thicker than the one above, because the detail is lost with depth.
_FIRST, _THICKER = 0.5, 1.18
# What is left of a link that a border cuts.
_CUT = 1e-3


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

    @property
    def apart(self) -> NDArray:
        """Distance between the two blocks of each link."""
        x, depth = self.centers
        first = self.links.argmin(axis=1)
        second = self.links.argmax(axis=1)
        return np.hypot(
            x[first] - x[second], depth[first] - depth[second]
        )


def make_blocks(
    mesh: Mesh2D,
    width: float,
    flatness: float,
    settings: SectionSettings | None = None,
    even: float = 0.0,
) -> Blocks:
    """Group the cells under the survey in blocks.

    Down to the depth ``even`` of the deepest electrode, the rows have
    the height ``width``: the detail is lost only below.
    The cells around the survey belong to the nearest block.
    """
    inside = mesh.inside.reshape(mesh.shape)
    columns = np.flatnonzero(inside.any(axis=0))
    rows = np.flatnonzero(inside.any(axis=1))
    x = _group(mesh.x[columns[0] : columns[-1] + 2], width, 1.0)
    levels = mesh.depth[rows[0] : rows[-1] + 2]
    if even and (settings is None or settings.rows is None):
        growth = _THICKER if settings is None else settings.row_growth
        depth = _group(levels, width, growth, even)
    elif settings is None:
        depth = _group(levels, _FIRST * width, _THICKER)
    elif settings.rows is None:
        unit = width / settings.block_width
        depth = _group(
            levels, settings.first_row * unit, settings.row_growth
        )
    else:
        depth = _chosen(levels, settings.rows)
    if settings is not None:
        # The mesh already has these limits.
        near = levels[np.isin(levels, settings.known_depths)]
        depth = through(depth, near[near < depth[-1]])
    # The rows of the mesh, and not the true depths under a hill.
    across = np.searchsorted(x[1:-1], (mesh.x[1:] + mesh.x[:-1]) / 2)
    down = np.searchsorted(
        depth[1:-1], (mesh.depth[1:] + mesh.depth[:-1]) / 2
    )
    links = _links(np.diff(x), np.diff(depth), flatness)
    blocks = Blocks(
        x=x,
        depth=depth,
        cell=np.add.outer(down * (len(x) - 1), across).ravel(),
        links=links,
    )
    if settings is not None:
        blocks = replace(blocks, links=_loosen(blocks, mesh, settings))
    return blocks


def _chosen(levels: NDArray, wanted: Sequence[float]) -> NDArray:
    """Return the limits of the mesh nearest to those wanted."""
    near = np.abs(levels[:, None] - np.array(wanted)).argmin(axis=0)
    return levels[np.unique([0, *near, len(levels) - 1])]


def true_places(
    blocks: Blocks, mesh: Mesh2D
) -> tuple[NDArray, NDArray]:
    """Return ``x`` and the depth under the ground of each block."""
    x, row = blocks.centers
    ground = np.interp(x, mesh.x, mesh.elevation)
    return x, row if mesh.deep is None else ground - mesh.height(
        x, row
    )


def _loosen(
    blocks: Blocks, mesh: Mesh2D, settings: SectionSettings
) -> NDArray:
    """Change the links as the settings ask."""
    links = blocks.links
    size = np.ones(len(links))
    first = links.argmin(axis=1)
    second = links.argmax(axis=1)
    if settings.deep_smoothing != 1:
        row = first // (len(blocks.x) - 1)
        size *= settings.deep_smoothing ** (row / 2)
    place = np.column_stack(true_places(blocks, mesh))
    cut = np.zeros(len(links), dtype=bool)
    for zone in settings.zones:
        if zone.sharp:
            inside = zone.contains(*place.T)
            cut |= inside[first] != inside[second]
    for line in settings.borders:
        for start, end in zip(line[:-1], line[1:], strict=True):
            cut |= _cross(place[first], place[second], start, end)
    size[cut] *= _CUT
    return links if (size == 1).all() else links * size[:, None]


def _cross(
    a: NDArray,
    b: NDArray,
    start: tuple[float, float],
    end: tuple[float, float],
) -> NDArray:
    """Tell which segments from a to b meet another segment."""

    def side(p: NDArray, q: NDArray, r: NDArray) -> NDArray:
        one, two = q - p, r - p
        return (
            one[..., 0] * two[..., 1] - one[..., 1] * two[..., 0] > 0
        )

    start, end = np.array(start), np.array(end)
    return (side(start, end, a) != side(start, end, b)) & (
        side(a, b, start) != side(a, b, end)
    )


def _group(
    limits: NDArray, size: float, growth: float, even: float = 0.0
) -> NDArray:
    """Keep the limits that are at least ``size`` apart.

    The size grows after each one that is deeper than ``even``.
    """
    out = [limits[0]]
    for limit in limits[1:]:
        if limit - out[-1] >= 0.99 * size:
            out.append(limit)
            size *= growth if limit > even else 1.0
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
