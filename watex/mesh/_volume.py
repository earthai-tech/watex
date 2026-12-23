from __future__ import annotations

import numpy as np

from ..api.typing import NDArray

# Cells grow by this factor with depth, and outside of the survey.
_DEEPER = 1.25
_OUTSIDE = 2.0
# The grid goes this many times the length of the survey around it.
_MARGIN = 2.0


class Mesh3D:
    """A volume of the ground cut in cells, under the topography.

    Parameters
    ----------
    along, across : ndarray
        Limits of the cells on the map (m), in the direction of the
        lines and from one line to the next.
    depth : ndarray
        Limits of the layers under the ground surface (m), from 0.
    elevation : ndarray of shape (n_along, n_across)
        Elevation of the ground at each limit (m).
    inside : tuple of slice
        Cells under the survey. The others let the current flow
        around.
    """

    def __init__(
        self,
        along: NDArray,
        across: NDArray,
        depth: NDArray,
        elevation: NDArray,
        inside: tuple[slice, slice, slice],
    ) -> None:
        self.along, self.across, self.depth = along, across, depth
        self.elevation, self.inside = elevation, inside
        self.shape = len(along) - 1, len(across) - 1, len(depth) - 1
        self.n_cells = int(np.prod(self.shape))
        u, v, _ = np.meshgrid(along, across, depth, indexing="ij")
        z = elevation[..., None] - depth
        self.nodes = np.stack([u, v, z], axis=-1).reshape(-1, 3)

    @classmethod
    def from_places(
        cls, place: NDArray, steps: tuple[float, float], depth: float
    ) -> Mesh3D:
        """Make a mesh for electrodes on a flat ground.

        Parameters
        ----------
        place : ndarray of shape (n_electrodes, 2)
            Distances along and across (m).
        steps : tuple of float
            Largest size of the cells along and across (m).
        depth : float
            Depth of the part to study (m).
        """
        far = _MARGIN * np.ptp(place, axis=0).max()
        limits, inside = [], []
        for values, step in zip(place.T, steps, strict=True):
            inner = _axis(values, step)
            side = _growing(step, _OUTSIDE, far)[1:]
            limits.append(
                np.concatenate(
                    [inner[0] - side[::-1], inner, inner[-1] + side]
                )
            )
            inside.append(slice(len(side), len(side) + len(inner) - 1))
        down = _growing(min(steps) / 2, _DEEPER, depth)
        under = _growing(down[-1] - down[-2], _OUTSIDE, far)[1:]
        inside.append(slice(0, len(down) - 1))
        shape = len(limits[0]), len(limits[1])
        return cls(
            *limits,
            np.concatenate([down, down[-1] + under]),
            np.zeros(shape),
            tuple(inside),
        )

    def with_elevation(self, elevation: NDArray) -> Mesh3D:
        """Return the same cells under another ground surface."""
        return Mesh3D(
            self.along,
            self.across,
            self.depth,
            elevation.reshape(self.elevation.shape),
            self.inside,
        )

    def __repr__(self) -> str:
        return "Mesh3D({} x {} x {} cells)".format(*self.shape)

    @property
    def centers(self) -> NDArray:
        """Distance along, across, and depth of each cell (m)."""
        middle = [
            (v[1:] + v[:-1]) / 2
            for v in (self.along, self.across, self.depth)
        ]
        return np.stack(
            np.meshgrid(*middle, indexing="ij"), axis=-1
        ).reshape(-1, 3)


def _axis(values: NDArray, step: float) -> NDArray:
    """Return limits with the electrodes on them, if they allow it."""
    known = np.sort(values)
    known = known[np.append(True, np.diff(known) > 0.01 * step)]
    if len(known) == 1:
        return known[0] + step * np.arange(-2, 3)
    gaps = np.diff(known)
    if gaps.min() < 0.9 * step:
        # Places from a GPS are never quite on a grid.
        count = int(np.ceil(np.ptp(known) / step))
        return np.linspace(known[0], known[-1], count + 1)
    parts = [
        np.linspace(a, b, int(np.ceil((b - a) / step - 0.1)) + 1)[:-1]
        for a, b in zip(known[:-1], known[1:], strict=True)
    ]
    return np.concatenate([*parts, known[-1:]])


def _growing(step: float, factor: float, end: float) -> NDArray:
    out = [0.0]
    while out[-1] < end:
        out.append(out[-1] + step)
        step *= factor
    return np.array(out)
