from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..api.typing import NDArray

# Cells grow by this factor with depth, and outside of the survey.
_DEEPER = 1.25
_OUTSIDE = 2.0
# The grid goes this many times the length of the survey around it.
_MARGIN = 2.0
# Layers over the ground for the water, and the film that takes their
# place on dry ground, as a part of the first layer.
_OVER, _FILM = 5, 0.05
# Most layers between the surface and the deepest electrode.
_MOST = 50
# A layer moves to a known limit nearer than this part of it.
_NEAR = 0.35
# Cells that stay as they are around a part of the survey.
_AROUND = 6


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
    level : float, optional
        Elevation of the water over the ground (m).
    closed : bool, default=False
        No current crosses the sides and the bottom, as in a tank.

    Attributes
    ----------
    n_cells : int
        Cells of the ground.
    n_over : int
        Layers over the ground: water, or a film of air.
    under : ndarray of int
        The cells of the ground, among all of them.
    wet : ndarray of int
        The cells of the water, among all of them.
    """

    def __init__(
        self,
        along: NDArray,
        across: NDArray,
        depth: NDArray,
        elevation: NDArray,
        inside: tuple[slice, slice, slice],
        level: float | None = None,
        closed: bool = False,
    ) -> None:
        self.along, self.across, self.depth = along, across, depth
        self.elevation, self.inside = elevation, inside
        self.level, self.closed = level, closed
        u, v, _ = np.meshgrid(along, across, depth, indexing="ij")
        z = elevation[..., None] - depth
        self.n_over = 0 if level is None else _OVER
        plan = len(along) - 1, len(across) - 1
        if self.n_over:
            film = _FILM * depth[1]
            high = np.maximum(level - elevation, film)
            part = np.linspace(1, 0, _OVER + 1)[:-1]
            over = elevation[..., None] + high[..., None] * part
            z = np.concatenate([over, z], axis=-1)
            u, v = (
                np.concatenate([w[..., :_OVER], w], axis=-1)
                for w in (u, v)
            )
        self.shape = *plan, len(depth) - 1 + self.n_over
        self.n_cells = plan[0] * plan[1] * (len(depth) - 1)
        self.nodes = np.stack([u, v, z], axis=-1).reshape(-1, 3)
        every = np.arange(np.prod(self.shape)).reshape(self.shape)
        self.under = every[..., self.n_over :].ravel()
        self.wet = np.empty(0, dtype=int)
        if self.n_over:
            corners = sum(
                elevation[i : i + plan[0], j : j + plan[1]]
                for i in (0, 1)
                for j in (0, 1)
            )
            wet = level - corners / 4 > 2 * film
            self.wet = every[wet][:, : self.n_over].ravel()

    @classmethod
    def from_places(
        cls,
        place: NDArray,
        steps: tuple[float, float],
        depth: float,
        *,
        under: NDArray | None = None,
        fine: float | None = None,
        reach: float = 0.0,
        walls: tuple[NDArray, NDArray, float] | None = None,
        levels: Iterable[float] = (),
        growth: float = _DEEPER,
        first: float | None = None,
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
        under : ndarray, optional
            Depth of each electrode (m), for boreholes.
        fine : float, optional
            Height of the cells near these electrodes (m).
        reach : float, default=0.0
            How far the grid must go around the survey (m), for
            remote electrodes.
        walls : tuple, optional
            Limits of a tank along and across, and its depth (m).
        levels : iterable of float, optional
            Depths where a layer must end (m).
        growth : float, default=1.25
            Each layer is this many times thicker than the one above.
        first : float, optional
            Height of the first layer (m).
        """
        far = max(_MARGIN * np.ptp(place, axis=0).max(), 1.2 * reach)
        limits, inside = [], []
        for i, (values, step) in enumerate(
            zip(place.T, steps, strict=True)
        ):
            if walls is not None:
                inner = _axis(np.append(values, walls[i]), step)
                limits.append(inner)
                inside.append(slice(0, len(inner) - 1))
                continue
            inner = _axis(values, step)
            side = _growing(step, _OUTSIDE, far)[1:]
            limits.append(
                np.concatenate(
                    [inner[0] - side[::-1], inner, inner[-1] + side]
                )
            )
            inside.append(slice(len(side), len(side) + len(inner) - 1))
        first = min(steps) / 2 if first is None else first
        down = _go_down(first, growth, depth, under, fine)
        if walls is not None:
            # The bottom takes the place of the nearest limit.
            last = np.searchsorted(down, walls[2] - first / 2)
            down = np.append(down[:last], walls[2])
        down = _add_levels(down, levels)
        inside.append(slice(0, len(down) - 1))
        if walls is None:
            below = _growing(down[-1] - down[-2], _OUTSIDE, far)[1:]
            down = np.concatenate([down, down[-1] + below])
        shape = len(limits[0]), len(limits[1])
        return cls(
            *limits,
            down,
            np.zeros(shape),
            tuple(inside),
            closed=walls is not None,
        )

    def with_elevation(
        self, elevation: NDArray, level: float | None = None
    ) -> Mesh3D:
        """Return the same cells under another ground surface."""
        return Mesh3D(
            self.along,
            self.across,
            self.depth,
            elevation.reshape(self.elevation.shape),
            self.inside,
            level,
            self.closed,
        )

    def cut(
        self, low: NDArray, high: NDArray
    ) -> tuple[Mesh3D, NDArray]:
        """Return the cells around a part of the survey.

        Outside of this part, the cells are joined, more and more. A
        joined cell is like the one at its middle.

        Parameters
        ----------
        low, high : ndarray of shape (2,)
            Smallest and largest distances along and across (m).

        Returns
        -------
        mesh : Mesh3D
        cells : ndarray of int
            For each of its ground cells, the one of this mesh.
        """
        kept, inside = [], []
        for axis, start, end in zip(
            (self.along, self.across), low, high, strict=True
        ):
            i = max(int(np.searchsorted(axis, start, "right")) - 1, 0)
            j = min(int(np.searchsorted(axis, end)), len(axis) - 1)
            i = max(i - _AROUND, 0)
            j = min(j + _AROUND, len(axis) - 1)
            before = _jump(axis[: i + 1][::-1])
            after = j + _jump(axis[j:])[1:]
            kept.append(
                np.concatenate(
                    [i - before[::-1], np.arange(i + 1, j + 1), after]
                )
            )
            inside.append(
                slice(len(before) - 1, len(before) - 1 + j - i)
            )
        rows, columns = kept
        mesh = Mesh3D(
            self.along[rows],
            self.across[columns],
            self.depth,
            self.elevation[np.ix_(rows, columns)],
            (*inside, self.inside[2]),
            self.level,
        )
        place = [
            np.clip(np.searchsorted(axis, c) - 1, 0, len(axis) - 2)
            for axis, c in zip(
                (self.along, self.across, self.depth),
                mesh.centers.T,
                strict=True,
            )
        ]
        shape = [
            len(v) - 1 for v in (self.along, self.across, self.depth)
        ]
        return mesh, np.ravel_multi_index(place, shape)

    def __repr__(self) -> str:
        return "Mesh3D({} x {} x {} cells)".format(*self.shape)

    @property
    def centers(self) -> NDArray:
        """Distance along, across, and depth of the ground cells."""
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


def _jump(axis: NDArray) -> NDArray:
    """Return places in a list of limits, farther and farther."""
    away = np.abs(axis - axis[0])
    out, step = [0], 0.0
    while out[-1] < len(axis) - 1:
        i = out[-1]
        step = max(_OUTSIDE * step, away[i + 1] - away[i])
        j = int(np.searchsorted(away, away[i] + 1.01 * step)) - 1
        out.append(max(j, i + 1))
    return np.array(out)


def _growing(step: float, factor: float, end: float) -> NDArray:
    out = [0.0]
    while out[-1] < end:
        out.append(out[-1] + step)
        step *= factor
    return np.array(out)


def _go_down(
    first: float,
    growth: float,
    depth: float,
    under: NDArray | None,
    fine: float | None,
) -> NDArray:
    """Return the limits of the layers, fine near deep electrodes."""
    if under is None or not np.any(under):
        return _growing(first, growth, depth)
    deepest = float(np.max(under))
    step = max(min(fine or first, 2 * first), deepest / _MOST)
    count = int(np.ceil(deepest / step)) + 2
    near = step * np.arange(count + 1)
    after = _growing(step * growth, growth, depth - near[-1])
    return np.concatenate([near, near[-1] + after[1:]])


def _add_levels(down: NDArray, levels: Iterable[float]) -> NDArray:
    """Move the limits to some depths, or add them."""
    out = down.copy()
    fixed = {0, len(out) - 1}
    for level in sorted(set(levels)):
        if not 0 < level < out[-1]:
            continue
        i = int(np.argmin(np.abs(out - level)))
        near = np.diff(out)[max(i - 1, 0) : i + 1].min()
        if i not in fixed and abs(out[i] - level) < _NEAR * near:
            out[i] = level
            fixed.add(i)
        elif out[i] != level:
            i = int(np.searchsorted(out, level))
            out = np.insert(out, i, level)
            fixed = {j + (j >= i) for j in fixed} | {i}
    return out
