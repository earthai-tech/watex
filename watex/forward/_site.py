from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.typing import NDArray
from ..compat.sklearn import (
    NOT_NEGATIVE,
    POSITIVE,
    SEED,
    validate_params,
)
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..mesh import KnownVolume, Mesh3D
from ..survey import SiteSurvey
from ..survey._survey import POLES
from ._split import SplitSolver
from ._volume import VolumeSolver

__all__ = ["Ground3D", "SiteGrid"]

# Lines with a smaller angle than this (sine) are parallel.
_ALIGNED = 0.1
# The frame follows the map when it is nearly as small as any other.
_NORTH = 0.95
# Cells between two boreholes, and most cells along a side.
_BETWEEN, _MOST = 4, 48
# The volume goes this many times deeper than the measurements see.
_DEEPER = 1.5
# Points in a cell, in each direction, to find what is in it.
_POINTS = 3


class SiteGrid:
    """The cells under a site, and the voltages that they give.

    The grid follows the lines, or the longest side of the site.

    Parameters
    ----------
    survey : SiteSurvey
        The measurements.
    depth : float, optional
        Depth of the part to study (m). By default, 1.5 times that of
        the deepest measurement.
    cells : int, default=2
        Cells between two electrodes.
    levels : iterable of float, optional
        Depths where a layer must end (m).
    layers : sequence of float, optional
        Depths of all the limits between the layers (m).
    part_size : int, default=700
        Most electrodes that are calculated together. A larger site is
        calculated in parts, which needs less memory.

    Attributes
    ----------
    mesh : Mesh3D
    solver : VolumeSolver or SplitSolver
    parts : int
        Parts of the site that are calculated one after the other.
    factor : ndarray
        What turns a measured resistance into the ratio that
        ``solver`` gives: resistance / ``solver.uniform``. It takes
        the hills, the water and the walls away.
    unit : float
        Distance between two electrodes (m).
    parallel : bool
        Whether the site has only lines side by side.
    place : ndarray of shape (n_electrodes, 3)
        Distance along and across the grid, and depth (m).
    """

    def __init__(
        self,
        survey: SiteSurvey,
        *,
        depth: float | None = None,
        cells: int = 2,
        levels: Iterable[float] = (),
        layers: Sequence[float] | None = None,
        part_size: int = 700,
    ) -> None:
        self.survey = survey
        self.near = ~survey.remote
        self._turn(survey)
        under = survey.electrodes["depth"].to_numpy()
        casing = survey.casing
        self.place = np.column_stack(
            [self.move(survey.points[:, :2]), under]
        )
        tank = survey.tank
        if depth is None:
            seen = survey.pseudo_position()["depth"].max()
            depth = _DEEPER * float(seen)
            depth = max(depth, 1.1 * float((under + casing).max()))
        if tank is not None:
            depth = tank.depth
        self.depth = depth
        steps, fine = self._find_steps(cells)
        inner = self.place[self.near, :2]
        low, high = inner.min(axis=0), inner.max(axis=0)
        reach = np.maximum(
            low - self.place[:, :2], self.place[:, :2] - high
        ).max()
        walls = None
        if tank is not None:
            corners = self.move(
                np.column_stack([tank.easting, tank.northing])
            )
            walls = corners[:, 0], corners[:, 1], tank.depth
        layers = None if layers is None else list(layers)
        options = {
            "under": under + casing if survey.buried else None,
            "fine": fine,
            "reach": max(float(reach), 0.0),
            "levels": [*levels, *(layers or [])],
            "first": None if layers is None else layers[0] / 2,
        }
        shape = inner, steps, depth
        flat = Mesh3D.from_places(*shape, **options)
        self.abmn = survey.data[list(POLES)].to_numpy()
        self.group = _find_groups(self.abmn, len(self.place))
        exact = _flat_factor(self.place, self.abmn)
        water = survey.water
        heights = survey.topography["elevation"].to_numpy()
        hilly = np.ptp(heights) > 1e-9
        self.mesh = flat
        if tank is not None:
            self.mesh = Mesh3D.from_places(
                *shape, **options, walls=walls
            )
        elif hilly or water is not None:
            u, v = np.meshgrid(flat.along, flat.across, indexing="ij")
            # Outside of the survey, the ground stays as at its limit.
            where = np.clip(
                np.column_stack([u.ravel(), v.ravel()]), low, high
            )
            ground = (
                survey.ground(self.back(where))
                if hilly
                else np.full(len(where), heights[0])
            )
            level = None
            if water is not None:
                level = water.level
            self.mesh = flat.with_elevation(ground, level)
        parts = [np.arange(len(self.abmn))]
        if tank is None:
            parts = _split(self.place, self.abmn, part_size)
        self.parts = len(parts)
        if len(parts) == 1:
            self.solver, bare = self._solve(flat, slice(None))
        else:
            self.solver, bare = self._solve_parts(flat, parts)
        if bare is None:
            self.factor = exact
            return
        # The small error of the mesh is the same in both.
        with np.errstate(invalid="ignore", divide="ignore"):
            self.factor = exact * bare / self.solver.uniform
        if water is not None:
            self._put_under_water(water.level)
        # No formula is exact there: only the grid knows the metal.
        metal = np.append(casing, 0)[self.abmn].any(axis=1)
        lost = metal | ~np.isfinite(self.factor)
        self.factor[lost] = 1 / self.solver.uniform[lost]

    def _solve(
        self, flat: Mesh3D, rows: Any, mesh: Mesh3D | None = None
    ) -> tuple[VolumeSolver, NDArray | None]:
        """Return the solver, and the answer of a flat ground.

        It is None if the ground is flat.
        """
        mesh = self.mesh if mesh is None else mesh
        abmn, water = self.abmn[rows], self.survey.water
        some = np.unique(abmn[abmn >= 0])
        number = np.full(len(self.place) + 1, -1)
        number[some] = np.arange(len(some))
        place, casing = self.place[some], self.survey.casing[some]
        rest = place, self.group[some], number[abmn]
        bare = None
        if mesh is not flat or casing.any():
            bare = VolumeSolver(flat, *rest).uniform
        solver = VolumeSolver(
            mesh,
            *rest,
            water=None if water is None else water.resistivity,
            casings=casing,
        )
        return solver, bare

    def _solve_parts(
        self, flat: Mesh3D, parts: list[NDArray]
    ) -> tuple[SplitSolver, NDArray | None]:
        """Do the same for one part of the site after the other."""
        solvers, cells = [], []
        bare = np.full(len(self.abmn), np.nan)
        for rows in parts:
            some = self.abmn[rows]
            place = self.place[np.unique(some[some >= 0])]
            place = place[:, :2]
            box = place.min(axis=0), place.max(axis=0)
            mesh, own = self.mesh.cut(*box)
            level = mesh
            if self.mesh is not flat:
                level = flat.cut(*box)[0]
            solver, uniform = self._solve(level, rows, mesh)
            solvers.append(solver)
            cells.append(own)
            if uniform is not None:
                bare[rows] = uniform
        solver = SplitSolver(solvers, cells, parts)
        return solver, None if np.isnan(bare).any() else bare

    def _put_under_water(self, level: float) -> None:
        """Use the depth under the water, where nothing is dry."""
        points = self.survey.points
        deep = level - points[:, 2]
        wet = np.append(deep > 0, True)[self.abmn].all(axis=1)
        place = np.column_stack([self.place[:, :2], deep])
        exact = _flat_factor(place, self.abmn)
        self.factor[wet] = exact[wet]

    def _turn(self, survey: SiteSurvey) -> None:
        """Find the directions of the grid, and the usual spacing."""
        place = survey.points[:, :2]
        self.origin, self.turn = place[0], np.eye(2)
        self.unit, self.parallel = survey.spacing, False
        self.lines = _find_lines(survey)
        if survey.tank is not None:
            return
        if self.lines:
            ends = [
                place[rows[-1]] - place[rows[0]] for rows in self.lines
            ]
            way = max(ends, key=np.linalg.norm)
            way = way / np.linalg.norm(way)
            self.unit = float(
                np.median(
                    [
                        np.median(
                            np.linalg.norm(
                                np.diff(place[rows], axis=0), axis=1
                            )
                        )
                        for rows in self.lines
                    ]
                )
            )
            across = [-way[1], way[0]]
            self.parallel = all(
                abs(e @ across) < _ALIGNED * np.linalg.norm(e)
                for e in ends
            )
        else:
            way = _find_way(place[self.near])
        self.turn = np.array([way, [-way[1], way[0]]])

    def _find_steps(
        self, cells: int
    ) -> tuple[tuple[float, float], float | None]:
        """Return the size of the cells on the map, and in holes."""
        if not self.survey.buried:
            # The potential changes less across the lines.
            across = 2.0 if self.parallel else 1.0
            step = self.unit / cells
            return (step, across * step), None
        inner = self.place[self.near]
        plan = np.unique(inner[:, :2].round(3), axis=0)
        gap = np.inf
        if len(plan) > 1:
            gap = np.median(cKDTree(plan).query(plan, k=2)[0][:, 1])
        fine = self.unit
        size = np.ptp(plan, axis=0).max()
        step = max(gap / _BETWEEN, size / _MOST) if size else fine
        self.unit = float(step)
        step = 2 * step / cells
        return (step, step), 2 * fine / cells

    def move(self, place: NDArray) -> NDArray:
        """Return distances along and across, from a map."""
        return (place - self.origin) @ self.turn.T

    def back(self, place: NDArray) -> NDArray:
        """Return places on the map."""
        return place @ self.turn + self.origin


def _find_lines(survey: SiteSurvey) -> list[NDArray]:
    """Return the electrodes of lines that were measured alone."""
    if "line" not in survey.electrodes:
        return []
    names = survey.electrodes["line"].to_numpy()
    codes = np.unique(names.astype(str), return_inverse=True)[1]
    rows = survey.data[list(POLES)].to_numpy()
    own = np.append(codes, np.int64(-1))[rows]
    high = own.max(axis=1, keepdims=True)
    if ((own != high) & (own >= 0)).any():
        return []
    order = np.unique(codes, return_index=True)[1]
    found = [np.flatnonzero(codes == codes[i]) for i in sorted(order)]
    place = survey.points[:, :2]
    if any(
        np.allclose(place[rows[0]], place[rows[-1]]) for rows in found
    ):
        return []
    return found


def _find_way(place: NDArray) -> NDArray:
    """Return the longest side of the smallest rectangle around."""
    try:
        hull = place[ConvexHull(place).vertices]
    except (QhullError, ValueError):
        size = np.ptp(place, axis=0)
        if not size.any():
            return np.array([1.0, 0.0])
        # All on one line.
        ends = place[np.argsort(place @ size)][[0, -1]]
        way = ends[1] - ends[0]
        return way / np.linalg.norm(way)
    sides = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    ways = [
        np.array([1.0, 0.0]),
        *(sides / np.linalg.norm(sides, axis=1)[:, None]),
    ]
    sizes = [
        [np.ptp(hull @ w), np.ptp(hull @ [-w[1], w[0]])] for w in ways
    ]
    areas = np.prod(sizes, axis=1)
    areas[0] *= _NORTH
    best = int(np.argmin(areas))
    way = ways[best]
    if sizes[best][1] > 1.01 * sizes[best][0]:
        way = np.array([-way[1], way[0]])
    return way


def _find_groups(abmn: NDArray, count: int) -> NDArray:
    """Return the electrodes that are measured together."""
    first = abmn.max(axis=1)
    pairs = [
        (first[abmn[:, i] >= 0], abmn[abmn[:, i] >= 0, i])
        for i in range(4)
    ]
    rows, columns = (
        np.concatenate(p) for p in zip(*pairs, strict=True)
    )
    links = coo_array(
        (np.ones(len(rows)), (rows, columns)), shape=(count, count)
    )
    return connected_components(links, directed=False)[1]


def _split(place: NDArray, abmn: NDArray, most: int) -> list[NDArray]:
    """Return the measurements of each part of a site."""
    near = np.where(abmn >= 0, abmn, len(place))
    known = np.vstack([place[:, :2], [np.nan, np.nan]])[near]
    middle = np.nanmean(known, axis=1)

    def count(rows: NDArray) -> int:
        some = abmn[rows]
        return len(np.unique(some[some >= 0]))

    ready, left = [], [np.arange(len(abmn))]
    while left:
        rows = left.pop()
        size = count(rows)
        if size <= most:
            ready.append(rows)
            continue
        order = np.argsort(np.ptp(middle[rows], axis=0))[::-1]
        for axis in order:
            values = middle[rows, axis]
            low = values <= np.median(values)
            halves = rows[low], rows[~low]
            # Very long measurements can not be separated.
            if all(len(h) and count(h) < 0.75 * size for h in halves):
                left += halves
                break
        else:
            ready.append(rows)
    return [np.sort(rows) for rows in ready]


def _flat_factor(place: NDArray, abmn: NDArray) -> NDArray:
    """Return the geometric factors on a flat ground."""
    under = place[:, 2] if place.shape[1] > 2 else np.zeros(len(place))
    total = np.zeros(len(abmn))
    for one, two, sign in (
        (0, 2, 1),
        (0, 3, -1),
        (1, 2, -1),
        (1, 3, 1),
    ):
        near = (abmn[:, one] >= 0) & (abmn[:, two] >= 0)
        i, j = abmn[near, one], abmn[near, two]
        gap = np.linalg.norm(place[i] - place[j], axis=1)
        # The other one is seen in the mirror of the surface.
        image = np.sqrt(gap**2 + 4 * under[i] * under[j])
        total[near] += sign * (1 / gap + 1 / image) / 2
    with np.errstate(divide="ignore"):
        return 2 * np.pi / total


@with_docs(SHARED_DOCS)
class Ground3D:
    """A ground that you choose, to see what a site would measure.

    Use it to prepare a survey, or to test an inversion on a ground
    that is known.

    Parameters
    ----------
    resistivity : float
        Resistivity of the ground (ohm.m).
    zones : sequence of KnownVolume, optional
        Layers and bodies. Where two of them meet, the last one is
        used. The ``polarization`` of each one is its chargeability
        (mV/V).
    chargeability : float, optional
        Chargeability of the rest of the ground (mV/V). Without it,
        and without a ``polarization``, none is calculated.

    See Also
    --------
    make_site_survey : Prepare a grid of electrodes.
    Ground2D : The same for one line.

    Examples
    --------
    >>> import watex as wx
    >>> clay = wx.KnownVolume(20, easting=(10, 30), depth=(2, 8))
    >>> ground = wx.Ground3D(300, zones=[clay])
    >>> plan = wx.make_site_survey(rows=5, columns=8, spacing=5)
    >>> survey = ground.simulate(plan, random_state=0)
    >>> bool(survey.data["resistivity"].min() < 100)
    True
    """

    @validate_params(
        {
            "resistivity": POSITIVE,
            "chargeability": [*NOT_NEGATIVE, None],
        }
    )
    def __init__(
        self,
        resistivity: float,
        *,
        zones: Sequence[KnownVolume] = (),
        chargeability: float | None = None,
    ) -> None:
        self.resistivity = float(resistivity)
        self.zones = tuple(zones)
        if not all(isinstance(z, KnownVolume) for z in self.zones):
            raise ValidationError(
                "`zones` must be a list of KnownVolume."
            )
        self.chargeability = chargeability
        if chargeability is None and any(
            z.polarization is not None for z in self.zones
        ):
            self.chargeability = 0.0
        most = max(
            [self.chargeability or 0]
            + [z.polarization or 0 for z in self.zones]
        )
        if most >= 1000:
            raise ValidationError(
                "A chargeability must be less than 1000 mV/V."
            )

    def __repr__(self) -> str:
        return (
            f"Ground3D({self.resistivity:g} ohm.m, "
            f"{len(self.zones)} zones)"
        )

    def at(
        self, place: NDArray, depth: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Return the resistivity and the chargeability of points.

        Parameters
        ----------
        place : ndarray of shape (n, 2)
            Easting and northing (m).
        depth : ndarray of shape (n,)
            Depth under the ground (m).

        Returns
        -------
        resistivity, chargeability : ndarray of shape (n,)
            In ohm.m and mV/V.
        """
        place = np.atleast_2d(np.asarray(place, dtype=float))
        depth = np.broadcast_to(
            np.asarray(depth, dtype=float), len(place)
        )
        rho = np.full(len(place), self.resistivity)
        charge = np.full(len(place), float(self.chargeability or 0))
        for zone in self.zones:
            inside = zone.contains(place, depth)
            rho[inside] = zone.resistivity
            charge[inside] = zone.polarization or 0.0
        return rho, charge

    @with_docs(SHARED_DOCS)
    @validate_params(
        {
            "noise": NOT_NEGATIVE,
            "chargeability_noise": NOT_NEGATIVE,
            "random_state": SEED,
        }
    )
    def simulate(
        self,
        survey: SiteSurvey,
        *,
        noise: float = 0.03,
        chargeability_noise: float = 0.5,
        random_state: Any = None,
    ) -> SiteSurvey:
        """Return the survey with simulated measurements.

        Parameters
        ----------
        survey : SiteSurvey
            Where to measure. Its topography, its water, its tank and
            its casings are used.
        noise : float, default=0.03
            Usual error of the resistances, as a part of their value.
        chargeability_noise : float, default=0.5
            Usual error of the chargeability (mV/V), if the ground has
            one.
        %(random_state)s

        Returns
        -------
        SiteSurvey
        """
        levels = [d for z in self.zones for d in z.levels]
        # Other cells than those of the inversion, for a fair test.
        grid = SiteGrid(survey, cells=3, levels=levels)
        rho, charge = self._fill(grid)
        solver = grid.solver
        exact = solver.measure(rho)
        rng = check_random_state(random_state)
        error = noise * rng.standard_normal(len(exact))
        values = {
            "resistance": exact
            * (1 + error)
            / (solver.uniform * grid.factor)
        }
        if noise > 0:
            values["error"] = np.full(len(exact), float(noise))
        if self.chargeability is not None:
            # At the start and the end of the current, a polarized
            # ground conducts better than under a steady current.
            instant = solver.measure(rho * (1 - charge / 1000))
            values["chargeability"] = 1000 * (1 - instant / exact)
            values["chargeability"] += (
                chargeability_noise * rng.standard_normal(len(exact))
            )
        return survey.with_data(**values)

    def _fill(self, grid: SiteGrid) -> tuple[NDArray, NDArray]:
        """Return the mean of what is in each cell."""
        mesh = grid.mesh
        part = (np.arange(_POINTS) + 0.5) / _POINTS
        axes = [
            (v[:-1, None] + np.diff(v)[:, None] * part)
            for v in (mesh.along, mesh.across, mesh.depth)
        ]
        total, charge = 0.0, 0.0
        for i in range(_POINTS):
            for j in range(_POINTS):
                u, v = np.meshgrid(
                    axes[0][:, i], axes[1][:, j], indexing="ij"
                )
                place = grid.back(
                    np.column_stack([u.ravel(), v.ravel()])
                )
                deep = axes[2].ravel()
                rho, some = self.at(
                    np.repeat(place, len(deep), axis=0),
                    np.tile(deep, len(place)),
                )
                shape = -1, _POINTS
                total += np.log(rho).reshape(shape).sum(axis=1)
                charge += some.reshape(shape).sum(axis=1)
        count = _POINTS**3
        return np.exp(total / count), charge / count
