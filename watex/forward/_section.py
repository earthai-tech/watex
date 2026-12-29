"""Electrical response of a section, with real or complex values.

The ground changes along the line and with depth, but not across the
line, while the current spreads in three dimensions. A cosine
transform across the line gives one 2D problem for each wavenumber,
which linear finite elements solve.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import k0e, k1e
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import NOT_NEGATIVE, SEED, validate_params
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..mesh import Mesh2D
from ..survey import ElectricalSurvey

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["Ground2D", "SectionSolver"]

# The two ways to cut a cell in triangles. Corners: top left, top
# right, bottom left, bottom right. Their mean favors no direction.
_TRIANGLES = ((0, 1, 2), (1, 3, 2), (0, 1, 3), (0, 3, 2))

# Bytes for the potentials that are kept at the same time.
_MEMORY = 2e8
# But at least these waves together: one by one, they are slow.
_WAVES = 4
# Cells, times waves, whose derivatives are found together.
_CELLS = 4000
# With electrodes beside the line: the farthest from the line, for a
# distance of 1 along it.
_ASIDE = 10
# Sources whose derivatives are found together, at least.
_TOGETHER = 32
# Rows of water grow by this factor above the bottom.
_HIGHER = 1.3


class SectionSolver:
    """Potentials between the electrodes of a survey.

    It keeps all that does not depend on the resistivity, so that an
    inversion can call it many times.

    Parameters
    ----------
    mesh : Mesh2D
        The electrodes must be on its nodes, as with
        ``Mesh2D.from_survey``.
    survey : ElectricalSurvey
        Its values are not used, but its ``water`` is: the solver adds
        it over the mesh, whose cells stay those of the ground.
    """

    _water: Wet | None = None
    _beside: Beside | None = None
    # Least number of waves to solve together.
    _least = _WAVES

    def __init__(
        self,
        mesh: Mesh2D,
        survey: ElectricalSurvey,
        *,
        exact: bool = True,
    ) -> None:
        self.mesh, self.survey = mesh, survey
        # It has four times the cells: fewer waves at the same time.
        if not exact:
            self._least = 1
        self._water = add_water(mesh, survey)
        self._sources, rows = find_electrodes(mesh, survey)
        self._links = link(survey) if not survey.beside else None
        if survey.beside:
            self._beside = Beside(survey, self._sources, rows)
            self._sources, rows = self._beside.points
            self._links = self._beside.links
            near, far = self._beside.near, self._beside.far
        elif survey.buried:
            near = survey._nearest().min()
            size = np.ptp(survey.stations), survey.depth.max()
            # The mirror of an electrode is above the surface.
            far = float(np.hypot(size[0], 2 * size[1]))
        else:
            near = np.diff(survey.stations).min()
            far = np.ptp(survey.stations)
        self._prepare(rows, near=near, far=far)
        self._uniform = self._combine(
            self._potentials(np.ones(mesh.n_cells))
        )
        self.geometric_factor = find_factor(
            survey, self._uniform, self._water
        )
        if exact and self._is_rough():
            # Twice the cells tell how far this mesh is from the
            # voltages of a uniform ground, and so do four times:
            # the error falls with the square of the cells.
            fine = SectionSolver(mesh.halved(), survey, exact=False)
            best = fine._uniform + (fine._uniform - self._uniform) / 3
            self.geometric_factor = 1 / best

    def _is_rough(self) -> bool:
        """If the cells are too large for the voltages.

        It is so in a borehole through a slope, whose cells are
        inclined, and where the water ends.
        """
        if self._water:
            return bool(self._water.dry.any())
        height = self.survey.electrodes["elevation"].to_numpy()
        ground = height + self.survey.depth
        return self.survey.buried and np.ptp(ground) > 0

    def _prepare(self, rows: NDArray, near: float, far: float) -> None:
        """Keep what depends only on the mesh and on the points.

        ``rows`` are the levels of the points in the mesh. ``near``
        and ``far`` are the shortest and longest distances (m).
        """
        mesh = self._water or self.mesh
        # The rows and the cells of the water come first.
        more = mesh.shape[0] - self.mesh.shape[0]
        self._first = mesh.n_cells - self.mesh.n_cells
        self._levels = rows = rows + more
        self._nodes = rows * len(mesh.x) + self._sources
        down, columns = mesh.shape
        first = np.arange(down)[:, None] * (columns + 1)
        corner = (first + np.arange(columns)).ravel()
        self._corners = corner[:, None] + np.array(
            [0, 1, columns + 1, columns + 2]
        )
        self._stiff, self._mass = _elements(mesh.nodes[self._corners])
        if self._beside:
            self._waves, self._weights = self._beside.transform()
        else:
            self._waves, self._weights = _transform(near, far)
        middle = mesh.x[self._sources].mean()
        self._edges = _outer_edges(mesh, middle)

    def response(self, resistivity: NDArray) -> NDArray:
        """Return the apparent resistivity of each measurement."""
        table = self._potentials(1 / resistivity, self._current())
        # The error of the mesh is nearly the same over a uniform
        # ground, so it cancels.
        return self._combine(table) / self._uniform

    def sensitivity(
        self, resistivity: NDArray, blocks: NDArray | None = None
    ) -> tuple[NDArray, NDArray]:
        """Return the response and its derivatives.

        Parameters
        ----------
        resistivity : ndarray of shape (n_cells,)
            Real or complex.
        blocks : ndarray of int of shape (n_cells,), optional
            Block of each cell, from 0. By default, each cell is one.

        Returns
        -------
        response : ndarray of shape (n_data,)
            Apparent resistivity.
        derivatives : ndarray of shape (n_data, n_blocks)
            Change of the logarithm of the response for a change of
            the logarithm of the resistivity in each block. Each row
            has a sum of 1, or less under water: the water is known,
            and has no column.
        """
        current = 1 / resistivity
        if blocks is None:
            blocks = np.arange(self.mesh.n_cells)
        order = np.argsort(blocks, kind="stable")
        ends = np.cumsum(np.bincount(blocks))
        size = len(self._sources)
        corners = self._corners[self._first :][order]
        element_of = current[order]
        change = np.zeros(
            (len(ends), self._links.count), current.dtype
        )
        table, groups = 0.0, self._links.groups
        for part, element, fields in self._solve(
            current, self._current()
        ):
            weights, sides = self._weights[part], self._sides(part)
            table = table + np.tensordot(
                weights * sides, fields[:, self._nodes], 1
            )
            element = (
                element[:, self._first :]
                * weights[:, None, None, None]
            )
            # Some blocks at a time, with all their waves together:
            # a few large products are faster than many small ones.
            cells = _CELLS // len(weights) + 1
            first = 0
            while first < len(ends):
                start = ends[first - 1] if first else 0
                last = max(
                    np.searchsorted(ends, start + cells, "right"),
                    first + 1,
                )
                here = slice(start, ends[last - 1])
                near = fields[:, corners[here]]
                push = (
                    element[:, order[here]]
                    * element_of[here, None, None]
                ) @ near
                near = near.swapaxes(0, 1)
                push = push.swapaxes(0, 1)
                # Change of the potential between each pair of
                # electrodes. For all the blocks, it would need much
                # more memory than the derivatives.
                pairs = np.zeros(
                    (last - first, self._links.size), current.dtype
                )
                for block in range(first, last):
                    one = slice(
                        (ends[block - 1] if block else 0) - start,
                        ends[block] - start,
                    )
                    left = near[one].reshape(-1, size).T
                    right = push[one].reshape(-1, size)
                    for k, some, probes, rows, where in groups:
                        times = right[:, some]
                        if self._beside:
                            wave = np.repeat(sides[k], 4)
                            wave = np.tile(wave, one.stop - one.start)
                            times = times * wave[:, None]
                        found = left[probes] @ times
                        pairs[block - first, rows] = found[where]
                change[first:last] += self._links.add(pairs)
                first = last
        voltage = self._combine(table)
        change = change.T
        change *= 2 / voltage[:, None]
        return voltage / self._uniform, change

    def _current(self) -> float:
        """Return the conductivity of the water (S/m)."""
        return 1 / self._water.resistivity if self._water else 1.0

    def _potentials(
        self, conductivity: NDArray, water: float = 1.0
    ) -> NDArray:
        """Return the potential at each electrode for each source.

        There is one table for each distance across the line.
        """
        return sum(
            np.tensordot(
                self._weights[some] * self._sides(some),
                fields[:, self._nodes],
                1,
            )
            for some, _, fields in self._solve(conductivity, water)
        )

    def _sides(self, some: slice) -> NDArray:
        """Return the part of some waves at each distance across."""
        waves = self._waves[some]
        if self._beside:
            return np.cos(np.outer(self._beside.sides, waves))
        return np.ones((1, len(waves)))

    def _solve(
        self, conductivity: NDArray, water: float
    ) -> Iterator[tuple[slice, NDArray, NDArray]]:
        """Yield some waves, their element matrices and fields."""
        conductivity = np.append(
            np.full(self._first, water), conductivity
        )
        nodes = self._corners.max() + 1
        size = nodes * len(self._sources) * conductivity.itemsize
        together = max(self._least, int(_MEMORY / size))
        for start in range(0, len(self._waves), together):
            some = slice(start, start + together)
            waves = self._waves[some]
            element = (
                self._stiff
                + waves[:, None, None, None] ** 2 * self._mass
            )
            for cells, pair, side, cosine, distance in self._edges:
                # The potential of a source fades like K0 far away.
                away = np.outer(waves, distance)
                leak = waves[:, None] * k1e(away) / k0e(away)
                leak *= cosine * side / 6
                for i in pair:
                    for j in pair:
                        element[:, cells, i, j] += leak * (
                            1 + (i == j)
                        )
            fields = self._sweep(element * conductivity[:, None, None])
            yield some, element, fields

    def _sweep(self, element: NDArray) -> NDArray:
        """Solve for all the waves and sources at once.

        A node depends only on its own column and on the two next to
        it. So the columns are eliminated one by one, from left to
        right, and found again from right to left.
        """
        rows, columns = (self._water or self.mesh).shape
        many, dtype = len(element), element.dtype
        element = element.reshape(many, rows, columns, 4, 4)
        shape = many, columns + 1, rows + 1, rows + 1
        own, next_to = np.zeros(shape, dtype), np.zeros(shape, dtype)
        line = np.arange(rows)
        for i in range(4):
            for j in range(4):
                part = element[..., i, j].transpose(0, 2, 1)
                up, left = line + i // 2, line + j // 2
                if i % 2 == j % 2:
                    where = slice(i % 2, columns + i % 2)
                    own[:, where, up, left] += part
                elif i % 2:
                    next_to[:, :columns, up, left] += part
        if self._water:
            self._water.join_dry(own, next_to)
        count = len(self._sources)
        push = np.zeros((many, columns + 1, rows + 1, count), dtype)
        push[:, self._sources, self._levels, np.arange(count)] = 0.5

        inverse = [np.linalg.inv(own[:, 0])]
        for k in range(1, columns + 1):
            link = next_to[:, k - 1]
            pull = link @ inverse[-1]
            push[:, k] -= pull @ push[:, k - 1]
            rest = own[:, k] - pull @ link.transpose(0, 2, 1)
            inverse.append(np.linalg.inv(rest))
        field = push
        field[:, columns] = inverse[-1] @ push[:, columns]
        for k in range(columns - 1, -1, -1):
            link = next_to[:, k].transpose(0, 2, 1)
            field[:, k] = inverse[k] @ (
                push[:, k] - link @ field[:, k + 1]
            )
        return field.transpose(0, 2, 1, 3).reshape(many, -1, count)

    def _combine(self, table: NDArray) -> NDArray:
        """Return the voltage of each measurement."""
        return self._links.combine(table)


class Beside:
    """Electrodes beside the line, for the inverse transform.

    The ground is the same across the line, so an electrode beside it
    has the field of the line, multiplied by ``cos(k * distance)`` for
    each wavenumber k.

    Parameters
    ----------
    survey : ElectricalSurvey
    columns, rows : ndarray of int
        Node of the mesh of each electrode, in the plane of the line.
    """

    def __init__(
        self, survey: ElectricalSurvey, columns: NDArray, rows: NDArray
    ) -> None:
        nodes, point = np.unique(
            np.column_stack([rows, columns]),
            axis=0,
            return_inverse=True,
        )
        #: Those that are needed: some electrodes share their node.
        self.points = nodes[:, 1], nodes[:, 0]
        point = point.ravel()
        place = survey.electrodes[["x", "elevation"]].to_numpy()
        far, aside = [], []
        parts = []
        for sign, pair, _ in survey._pairs():
            i, j = (survey.data[name].to_numpy() for name in pair)
            use = np.flatnonzero((i >= 0) & (j >= 0))
            i, j = i[use], j[use]
            along = np.linalg.norm(place[i] - place[j], axis=1)
            side = np.abs(survey.aside[i] - survey.aside[j]).round(6)
            self._check(survey, use, along, side)
            far.append(along)
            aside.append(side)
            parts.append((sign, use, point[j], point[i]))
        along, side = np.concatenate(far), np.concatenate(aside)
        self.sides, which = np.unique(side, return_inverse=True)
        ends = np.cumsum([len(one) for one in far])[:-1]
        which = np.split(which.ravel(), ends)
        self.links = Links(
            len(survey),
            [
                (sign, use, across, probe, source)
                for (sign, use, probe, source), across in zip(
                    parts, which, strict=True
                )
            ],
        )
        self.near = along.min()
        deep = 2 * survey.depth.max()
        self.far = float(np.hypot(along.max() + deep, side.max()))

    @staticmethod
    def _check(
        survey: ElectricalSurvey,
        use: NDArray,
        along: NDArray,
        side: NDArray,
    ) -> None:
        wrong = side > _ASIDE * along * (1 + 1e-9)
        if wrong.any():
            row = int(np.flatnonzero(wrong)[0])
            raise ValidationError(
                f"In measurement {use[row]}, two electrodes are "
                f"{side[row]:g} m apart across the line, but only "
                f"{along[row]:g} m along it. The section "
                f"needs {side[row] / _ASIDE:g} m or more along it."
            )

    def transform(self) -> tuple[NDArray, NDArray]:
        """Return wavenumbers and weights of the inverse transform.

        The farther the electrodes are from the line, the faster the
        cosine changes, so the more points it needs.
        """
        limit = 8 / self.near
        count = 4 + 6 * np.log10(max(self.far / self.near, 10))
        count += 0.6 * self.sides.max() * limit
        t, first = np.polynomial.legendre.leggauss(int(np.ceil(count)))
        t = (t + 1) / 2
        return limit * t**3, 3 / np.pi * limit * t**2 * first


class Links:
    """The potentials that the measurements need, and their sum.

    Parameters
    ----------
    count : int
        Number of measurements.
    parts : list of tuple
        For each pair of a current and a potential electrode: its
        sign, the measurements that have it, its distance across the
        line (a number), its probe and its source.
    """

    def __init__(self, count: int, parts: list[tuple]) -> None:
        self.count, self.parts = count, parts
        across, probe, source = (
            np.concatenate([part[i] for part in parts])
            for i in (2, 3, 4)
        )
        # The two can be exchanged: the potential is the same.
        ends = np.sort(np.column_stack([source, probe]), axis=1)
        table, which = np.unique(
            np.column_stack([ends, across]),
            axis=0,
            return_inverse=True,
        )
        cuts = np.cumsum([len(part[1]) for part in parts])[:-1]
        self._which = np.split(which.ravel(), cuts)
        self.size = len(table)
        source, probe, across = table.T
        # On a long line, an electrode works with its neighbors only.
        # So the products are made for some sources at a time, with
        # the probes that they need.
        self.groups = []
        wide = max(_TOGETHER, int((probe - source).max()) + 1)
        for start in range(0, int(source.max()) + 1, wide):
            for side in np.unique(across):
                here = (source >= start) & (source < start + wide)
                rows = np.flatnonzero(here & (across == side))
                if not len(rows):
                    continue
                low, high = probe[rows].min(), probe[rows].max() + 1
                self.groups.append(
                    (
                        side,
                        slice(start, start + wide),
                        slice(low, high),
                        rows,
                        (probe[rows] - low, source[rows] - start),
                    )
                )

    def combine(self, table: NDArray) -> NDArray:
        """Return the voltage of each measurement.

        ``table`` has the potentials for each distance across, at each
        probe (rows) and for each source (columns).
        """
        out = np.zeros((*table.shape[:-3], self.count), table.dtype)
        for sign, use, across, probe, source in self.parts:
            out[..., use] += sign * table[..., across, probe, source]
        return out

    def add(self, values: NDArray) -> NDArray:
        """Return the voltages, from the pairs of ``groups``."""
        out = np.zeros((len(values), self.count), values.dtype)
        for part, which in zip(self.parts, self._which, strict=True):
            every = len(which) == self.count
            use = slice(None) if every else part[1]
            out[:, use] += part[0] * values.take(which, axis=1)
        return out


def link(survey: ElectricalSurvey) -> Links:
    """Return the pairs of electrodes of a survey."""
    parts = []
    for sign, pair, _ in survey._pairs():
        i, j = (survey.data[name].to_numpy() for name in pair)
        use = np.flatnonzero((i >= 0) & (j >= 0))
        parts.append((sign, use, 0 * use, j[use], i[use]))
    return Links(len(survey), parts)


def find_electrodes(
    mesh: Mesh2D, survey: ElectricalSurvey
) -> tuple[NDArray, NDArray]:
    """Return the column and the level of each electrode."""
    place = survey.electrodes["x"].to_numpy()
    found = np.abs(mesh.x[:, None] - place).argmin(axis=0)
    off = np.abs(mesh.x[found] - place)
    if off.max() > 1e-6 * np.ptp(mesh.x):
        raise ValidationError(
            f"The electrode at {place[off.argmax()]:g} m is not "
            "on a node of the mesh. Use Mesh2D.from_survey."
        )
    under = survey.depth
    rows = np.abs(mesh.depth[:, None] - under).argmin(axis=0)
    off = np.abs(mesh.depth[rows] - under)
    if off.max() > 1e-6 * np.ptp(mesh.x) or (
        mesh.deep is not None and under.any()
    ):
        raise ValidationError(
            f"The electrode {under[off.argmax()]:g} m deep is not "
            "on a row of the mesh. Use Mesh2D.from_survey."
        )
    return found, rows


class Wet:
    """The mesh of the ground, with rows of water over it.

    The water has the same columns as the ground, and its own rows
    between the bottom and its surface. On dry ground these rows have
    no thickness: their nodes are the one of the ground.

    Parameters
    ----------
    mesh : Mesh2D
        The ground, with the bottom of the water as its surface.
    resistivity : float
        That of the water (ohm.m).
    thickness : ndarray
        Of the water, at each ``x`` of the mesh (m).
    """

    def __init__(
        self, mesh: Mesh2D, resistivity: float, thickness: NDArray
    ) -> None:
        self.resistivity = resistivity
        self.x, self.elevation = mesh.x, mesh.elevation
        self.dry = thickness <= 0
        # The potential changes fast around the electrodes, so the
        # cells are small near the bottom.
        most, step = thickness.max(), mesh.depth[1]
        rows = np.log1p((_HIGHER - 1) * most / step)
        count = max(2, int(np.ceil(rows / np.log(_HIGHER))))
        over = np.cumsum(_HIGHER ** np.arange(count))[::-1]
        height = np.outer(over / over[0], thickness) + mesh.elevation
        water = np.column_stack(
            [np.tile(mesh.x, count), height.ravel()]
        )
        self.count = count
        self.nodes = np.vstack([water, mesh.nodes])
        self.shape = mesh.shape[0] + count, mesh.shape[1]
        self.n_cells = self.shape[0] * self.shape[1]

    def join_dry(self, own: NDArray, next_to: NDArray) -> None:
        """Give the equations of the water to the ground, where dry.

        ``own`` has the links between the nodes of each column, and
        ``next_to`` those with the next column, whose nodes are its
        rows.
        """
        top = self.count
        line = np.arange(top)

        def join(part: NDArray) -> None:
            part[:, top] += part[:, :top].sum(axis=1)
            part[:, :top] = 0

        for k in np.flatnonzero(self.dry):
            turned = own[:, k].swapaxes(1, 2)
            join(own[:, k])
            join(turned)
            own[:, k, line, line] = 1
            join(next_to[:, k].swapaxes(1, 2))
            if k:
                join(next_to[:, k - 1])


def add_water(mesh: Mesh2D, survey: ElectricalSurvey) -> Wet | None:
    """Return the mesh with the water of the survey, if any."""
    if survey.water is None:
        return None
    thickness = survey.water.depth(mesh.x, mesh.elevation)
    # The errors of the numbers are not water.
    thickness[thickness < 1e-6 * mesh.depth[1]] = 0
    if not thickness.any():
        return None
    return Wet(mesh, survey.water.resistivity, thickness)


def find_factor(
    survey: ElectricalSurvey,
    uniform: NDArray,
    water: Wet | None = None,
) -> NDArray:
    """Return the geometric factors, from the voltages over 1 ohm.m."""
    if water is not None:
        if water.dry.any():
            return 1 / uniform
        return survey.water.geometric_factor(survey)
    # On flat ground the exact response of a uniform earth is known.
    # Elsewhere the mesh gives it.
    flat = np.ptp(survey.electrodes["elevation"] + survey.depth) == 0
    return survey.geometric_factor if flat else 1 / uniform


def combine(survey: ElectricalSurvey, table: NDArray) -> NDArray:
    """Return the voltage of each measurement.

    ``table`` has the potential at each electrode (rows) for each
    source (columns). It can also be a series of such tables.
    """
    # A last row and column of zeros for the far electrodes.
    more = [(0, 0)] * (table.ndim - 2) + [(0, 1), (0, 1)]
    table = np.pad(table, more)
    a, b, m, n = survey.data[list("abmn")].to_numpy().T
    return (
        table[..., m, a]
        - table[..., n, a]
        - table[..., m, b]
        + table[..., n, b]
    )


@register(
    "ert.forward",
    summary="Response of a 2D section with topography",
    status="experimental",
    assumptions=(
        "The ground does not change across the line.",
        "Electrodes are points on the ground, dry or under water, "
        "or in boreholes that do not guide the current.",
    ),
    reference=Reference(
        authors=("Dey, A.", "Morrison, H. F."),
        year=1979,
        title=(
            "Resistivity modelling for arbitrarily shaped "
            "two-dimensional structures"
        ),
        journal="Geophysical Prospecting",
        volume="27",
        pages="106-136",
        doi="10.1111/j.1365-2478.1979.tb00961.x",
    ),
)
@with_docs(SHARED_DOCS)
class Ground2D:
    """A section of the ground whose resistivity is known.

    Parameters
    ----------
    mesh : Mesh2D
        The cells.
    resistivity : float or array-like
        Resistivity of each cell (ohm.m).
    phase : float or array-like, optional
        Phase of the resistivity of each cell (mrad), negative for a
        polarized ground, as in :class:`~watex.petrophysics.ColeCole`.
        With it, the response is computed with complex values.
    chargeability : float or array-like, optional
        Chargeability of each cell (mV/V), from 0 to 1000, for a
        survey in the time domain. Give a phase or a chargeability,
        not both.

    Examples
    --------
    >>> import watex as wx
    >>> survey = wx.make_survey(n_electrodes=16, separations=[1, 2])
    >>> mesh = wx.Mesh2D.from_survey(survey)
    >>> rho = mesh.fill(100)
    >>> rho[mesh.box(x=(30, 45), depth=(2, 10))] = 10
    >>> ground = wx.Ground2D(mesh, rho)
    >>> measured = ground.simulate(survey, noise=0.02, random_state=0)
    >>> bool(measured.data["resistivity"].min() < 60)
    True
    """

    def __init__(
        self,
        mesh: Mesh2D,
        resistivity: ArrayLike,
        phase: ArrayLike | None = None,
        chargeability: ArrayLike | None = None,
    ) -> None:
        self.mesh = mesh
        self.resistivity = _cells(mesh, resistivity, "resistivity")
        if (self.resistivity <= 0).any():
            raise ValidationError("`resistivity` must be more than 0.")
        self.phase = (
            None if phase is None else _cells(mesh, phase, "phase")
        )
        self.chargeability = None
        if chargeability is not None:
            if phase is not None:
                raise ValidationError(
                    "Give `phase` or `chargeability`, not both."
                )
            part = _cells(mesh, chargeability, "chargeability")
            if (part < 0).any() or (part >= 1000).any():
                raise ValidationError(
                    "`chargeability` must be from 0 to 1000 mV/V."
                )
            self.chargeability = part

    @with_docs(SHARED_DOCS)
    def response(
        self, survey: ElectricalSurvey, *, solver: str = "watex"
    ) -> NDArray:
        """Return the apparent resistivity that would be measured.

        Parameters
        ----------
        survey : ElectricalSurvey
            Where to measure.
        %(solver)s Only the solver of WATex accepts a phase.

        Returns
        -------
        ndarray of shape (n_data,)
            In ohm.m, corrected for the topography. Complex if the
            ground has a phase.
        """
        if self.phase is not None and solver != "watex":
            raise ValidationError(
                "Only solver='watex' computes the phase."
            )
        from ._adapters import make_solver

        return self._respond(make_solver(solver, self.mesh, survey))

    def _respond(self, solver: SectionSolver) -> NDArray:
        rho = self.resistivity
        if self.phase is not None:
            rho = rho * np.exp(1e-3j * self.phase)
        return solver.response(rho)

    @with_docs(SHARED_DOCS)
    @validate_params(
        {
            "noise": NOT_NEGATIVE,
            "phase_noise": NOT_NEGATIVE,
            "chargeability_noise": NOT_NEGATIVE,
            "random_state": SEED,
        }
    )
    def simulate(
        self,
        survey: ElectricalSurvey,
        *,
        noise: float = 0.03,
        phase_noise: float = 0.5,
        chargeability_noise: float = 0.5,
        random_state: Any = None,
    ) -> ElectricalSurvey:
        """Return the survey with simulated measurements.

        Parameters
        ----------
        survey : ElectricalSurvey
            Where to measure.
        noise : float, default=0.03
            Usual error of the resistivity, as a part of its value.
        phase_noise : float, default=0.5
            Usual error of the phase (mrad), if the ground has one.
        chargeability_noise : float, default=0.5
            Usual error of the chargeability (mV/V), if the ground has
            one.
        %(random_state)s

        Returns
        -------
        ElectricalSurvey
        """
        if min(noise, phase_noise, chargeability_noise) < 0:
            raise ValidationError("The noise can not be negative.")
        solver = SectionSolver(self.mesh, survey)
        exact = self._respond(solver)
        rng = check_random_state(random_state)
        size = np.real(exact) if self.phase is None else np.abs(exact)
        error = noise * rng.standard_normal(len(size))
        # An instrument measures the resistance. The usual factor turns
        # it into a resistivity that keeps the effect of the hills.
        values = {"resistance": size * (1 + error)}
        values["resistance"] /= solver.geometric_factor
        if noise > 0:
            values["error"] = np.full(len(size), noise)
        if self.phase is not None:
            values["phase"] = 1e3 * np.angle(exact)
            values["phase"] += phase_noise * rng.standard_normal(
                len(size)
            )
        if self.chargeability is not None:
            # At the start and the end of the current, a polarized
            # ground conducts better than under a steady current.
            part = 1 - self.chargeability / 1000
            instant = solver.response(self.resistivity * part)
            values["chargeability"] = 1000 * (1 - instant / exact)
            values["chargeability"] += (
                chargeability_noise * rng.standard_normal(len(size))
            )
        return survey.with_data(**values)

    @with_docs(SHARED_DOCS)
    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the resistivity.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        return self.mesh.plot(self.resistivity, ax)


def _cells(mesh: Mesh2D, values: ArrayLike, name: str) -> NDArray:
    out = np.asarray(values, dtype=float)
    if out.ndim and out.shape != (mesh.n_cells,):
        raise ValidationError(
            f"`{name}` needs one value, or {mesh.n_cells}: one for "
            f"each cell. Got an array of shape {out.shape}."
        )
    if not np.isfinite(out).all():
        raise ValidationError(
            f"`{name}` has missing or infinite values."
        )
    return np.broadcast_to(out, (mesh.n_cells,)).copy()


def _elements(corner: NDArray) -> tuple[NDArray, NDArray]:
    """Return the stiffness and mass matrices of each cell."""
    stiff = np.zeros((len(corner), 4, 4))
    mass = np.zeros_like(stiff)
    for nodes in _TRIANGLES:
        x, z = corner[:, nodes].transpose(2, 0, 1)
        across = np.roll(z, -1, axis=1) - np.roll(z, 1, axis=1)
        down = np.roll(x, 1, axis=1) - np.roll(x, -1, axis=1)
        area = np.abs((x * across).sum(axis=1)) / 2
        # Where the water ends, a cell has only one of its triangles.
        flat = area <= 1e-12 * area.max()
        slopes = (
            across[:, :, None] * across[:, None]
            + down[:, :, None] * down[:, None]
        )
        part = np.ix_(range(len(corner)), nodes, nodes)
        # Each cell is counted twice, once for each way to cut it.
        size = np.where(flat, np.inf, 8 * area)
        stiff[part] += slopes / size[:, None, None]
        mass[part] += area[:, None, None] * (1 + np.eye(3)) / 24
    return stiff, mass


def _outer_edges(
    mesh: Mesh2D | Wet, middle: float
) -> list[tuple[NDArray, tuple[int, int], NDArray, NDArray, NDArray]]:
    """Return the cells, corners and geometry of the buried limits."""
    cells = np.arange(mesh.n_cells).reshape(mesh.shape)
    corner = mesh.nodes.reshape(-1, len(mesh.x), 2)
    ground = np.interp(middle, mesh.x, mesh.elevation)
    out = []
    for some, pair, line, sign in (
        (cells[:, 0], (0, 2), corner[:, 0], -1),
        (cells[:, -1], (1, 3), corner[:, -1], 1),
        (cells[-1], (2, 3), corner[-1], 1),
    ):
        side = np.diff(line, axis=0)
        # Water has no side where the ends of the mesh are dry.
        size = np.linalg.norm(side, axis=1)
        real = size > 0
        some, side, size = some[real], side[real], size[real]
        # The normal points out of the mesh.
        normal = np.column_stack([-side[:, 1], side[:, 0]])
        if pair == (2, 3):
            normal = -np.abs(normal) * [0, 1] - normal * [1, 0]
        else:
            normal = np.abs(normal) * [sign, 0]
        away = ((line[1:] + line[:-1]) / 2)[real] - [middle, ground]
        distance = np.linalg.norm(away, axis=1)
        cosine = (away * normal).sum(axis=1) / size / distance
        out.append((some, pair, size, cosine, distance))
    return out


def _transform(near: float, far: float) -> tuple[NDArray, NDArray]:
    """Return wavenumbers and weights of the inverse transform.

    Gauss-Legendre points up to ``limit``, closer to each other near 0
    where the integral is steep, then Gauss-Laguerre points. All the
    weights are positive. Weights fitted on a uniform ground are not,
    and gave errors of 4% over a conductive layer.
    """
    limit = 0.5 / near
    count = 2 + int(np.ceil(6 * np.log10(max(far / near, 10))))
    t, first = np.polynomial.legendre.leggauss(count)
    t = (t + 1) / 2
    u, last = np.polynomial.laguerre.laggauss(4)
    wave = np.concatenate([limit * t**3, limit * (u + 1)])
    weight = np.concatenate(
        [1.5 * limit * t**2 * first, limit * np.exp(u) * last]
    )
    return wave, 2 / np.pi * weight
