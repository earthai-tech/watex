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
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.special import k0e, k1e
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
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
        Its values are not used.
    """

    def __init__(self, mesh: Mesh2D, survey: ElectricalSurvey) -> None:
        self.mesh, self.survey = mesh, survey
        place = survey.electrodes["x"].to_numpy()
        self._sources = np.abs(mesh.x[:, None] - place).argmin(axis=0)
        off = np.abs(mesh.x[self._sources] - place)
        if off.max() > 1e-6 * np.ptp(mesh.x):
            raise ValidationError(
                f"The electrode at {place[off.argmax()]:g} m is not "
                "on a node of the mesh. Use Mesh2D.from_survey."
            )
        rows, columns = mesh.shape
        first = np.arange(rows)[:, None] * (columns + 1)
        corner = (first + np.arange(columns)).ravel()
        self._corners = corner[:, None] + np.array(
            [0, 1, columns + 1, columns + 2]
        )
        self._stiff, self._mass = _elements(mesh.nodes[self._corners])
        gaps = np.diff(place)
        self._waves, self._weights = _transform(
            gaps.min(), np.ptp(place)
        )
        self._edges = _outer_edges(mesh, place.mean())
        self._uniform = self._combine(
            self._potentials(np.ones(mesh.n_cells))
        )
        flat = np.ptp(survey.electrodes["elevation"]) == 0
        # On flat ground the exact response of a uniform earth is
        # known. Elsewhere the mesh gives it.
        self.geometric_factor = (
            survey.geometric_factor if flat else 1 / self._uniform
        )

    def response(self, resistivity: NDArray) -> NDArray:
        """Return the apparent resistivity of each measurement."""
        table = self._potentials(1 / resistivity)
        # The error of the mesh is nearly the same over a uniform
        # ground, so it cancels.
        return self._combine(table) / self._uniform

    def sensitivity(
        self, resistivity: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Return the response and its derivatives.

        Returns
        -------
        response : ndarray of shape (n_data,)
            Apparent resistivity.
        derivatives : ndarray of shape (n_data, n_cells)
            Change of the logarithm of the response for a change of
            the logarithm of the resistivity in each cell. Each row
            has a sum of 1.
        """
        current = 1 / resistivity
        a, b, m, n = self.survey.data[list("abmn")].to_numpy().T
        size = len(a), self.mesh.n_cells
        change = np.zeros(size, dtype=current.dtype)
        table = 0.0
        for weight, element, field in self._solve(current):
            table = table + weight * field[self._sources]
            # A last column of zeros stands for the far electrodes.
            near = np.pad(field, ((0, 0), (0, 1)))[self._corners]
            push = np.einsum("cij,cje->cie", element, near)
            change += weight * np.einsum(
                "cid,cid->dc",
                near[..., a] - near[..., b],
                push[..., m] - push[..., n],
                optimize=True,
            )
        voltage = self._combine(table)
        change *= 2 * current / voltage[:, None]
        return voltage / self._uniform, change

    def _potentials(self, conductivity: NDArray) -> NDArray:
        """Return the potential at each electrode for each source."""
        return sum(
            weight * field[self._sources]
            for weight, _, field in self._solve(conductivity)
        )

    def _solve(
        self, conductivity: NDArray
    ) -> Iterator[tuple[float, NDArray, NDArray]]:
        """Yield weight, element matrices and field of each wave."""
        n_nodes = len(self.mesh.x) * len(self.mesh.depth)
        rows = np.repeat(self._corners, 4, axis=1).ravel()
        columns = np.tile(self._corners, 4).ravel()
        push = np.zeros((n_nodes, len(self._sources)))
        push[self._sources, np.arange(len(self._sources))] = 0.5
        push = push.astype(conductivity.dtype)
        for wave, weight in zip(
            self._waves, self._weights, strict=True
        ):
            element = self._stiff + wave**2 * self._mass
            for cells, pair, size, cosine, distance in self._edges:
                # The potential of a source fades like K0 far away.
                fade = k1e(wave * distance) / k0e(wave * distance)
                leak = wave * fade * cosine * size / 6
                for i in pair:
                    for j in pair:
                        element[cells, i, j] += leak * (1 + (i == j))
            matrix = coo_matrix(
                (
                    (element * conductivity[:, None, None]).ravel(),
                    (rows, columns),
                ),
                shape=(n_nodes, n_nodes),
            ).tocsc()
            solver = splu(
                matrix,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
            yield weight, element, solver.solve(push)

    def _combine(self, table: NDArray) -> NDArray:
        """Return the voltage of each measurement."""
        # A last row and column of zeros for the far electrodes.
        table = np.pad(table, (0, 1))
        a, b, m, n = self.survey.data[list("abmn")].to_numpy().T
        return table[m, a] - table[n, a] - table[m, b] + table[n, b]


@register(
    "ert.forward",
    summary="Response of a 2D section with topography",
    status="experimental",
    assumptions=(
        "The ground does not change across the line.",
        "Electrodes are points on the surface.",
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
    ) -> None:
        self.mesh = mesh
        self.resistivity = _cells(mesh, resistivity, "resistivity")
        if (self.resistivity <= 0).any():
            raise ValidationError("`resistivity` must be more than 0.")
        self.phase = (
            None if phase is None else _cells(mesh, phase, "phase")
        )

    def response(self, survey: ElectricalSurvey) -> NDArray:
        """Return the apparent resistivity that would be measured.

        Parameters
        ----------
        survey : ElectricalSurvey
            Where to measure.

        Returns
        -------
        ndarray of shape (n_data,)
            In ohm.m. Complex if the ground has a phase.
        """
        rho = self.resistivity
        if self.phase is not None:
            rho = rho * np.exp(1e-3j * self.phase)
        return SectionSolver(self.mesh, survey).response(rho)

    @with_docs(SHARED_DOCS)
    def simulate(
        self,
        survey: ElectricalSurvey,
        *,
        noise: float = 0.03,
        phase_noise: float = 0.5,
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
        %(random_state)s

        Returns
        -------
        ElectricalSurvey
        """
        if noise < 0 or phase_noise < 0:
            raise ValidationError("The noise can not be negative.")
        exact = self.response(survey)
        rng = check_random_state(random_state)
        size = np.real(exact) if self.phase is None else np.abs(exact)
        error = noise * rng.standard_normal(len(size))
        values = {"resistivity": size * (1 + error)}
        if noise > 0:
            values["error"] = np.full(len(size), noise)
        if self.phase is not None:
            values["phase"] = 1e3 * np.angle(exact)
            values["phase"] += phase_noise * rng.standard_normal(
                len(size)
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
        slopes = (
            across[:, :, None] * across[:, None]
            + down[:, :, None] * down[:, None]
        )
        part = np.ix_(range(len(corner)), nodes, nodes)
        # Each cell is counted twice, once for each way to cut it.
        stiff[part] += slopes / (8 * area[:, None, None])
        mass[part] += area[:, None, None] * (1 + np.eye(3)) / 24
    return stiff, mass


def _outer_edges(
    mesh: Mesh2D, middle: float
) -> list[tuple[NDArray, tuple[int, int], NDArray, NDArray, NDArray]]:
    """Return the cells, corners and geometry of the buried limits."""
    cells = np.arange(mesh.n_cells).reshape(mesh.shape)
    corner = mesh.nodes.reshape(len(mesh.depth), len(mesh.x), 2)
    ground = np.interp(middle, mesh.x, mesh.elevation)
    out = []
    for some, pair, line, sign in (
        (cells[:, 0], (0, 2), corner[:, 0], -1),
        (cells[:, -1], (1, 3), corner[:, -1], 1),
        (cells[-1], (2, 3), corner[-1], 1),
    ):
        side = np.diff(line, axis=0)
        size = np.linalg.norm(side, axis=1)
        # The normal points out of the mesh.
        normal = np.column_stack([-side[:, 1], side[:, 0]])
        if pair == (2, 3):
            normal = -np.abs(normal) * [0, 1] - normal * [1, 0]
        else:
            normal = np.abs(normal) * [sign, 0]
        away = (line[1:] + line[:-1]) / 2 - [middle, ground]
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
