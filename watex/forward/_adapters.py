"""Solvers of other packages, behind the same methods as ours."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..mesh import Mesh2D
from ..survey import ElectricalSurvey
from ..utils.optional import import_optional
from ..utils.validation import check_option
from ._section import (
    SectionSolver,
    add_water,
    combine,
    find_electrodes,
    find_factor,
)

__all__ = ["SOLVERS", "make_solver"]


class _OtherSolver(ABC):
    """Same results as :class:`SectionSolver`, from another package.

    It uses the mesh of WATex, so blocks, plots and inversion do not
    change.
    """

    def __init__(self, mesh: Mesh2D, survey: ElectricalSurvey) -> None:
        self.mesh, self.survey = mesh, survey
        self._sources, _ = find_electrodes(mesh, survey)
        self._each = np.arange(mesh.n_cells)
        self._ready: dict[bytes, Any] = {}
        self._uniform = self._voltage(np.ones(mesh.n_cells))
        self.geometric_factor = find_factor(survey, self._uniform)

    def __getstate__(self) -> dict[str, Any]:
        # The objects of these packages can not be copied or saved.
        return {**vars(self), "_ready": {}}

    def response(self, resistivity: NDArray) -> NDArray:
        """Return the apparent resistivity of each measurement."""
        return self._voltage(resistivity) / self._uniform

    def sensitivity(
        self, resistivity: NDArray, blocks: NDArray | None = None
    ) -> tuple[NDArray, NDArray]:
        """Return the response and its derivatives."""
        if blocks is None:
            blocks = self._each
        first = np.unique(blocks, return_index=True)[1]
        value = resistivity[first]
        if not np.array_equal(value[blocks], resistivity):
            # These packages know one value for each block only.
            response, change = self.sensitivity(resistivity)
            join = sp.csr_matrix(
                (np.ones(len(blocks)), (self._each, blocks))
            )
            return response, change @ join
        voltage, slope = self._derive(value, blocks)
        change = slope * value / voltage[:, None]
        return voltage / self._uniform, change

    def _prepared(self, blocks: NDArray) -> Any:
        """Return what the package needs, made once for each use."""
        key = blocks.tobytes()
        if key not in self._ready:
            # One for the response, one for the derivatives.
            while len(self._ready) > 1:
                self._ready.pop(next(iter(self._ready)))
            with warnings.catch_warnings():
                # Advice about faster packages.
                warnings.simplefilter("ignore")
                self._ready[key] = self._prepare(blocks)
        return self._ready[key]

    @abstractmethod
    def _prepare(self, blocks: NDArray) -> Any:
        """Make the objects of the package."""

    @abstractmethod
    def _voltage(self, resistivity: NDArray) -> NDArray:
        """Return the voltage of each measurement for 1 A."""

    @abstractmethod
    def _derive(
        self, value: NDArray, blocks: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Return the voltages and their slopes for each block."""


class GimliSolver(_OtherSolver):
    """The finite elements of pyGIMLi."""

    def _prepare(self, blocks: NDArray) -> tuple[Any, ...]:
        pg = _import_quietly("pygimli", 'solver="pygimli"')
        mesh = _gimli_mesh(pg, self.mesh, blocks)
        data = pg.DataContainerERT()
        place = self.survey.electrodes[["x", "elevation"]]
        for point in place.to_numpy(dtype=float):
            data.createSensor(list(point))
        size = len(self.survey)
        data.resize(size)
        for name in "abmn":
            data.set(
                name, self.survey.data[name].to_numpy(dtype=float)
            )
        # With a factor of 1, the results are voltages.
        data.set("k", np.ones(size))
        data.markValid(np.arange(size))
        core = pg.core.DCMultiElectrodeModelling(False)
        core.setData(data)
        core.setMesh(mesh, True)
        # The core does not keep the data and the mesh alive.
        return pg, core, data, mesh

    def _voltage(self, resistivity: NDArray) -> NDArray:
        pg, core, *_ = self._prepared(self._each)
        return np.array(core.response(pg.Vector(resistivity)))

    def _derive(
        self, value: NDArray, blocks: NDArray
    ) -> tuple[NDArray, NDArray]:
        pg, core, *_ = self._prepared(blocks)
        model = pg.Vector(value)
        voltage = np.array(core.response(model))
        core.createJacobian(model)
        return voltage, pg.utils.gmat2numpy(core.jacobian())


class SimpegSolver(_OtherSolver):
    """The finite volumes of SimPEG."""

    def _prepare(self, blocks: NDArray) -> Any:
        purpose = 'solver="simpeg"'
        _import_quietly("simpeg", purpose)
        dc = _import_quietly(
            "simpeg.electromagnetics.static.resistivity", purpose
        )
        maps = _import_quietly("simpeg.maps", purpose)
        utils = _import_quietly("simpeg.utils", purpose)
        place = self.survey.electrodes[["x", "elevation"]]
        place = place.to_numpy(dtype=float)
        # One source at each electrode, measured at all of them.
        sources = [
            dc.sources.Pole(
                [dc.receivers.Pole(place, data_type="volt")], point
            )
            for point in place
        ]
        join = sp.csr_matrix(
            (np.ones(len(blocks)), (self._each, blocks))
        )
        return dc.Simulation2DNodal(
            _simpeg_mesh(self.mesh),
            survey=dc.Survey(sources),
            rhoMap=maps.LinearMap(join[self._upward()]),
            solver=utils.get_default_solver(),
        )

    def _upward(self) -> NDArray:
        """Return the cells from the bottom to the ground."""
        return self._each.reshape(self.mesh.shape)[::-1].ravel()

    def _table(self, values: NDArray) -> NDArray:
        """Put the measurements last, after sources and receivers."""
        size = len(self._sources)
        values = np.asarray(values).reshape(size, size, -1)
        return values.transpose(2, 1, 0)

    def _voltage(self, resistivity: NDArray) -> NDArray:
        simulation = self._prepared(self._each)
        table = self._table(simulation.dpred(resistivity))
        return combine(self.survey, table[0])

    def _derive(
        self, value: NDArray, blocks: NDArray
    ) -> tuple[NDArray, NDArray]:
        simulation = self._prepared(blocks)
        fields = simulation.fields(value)
        table = self._table(simulation.dpred(value, f=fields))
        slopes = self._table(simulation.getJ(value, f=fields))
        return combine(self.survey, table[0]), np.stack(
            [combine(self.survey, part) for part in slopes], axis=1
        )


_SOLVERS = {
    "watex": SectionSolver,
    "pygimli": GimliSolver,
    "simpeg": SimpegSolver,
}

#: Names of the solvers.
SOLVERS = tuple(_SOLVERS)


def make_solver(
    name: str, mesh: Mesh2D, survey: ElectricalSurvey
) -> SectionSolver | _OtherSolver:
    """Return the solver with this name for a mesh and a survey.

    Parameters
    ----------
    name : {"watex", "pygimli", "simpeg"}
        The last two need their package.
    mesh : Mesh2D
        As :meth:`~watex.Mesh2D.from_survey` makes it.
    survey : ElectricalSurvey
        Its values are not used.

    Returns
    -------
    object
        With the methods ``response`` and ``sensitivity`` of
        :class:`~watex.forward.SectionSolver`.
    """
    check_option(name, SOLVERS, "solver")
    if name != "watex" and add_water(mesh, survey) is not None:
        raise ValidationError(
            f"solver={name!r} does not calculate electrodes under "
            "water. Use solver='watex'."
        )
    if name != "watex" and survey.beside:
        raise ValidationError(
            f"solver={name!r} does not calculate electrodes beside "
            "the line. Use solver='watex'."
        )
    if name == "simpeg" and survey.buried:
        raise ValidationError(
            "solver='simpeg' does not calculate electrodes in "
            "boreholes. Use solver='watex'."
        )
    return _SOLVERS[name](mesh, survey)


def _import_quietly(name: str, purpose: str) -> Any:
    with warnings.catch_warnings():
        # Warnings about their own code are of no use here.
        warnings.simplefilter("ignore")
        return import_optional(name, purpose=purpose)


def _gimli_mesh(pg: Any, mesh: Mesh2D, blocks: NDArray) -> Any:
    out = pg.Mesh(2)
    nodes = [out.createNode(pg.Pos(*point)) for point in mesh.nodes]
    rows, columns = mesh.shape
    first = np.arange(rows)[:, None] * (columns + 1)
    corner = (first + np.arange(columns)).ravel()
    under = columns + 1
    for k, block in zip(corner, blocks, strict=True):
        out.createQuadrangle(
            nodes[k],
            nodes[k + under],
            nodes[k + under + 1],
            nodes[k + 1],
            int(block),
        )
    out.createNeighborInfos()
    for side in out.boundaries():
        if side.leftCell() is None or side.rightCell() is None:
            ground = max(side.node(0).id(), side.node(1).id())
            # No current passes the ground surface. It fades on the
            # other sides.
            side.setMarker(-1 if ground <= columns else -2)
    return out


def _simpeg_mesh(mesh: Mesh2D) -> Any:
    discretize = _import_quietly("discretize", 'solver="simpeg"')

    class FollowsGround(discretize.CurvilinearMesh):
        """A mesh whose electrodes are on its nodes."""

        def get_interpolation_matrix(
            self, loc: NDArray, *args: Any, **kwargs: Any
        ) -> sp.csr_matrix:
            apart = np.atleast_2d(loc)[:, None] - self.nodes
            node = (apart**2).sum(axis=2).argmin(axis=1)
            line = np.arange(len(node))
            return sp.csr_matrix(
                (np.ones(len(node)), (line, node)),
                shape=(len(node), self.n_nodes),
            )

    # Its nodes go upward.
    shape = len(mesh.depth), len(mesh.x), 2
    nodes = mesh.nodes.reshape(shape)[::-1]
    return FollowsGround([nodes[..., 0].T, nodes[..., 1].T])
