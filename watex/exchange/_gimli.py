from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ..api.typing import SurveyLike
from ..compat.sklearn import (
    FRACTION,
    StrOptions,
    validate_params,
)
from ..exceptions import SurveyError, ValidationError, WatexWarning
from ..forward import Ground2D
from ..forward._adapters import _gimli_mesh, _import_quietly
from ..io._ert import _is_height, line_of, read_ground
from ..io._ert3d import site_of
from ..io._objects import is_gimli, read_object
from ..io._write import electrode_points, ground_points, tell_lost
from ..mesh import Mesh2D
from ..survey import ElectricalSurvey, SiteSurvey
from ..survey._survey import POLES
from ._model import (
    as_model,
    block_nodes,
    check_values,
    is_survey,
    make_ground,
    nearest,
)

# Numbers that pyGIMLi gives to the ground around, which it does not
# change, and to the part that it studies.
_AROUND, _STUDIED = 1, 2


@validate_params({"error": FRACTION})
def to_pygimli(data: Any, *, error: float = 0.03) -> Any:
    """Give a survey or a model to pyGIMLi.

    Parameters
    ----------
    data : ElectricalSurvey, SiteSurvey, ERT, IP, ERT3D, Ground2D, \
Mesh2D or GroundBlock
        What to give. For the measurements of a fitted object, give
        its ``survey_``.
    error : float, default=0.03
        Error of the measurements, as a part of their value, when the
        survey does not know it. pyGIMLi needs one.

    Returns
    -------
    pygimli.DataContainerERT or pygimli.Mesh
        For a survey, a container with the resistances ``r``, the
        geometric factors ``k``, the apparent resistivities ``rhoa``,
        the errors ``err``, and ``ip``: the chargeability (mV/V), or
        minus the phase (mrad). Give it to ``ERTManager``.
        For a model, a mesh whose cells have their ``resistivity``
        and, if they are known, ``chargeability``, ``phase`` and
        ``coverage``. The ground around the survey has the marker 1,
        and the studied part the marker 2, as in the meshes of
        pyGIMLi.

    See Also
    --------
    from_pygimli : The way back.
    write_ert : Write a file (``.ohm``) that pyGIMLi reads.

    Examples
    --------
    >>> import watex as wx
    >>> line = wx.read_ert("line.dat")  # doctest: +SKIP
    >>> data = wx.to_pygimli(line)  # doctest: +SKIP
    >>> from pygimli.physics import ert  # doctest: +SKIP
    >>> manager = ert.ERTManager(data)  # doctest: +SKIP
    >>> manager.invert()  # doctest: +SKIP
    """
    pg = _import_quietly("pygimli", "to_pygimli")
    if is_survey(data):
        return _make_container(pg, data, error)
    mesh, values = as_model(data)
    if isinstance(mesh, Mesh2D):
        out = _gimli_mesh(pg, mesh, np.zeros(mesh.n_cells))
        marker = np.where(mesh.inside, _STUDIED, _AROUND)
    else:
        out, good = _block_mesh(pg, block_nodes(mesh), values)
        values = {name: value[good] for name, value in values.items()}
        marker = np.full(out.cellCount(), _STUDIED)
    out.setCellMarkers([int(one) for one in marker])
    for name, value in values.items():
        out[name] = value
    return out


def _make_container(
    pg: Any, survey: ElectricalSurvey | SiteSurvey, error: float
) -> Any:
    tell_lost(survey, "A container of pyGIMLi")
    data = pg.DataContainerERT()
    points = electrode_points(survey)
    if points.shape[1] == 2:
        # A line has its elevation in z, as in the files.
        points = np.insert(points, 1, 0.0, axis=1)
    for point in points:
        # Never joined with another one: the numbers would change.
        data.createSensor(pg.Pos(*point), 0.0)
    if data.sensorCount() != len(points):
        raise SurveyError(
            "Two electrodes of this survey are at the same place."
        )
    more = ground_points(survey)
    for point in more:
        if len(point) == 2:
            point = np.insert(point, 1, 0.0)
        data.addAdditionalPoint(pg.Pos(*point))
    table = survey.data
    data.resize(len(table))
    for name in POLES:
        data.set(name, table[name].to_numpy(float))
    factor = survey.geometric_factor
    good = np.isfinite(factor)
    data.set("k", np.where(good, factor, 0.0))
    data.set("valid", good.astype(float))
    if not good.all():
        warnings.warn(
            f"{(~good).sum()} measurement(s) have no apparent "
            "resistivity. They are marked as not valid.",
            WatexWarning,
            stacklevel=4,
        )
    if "resistance" not in table:
        return data
    data.set("r", table["resistance"].to_numpy(float))
    data.set(
        "rhoa", np.where(good, table["resistivity"], 0.0).astype(float)
    )
    size = np.full(len(table), error)
    if "error" in table:
        size = table["error"].to_numpy(float)
    data.set("err", size)
    for name, sign in (("chargeability", 1), ("phase", -1)):
        if name in table:
            data.set("ip", sign * table[name].to_numpy(float))
            if f"{name}_error" in table:
                data.set(
                    "iperr", table[f"{name}_error"].to_numpy(float)
                )
            break
    return data


def _block_mesh(pg: Any, nodes: Any, values: Any) -> tuple[Any, Any]:
    """Return the cells of a block that have a value."""
    layers, north, east = (n - 1 for n in nodes.shape[:3])
    good = np.flatnonzero(np.isfinite(values["resistivity"]))
    k, j, i = np.unravel_index(good, (layers, north, east))
    number = np.arange(nodes[..., 0].size).reshape(nodes.shape[:3])
    # The bottom of the cell, then its top.
    corner = np.column_stack(
        [
            number[k + down, j + v, i + u]
            for down in (1, 0)
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))
        ]
    )
    used, corner = np.unique(corner, return_inverse=True)
    corner = corner.reshape(-1, 8)
    out = pg.Mesh(3)
    for point in nodes.reshape(-1, 3)[used]:
        out.createNode(pg.Pos(*point))
    for cell in corner:
        out.createCell([int(n) for n in cell])
    out.createNeighborInfos()
    return out, good


@validate_params(
    {"ip": [StrOptions({"phase", "chargeability"})]},
)
def from_pygimli(
    data: Any,
    *,
    like: Any = None,
    ip: str = "phase",
    topography: SurveyLike | None = None,
) -> ElectricalSurvey | SiteSurvey | Ground2D:
    """Take a survey or a model of pyGIMLi.

    Parameters
    ----------
    data : pygimli.DataContainerERT, ERTManager or pygimli.Mesh
        A container gives a survey. A manager after its inversion, or
        a 2D mesh whose cells have a ``resistivity``, gives the
        ground that it found.
    like : ElectricalSurvey, ERT, Ground2D or Mesh2D, optional
        For a model, what has the cells to use. By default, those
        that suit the survey of the manager.
    ip : {"phase", "chargeability"}, default="phase"
        What the column ``ip`` of a container is: minus the phase
        (mrad), or the chargeability (mV/V). pyGIMLi does not say it.
    topography : str, path-like or DataFrame, optional
        The ground over electrodes in boreholes, if the container
        does not give it: ``x`` and ``elevation`` (m).

    Returns
    -------
    ElectricalSurvey, SiteSurvey or Ground2D
        A line if all the electrodes are on one, else a site. Every
        method of WATex accepts them.

    See Also
    --------
    to_pygimli : The other way.
    read_ert, read_ert3d : They read a container too.

    Notes
    -----
    In some lines of pyGIMLi, the elevation is in ``y``. A container
    with only zeros in ``z``, and with one electrode at each ``x``, is
    taken for such a line. If it is a crooked line on a flat ground,
    use :func:`~watex.read_ert3d`.

    Examples
    --------
    >>> import watex as wx
    >>> line = wx.from_pygimli(manager.data)  # doctest: +SKIP
    >>> ground = wx.from_pygimli(manager)  # doctest: +SKIP
    >>> ground.plot()  # doctest: +SKIP
    """
    if not is_gimli(data):
        raise ValidationError(
            f"This is not an object of pyGIMLi: {type(data).__name__}."
        )
    if hasattr(type(data), "paraDomain"):
        try:
            model = np.asarray(data.paraModel(data.model), float)
        except Exception as error:
            # It has no other way to say that nothing was inverted.
            raise ValidationError(
                "This manager of pyGIMLi has no result yet. Call its "
                "`invert`, or give its `data`."
            ) from error
        if like is None:
            like = line_of(read_object(data, ip=ip), topography)
        # The cells of a region can share one value.
        return _read_mesh(
            data.paraDomain, {"resistivity": model}, like
        )
    if hasattr(data, "cellCount"):
        names = [n for n in ("resistivity", "chargeability", "phase")]
        known = set(data.dataKeys())
        if "resistivity" not in known:
            raise ValidationError(
                "The cells of this mesh have no 'resistivity'. Write "
                "it first: mesh['resistivity'] = values."
            )
        values = {n: np.asarray(data[n]) for n in names if n in known}
        if "phase" in values:
            values.pop("chargeability", None)
        return _read_mesh(data, values, like)
    found = read_object(data, ip=ip)
    places = found.places
    if np.ptp(places["y"]) and not _is_height(places):
        ground = None
        if topography is not None:
            raise ValidationError(
                "This is a site in 3D. Give its topography with "
                "read_ert3d(data, topography=...)."
            )
        return site_of(found, ground)
    return line_of(
        found, None if topography is None else read_ground(topography)
    )


def _read_mesh(mesh: Any, values: Any, like: Any) -> Ground2D:
    if mesh.dim() != 2:
        raise ValidationError(
            "Only the 2D meshes of pyGIMLi are read. For a volume, "
            "take its survey and invert it with ERT3D."
        )
    count = mesh.cellCount()
    values = {
        name: check_values(value, count, name)
        for name, value in values.items()
    }
    centers = np.array(
        [[c.x(), c.y()] for c in mesh.cellCenters()], dtype=float
    )
    near = nearest(centers)

    def find(place: Any) -> Any:
        import pygimli as pg

        out = near(place)
        for i, (x, z) in enumerate(place):
            cell = mesh.findCell(pg.Pos(x, z))
            if cell is not None:
                out[i] = cell.id()
        return out

    return make_ground(like, find, values)
