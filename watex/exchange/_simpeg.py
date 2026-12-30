from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ..api.typing import ArrayLike, NDArray, SurveyLike
from ..compat.sklearn import FRACTION, StrOptions, validate_params
from ..exceptions import SurveyError, ValidationError, WatexWarning
from ..forward import Ground2D
from ..forward._adapters import _import_quietly, _simpeg_mesh
from ..io._ert import line_of
from ..io._ert3d import site_of
from ..io._objects import is_simpeg, read_object
from ..io._ubc import group_sources
from ..io._write import electrode_points, tell_lost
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

_STATIC = "simpeg.electromagnetics.static.resistivity"


@validate_params(
    {
        "value": [StrOptions({"resistivity", "chargeability"})],
        "error": FRACTION,
    }
)
def to_simpeg(
    data: Any, *, value: str = "resistivity", error: float = 0.03
) -> Any:
    """Give a survey or a model to SimPEG.

    Parameters
    ----------
    data : ElectricalSurvey, SiteSurvey, ERT, IP, ERT3D, Ground2D, \
Mesh2D or GroundBlock
        What to give. For the measurements of a fitted object, give
        its ``survey_``.
    value : {"resistivity", "chargeability"}, default="resistivity"
        What to give of it. SimPEG keeps the two apart, so call this
        twice for a survey with IP.
    error : float, default=0.03
        Error of the voltages, as a part of their value, when the
        survey does not know it. Without an error, an inversion of
        SimPEG cannot start.

    Returns
    -------
    simpeg.data.Data, or tuple of discretize mesh and ndarray
        For a survey, its data: the voltages for 1 A (V), or the
        chargeabilities as a part of the voltage (V/V). The geometry
        is in ``survey``. SimPEG puts together the measurements of
        each current, so their order changes.
        For a model, ``(mesh, values)``: one value for each cell, in
        ohm.m or in V/V, and NaN where a block is empty. For a Mesh2D
        alone, only the mesh.

    See Also
    --------
    from_simpeg : The way back.
    write_ert : Write a file (``.obs``) that SimPEG reads.

    Examples
    --------
    >>> import watex as wx
    >>> line = wx.read_ert("line.dat")  # doctest: +SKIP
    >>> data = wx.to_simpeg(line)  # doctest: +SKIP
    >>> data.survey, data.dobs  # doctest: +SKIP
    >>> mesh, rho = wx.to_simpeg(wx.ERT().fit(line))  # doctest: +SKIP
    """
    if is_survey(data):
        return _make_data(data, value, error)
    mesh, values = as_model(data)
    if isinstance(mesh, Mesh2D):
        out = _simpeg_mesh(mesh)
        if not values:
            return out
        # The cells of this mesh go upward.
        order = np.arange(mesh.n_cells).reshape(mesh.shape)
        order = order[::-1].ravel()
    else:
        nodes = block_nodes(mesh)[::-1]
        discretize = _import_quietly("discretize", "to_simpeg")
        # East, north, then upward.
        axes = [nodes[..., i].transpose(2, 1, 0) for i in range(3)]
        out = discretize.CurvilinearMesh(axes)
        order = np.arange(np.prod(mesh.shape)).reshape(mesh.shape)
        order = order[::-1].ravel()
    if value not in values:
        raise ValidationError(f"This model has no {value}.")
    unit = 1000 if value == "chargeability" else 1
    return out, values[value][order] / unit


def _make_data(
    survey: ElectricalSurvey | SiteSurvey, value: str, error: float
) -> Any:
    _import_quietly("simpeg", "to_simpeg")
    dc = _import_quietly(_STATIC, "to_simpeg")
    make = _import_quietly("simpeg.data", "to_simpeg").Data
    table = survey.data
    polar = value == "chargeability"
    if polar and "chargeability" not in table:
        raise SurveyError(
            "This survey has no chargeability"
            + (
                ". SimPEG needs one, and this survey has a phase."
                if "phase" in table
                else "."
            )
        )
    tell_lost(survey, "The data of SimPEG")
    if not polar and {"chargeability", "phase"} & set(table):
        _tell_polar(table)
    points = electrode_points(survey)
    rows = table[list(POLES)].to_numpy()
    kind = "apparent_chargeability" if polar else "volt"
    sources, order = [], []
    for group in group_sources(rows):
        a, b = rows[group[0], :2]
        m, n = rows[group, 2:].T
        if n[0] < 0:
            probe = dc.receivers.Pole(points[m], data_type=kind)
        else:
            probe = dc.receivers.Dipole(
                points[m], points[n], data_type=kind
            )
        if b < 0:
            source = dc.sources.Pole([probe], points[a])
        else:
            source = dc.sources.Dipole([probe], points[a], points[b])
        sources.append(source)
        order.append(group)
    geometry = "general" if survey.buried else "surface"
    survey = dc.Survey(sources, survey_geometry=geometry)
    rows = np.concatenate(order)
    if polar:
        observed = table["chargeability"].to_numpy(float)[rows] / 1000
        if "chargeability_error" in table:
            size = table["chargeability_error"].to_numpy(float) / 1000
            return make(
                survey, observed, standard_deviation=size[rows]
            )
        return make(survey, observed, relative_error=error)
    if "resistance" not in table:
        return make(survey)
    size = np.full(len(table), error)
    if "error" in table:
        size = table["error"].to_numpy(float)
    return make(
        survey,
        table["resistance"].to_numpy(float)[rows],
        relative_error=size[rows],
    )


def _tell_polar(table: Any) -> None:
    if "chargeability" in table:
        text = "Give it with a second call, value='chargeability'."
    else:
        text = "SimPEG has no phase in these data."
    warnings.warn(
        f"The polarization of this survey is not given. {text}",
        WatexWarning,
        stacklevel=5,
    )


def from_simpeg(
    data: Any,
    resistivity: ArrayLike | None = None,
    *,
    ip: Any = None,
    chargeability: ArrayLike | None = None,
    active: ArrayLike | None = None,
    like: Any = None,
    topography: SurveyLike | None = None,
) -> ElectricalSurvey | SiteSurvey | Ground2D:
    """Take a survey or a model of SimPEG.

    Parameters
    ----------
    data : simpeg.data.Data, simpeg Survey or discretize mesh
        Data or a survey give a survey of WATex: a line in 2D, a site
        in 3D. A 2D mesh gives the ground, with ``resistivity``.
    resistivity : array-like, optional
        For a mesh, the value of each cell (ohm.m), or of the active
        ones. SimPEG often finds its logarithm: give ``np.exp`` of it.
    ip : simpeg.data.Data, optional
        For a survey, the data with the apparent chargeabilities (V/V)
        of the same electrodes.
    chargeability : array-like, optional
        For a mesh, the chargeability of each cell (V/V).
    active : array-like of bool, optional
        For a mesh, the cells that are in the ground, and not in the
        air.
    like : ElectricalSurvey, ERT, Ground2D or Mesh2D, optional
        For a mesh, what has the cells to use. It is necessary there.
    topography : str, path-like or DataFrame, optional
        For a line, ``x`` and ``elevation`` of points of the ground
        (m). SimPEG only knows the electrodes, so give it when some
        are in boreholes under a hill.

    Returns
    -------
    ElectricalSurvey, SiteSurvey or Ground2D
        Every method of WATex accepts them.

    See Also
    --------
    to_simpeg : The other way.
    read_ert, read_ert3d : They read the data of SimPEG too.

    Examples
    --------
    >>> import watex as wx
    >>> line = wx.from_simpeg(data)  # doctest: +SKIP
    >>> wx.ERT().fit(line)  # doctest: +SKIP
    >>> ground = wx.from_simpeg(
    ...     mesh, np.exp(model), active=active, like=line
    ... )  # doctest: +SKIP
    """
    if hasattr(data, "cell_centers"):
        if resistivity is None:
            raise ValidationError(
                "Give the `resistivity` of the cells of this mesh."
            )
        return _read_mesh(
            data, resistivity, chargeability, active, like
        )
    if not is_simpeg(data):
        raise ValidationError(
            f"This is not an object of SimPEG: {type(data).__name__}."
        )
    found = read_object(data, ip=ip)
    if "y" not in found.places:
        return line_of(found, topography)
    if topography is not None:
        raise ValidationError(
            "This is a site in 3D. Give its topography with "
            "read_ert3d(data, topography=...)."
        )
    return site_of(found)


def _read_mesh(
    mesh: Any,
    resistivity: ArrayLike,
    chargeability: ArrayLike | None,
    active: ArrayLike | None,
    like: Any,
) -> Ground2D:
    if mesh.dim != 2:
        raise ValidationError(
            "Only the 2D meshes of SimPEG are read. For a volume, "
            "take its survey and invert it with ERT3D."
        )
    count = mesh.n_cells
    good = np.ones(count, dtype=bool)
    if active is not None:
        active = np.asarray(active)
        if active.dtype != bool:
            number, active = active, np.zeros(count, dtype=bool)
            active[number] = True
        good = active
    if len(good) != count:
        raise ValidationError(
            f"`active` has {len(good)} values, and the mesh {count} "
            "cells."
        )
    given = {"resistivity": np.asarray(resistivity, float).ravel()}
    if chargeability is not None:
        given["chargeability"] = 1000 * np.asarray(
            chargeability, float
        )
    values = {}
    for name, value in given.items():
        full = np.ones(count)
        # The air has no value of its own, or a very large one.
        some = value if len(value) == good.sum() else None
        if some is None:
            some = check_values(value, count, name)[good]
        full[good] = check_values(some, int(good.sum()), name)
        values[name] = full
    near = nearest(mesh.cell_centers, np.flatnonzero(good))

    def find(place: NDArray) -> NDArray:
        out = near(place)
        if not hasattr(mesh, "point2index"):
            return out
        low, high = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
        inside = ((place > low) & (place < high)).all(axis=1)
        cell = out.copy()
        try:
            cell[inside] = mesh.point2index(place[inside])
        except NotImplementedError:
            # A mesh that follows the hills.
            return out
        return np.where(good[cell], cell, out)

    return make_ground(like, find, values)
