"""What a model of WATex is for another program, and the way back."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..api.typing import NDArray
from ..exceptions import SurveyError, ValidationError
from ..forward import Ground2D
from ..interpretation import GroundBlock
from ..mesh import Mesh2D
from ..survey import ElectricalSurvey, SiteSurvey

#: Properties of a cell that another program can use.
_USEFUL = ("resistivity", "chargeability", "phase", "coverage")


def is_survey(data: Any) -> bool:
    """Tell if this is a survey of WATex."""
    return isinstance(data, (ElectricalSurvey, SiteSurvey))


def as_model(
    data: Any,
) -> tuple[Mesh2D | GroundBlock, dict[str, NDArray]]:
    """Return the cells of a model, and their values.

    The values of a block are in the order of its cells: depth, then
    north, then east.
    """
    if isinstance(data, Mesh2D):
        return data, {}
    if isinstance(data, Ground2D):
        values = {name: getattr(data, name) for name in _USEFUL[:3]}
        return data.mesh, {
            name: np.asarray(value, float)
            for name, value in values.items()
            if value is not None
        }
    if hasattr(data, "block_"):
        data = data.block_
    if isinstance(data, GroundBlock):
        values = {n: v.ravel() for n, v in data.values.items()}
        if data.sensitivity is not None:
            values["coverage"] = data.sensitivity.ravel()
        return data, values
    if hasattr(data, "blocks_") and hasattr(data, "section_"):
        cell = data.blocks_.cell
        return data.mesh_, {
            name: data.section_[name].to_numpy(float)[cell]
            for name in _USEFUL
            if name in data.section_
        }
    raise ValidationError(
        "Give a survey, a fitted ERT, IP or ERT3D, a Ground2D, a "
        f"Mesh2D or a GroundBlock. Got {type(data).__name__}."
    )


def make_ground(
    like: Any,
    find: Callable[[NDArray], NDArray],
    values: dict[str, NDArray],
) -> Ground2D:
    """Read the values of another mesh in the cells of one of ours.

    Parameters
    ----------
    like : ElectricalSurvey, ERT, Ground2D or Mesh2D
        Gives the cells.
    find : callable
        Takes places (x, elevation), and returns the number of their
        cell in the other mesh.
    values : dict
        ``resistivity``, and ``chargeability`` or ``phase``, of the
        cells of the other mesh.
    """
    if isinstance(like, ElectricalSurvey):
        mesh = Mesh2D.from_survey(like)
    elif like is None:
        raise ValidationError(
            "Say with `like` which cells the model must have: give "
            "the survey, a fitted ERT, or a Mesh2D."
        )
    else:
        mesh, _ = as_model(like)
        if not isinstance(mesh, Mesh2D):
            raise ValidationError("`like` must be a line, not a site.")
    place = mesh.centers[["x", "elevation"]].to_numpy()
    cell = find(place)
    return Ground2D(
        mesh, **{name: value[cell] for name, value in values.items()}
    )


def nearest(centers: NDArray, good: NDArray | None = None) -> Callable:
    """Return a function that finds the cell nearest to a place."""
    number = np.arange(len(centers)) if good is None else good
    if not len(number):
        raise SurveyError("No cell of this mesh is in the ground.")
    tree = cKDTree(centers[number])
    return lambda place: number[tree.query(place)[1]]


def check_values(
    values: Any, count: int, name: str
) -> NDArray[np.float64]:
    """Return one positive value for each cell."""
    out = np.asarray(values, dtype=float).ravel()
    if len(out) != count:
        raise ValidationError(
            f"`{name}` has {len(out)} values, and the mesh {count} "
            "cells."
        )
    if name == "resistivity" and not (out > 0).all():
        raise ValidationError(
            "`resistivity` must be more than 0 in each cell. Some "
            "programs keep its logarithm, or the conductivity."
        )
    return out


def block_nodes(block: GroundBlock) -> NDArray[np.float64]:
    """Return the corners: shape (depth, north, east, 3)."""
    from ..interpretation._block import corners, edges

    side, height = block.cell
    x, y = edges(block.easting, side), edges(block.northing, side)
    depth = np.append(0, block.depth + height / 2)
    z = corners(block.elevation) - depth[:, None, None]
    y3, x3 = np.meshgrid(y, x, indexing="ij")
    return np.stack(
        [
            np.broadcast_to(x3, z.shape),
            np.broadcast_to(y3, z.shape),
            z,
        ],
        axis=-1,
    )
