"""Resistance of the earth rods of a pylon or a building."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import POSITIVE, validate_params
from ..exceptions import ValidationError
from .dc import LayeredEarth

__all__ = ["earth_resistance"]


@register(
    "earthing.rods",
    summary="Resistance of vertical earth rods in layered ground",
    status="experimental",
    assumptions=(
        "Horizontal layers, vertical rods from the surface, a perfect "
        "contact with the ground, and direct current."
    ),
    reference=Reference(
        authors=("Dwight, H. B.",),
        year=1936,
        title="Calculation of resistances to ground",
        journal="Electrical Engineering",
        volume="55",
        pages="1319-1328",
        doi="10.1109/EE.1936.6540657",
    ),
)
@validate_params({"length": POSITIVE, "diameter": POSITIVE})
def earth_resistance(
    ground: Any,
    length: float,
    *,
    diameter: float = 0.016,
    places: ArrayLike | None = None,
) -> float:
    """Return the resistance of vertical earth rods, in ohms.

    The electric field is computed around one rod, through all the
    layers. The rods of a group disturb each other, and this is
    counted too.

    Parameters
    ----------
    ground : LayeredEarth or fitted VerticalSounding
        The layers of the ground.
    length : float
        Length of a rod in the ground (m). Its top is at the surface.
    diameter : float, default=0.016
        Diameter of a rod (m).
    places : array-like of shape (n_rods, 2), optional
        Position of each rod (m), when several rods are connected
        together. By default, there is one rod.

    Returns
    -------
    float
        The resistance between the rods and the far ground. The
        cables and the feet of the pylon are not counted.

    Examples
    --------
    >>> import watex as wx
    >>> from watex.forward import LayeredEarth
    >>> ground = LayeredEarth([100, 30], [4])
    >>> round(wx.earth_resistance(ground, 3), 1)
    31.2
    >>> square = [(0, 0), (6, 0), (6, 6), (0, 6)]
    >>> round(wx.earth_resistance(ground, 3, places=square), 1)
    8.5
    """
    ground = _find_layers(ground)
    if not 5 * diameter <= length <= 300:
        raise ValidationError(
            "`length` must be between 5 diameters and 300 m, got "
            f"{length:g} m."
        )
    places = np.asarray(
        [(0, 0)] if places is None else places, dtype=float
    )
    if places.ndim != 2 or places.shape[1] != 2 or not len(places):
        raise ValidationError(
            "`places` must hold two numbers for each rod: x and y."
        )
    if not np.isfinite(places).all():
        raise ValidationError("`places` has empty or infinite values.")
    far = np.linalg.norm(places[:, None] - places[None], axis=2)
    apart = far[~np.eye(len(places), dtype=bool)]
    if apart.size and apart.min() < 5 * diameter:
        raise ValidationError(
            "Two rods are at the same place, or closer than 5 "
            "diameters."
        )
    radius, seen = _solve(ground, length, diameter / 2)
    # Every rod takes the voltage that the current of the others makes.
    shared = np.interp(
        np.log(np.maximum(far, diameter / 2)), np.log(radius), seen
    )
    return float(
        1 / np.linalg.solve(shared, np.ones(len(places))).sum()
    )


def _find_layers(ground: Any) -> LayeredEarth:
    if isinstance(ground, LayeredEarth):
        return ground
    try:
        return LayeredEarth(ground.resistivity_, ground.thickness_)
    except AttributeError:
        raise ValidationError(
            "`ground` must be a LayeredEarth or a fitted "
            f"VerticalSounding, got {type(ground).__name__}."
        ) from None


def _split_depth(ground: LayeredEarth, length: float) -> NDArray:
    """Return the depths of the cells, small near each contact."""
    marks = [0.0]
    for mark in sorted([length, *np.cumsum(ground.thickness)]):
        if mark - marks[-1] > 1e-6 * length:
            marks.append(mark)
    part = (1 - np.cos(np.linspace(0, np.pi, 41))) / 2
    depth = [
        top + (end - top) * part[:-1]
        for top, end in zip(marks[:-1], marks[1:], strict=True)
    ]
    size = marks[-1]
    below = np.geomspace(1e-3 * size, 300 * size, 80)
    return np.concatenate([*depth, [size], size + below])


def _solve(
    ground: LayeredEarth, length: float, radius: float
) -> tuple[NDArray, NDArray]:
    """Return the mean voltage at each distance, for one ampere.

    The mean is over the length of the rod. Rings around the rod hold
    the voltage, and the current that leaves a ring enters the next.
    """
    z = _split_depth(ground, length)
    middle, height = (z[1:] + z[:-1]) / 2, np.diff(z)
    layer = np.searchsorted(np.cumsum(ground.thickness), middle)
    flow = 1 / ground.resistivity[layer]
    r = np.geomspace(radius, z[-1], 130)
    sides = np.concatenate([[0], np.sqrt(r[1:] * r[:-1]), r[-1:]])
    area = np.pi * np.diff(sides**2)
    n_r, n_z = len(r), len(middle)
    cell = np.arange(n_r * n_z).reshape(n_r, n_z)
    away = 2 * np.pi * flow * height / np.log(r[1] / r[0])
    down = 2 / (height[:-1] / flow[:-1] + height[1:] / flow[1:])
    first = np.concatenate([cell[:-1].ravel(), cell[:, :-1].ravel()])
    second = np.concatenate([cell[1:].ravel(), cell[:, 1:].ravel()])
    link = np.concatenate(
        [np.tile(away, n_r - 1), np.outer(area, down).ravel()]
    )
    matrix = coo_matrix(
        (
            np.concatenate([link, link, -link, -link]),
            (
                np.concatenate([first, second, first, second]),
                np.concatenate([first, second, second, first]),
            ),
        ),
        shape=(cell.size, cell.size),
    ).tocsr()
    volts = np.full(cell.shape, np.nan)
    volts[-1], volts[:, -1] = 0, 0
    inside = middle < length
    volts[0, inside] = 1
    volts = volts.ravel()
    free = np.isnan(volts)
    volts[free] = 0
    volts[free] = spsolve(
        matrix[free][:, free], -(matrix @ volts)[free]
    )
    current = (matrix @ volts)[cell[0, inside]].sum()
    volts = volts.reshape(cell.shape)[:, inside]
    return r, volts @ height[inside] / length / current
