from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator

from ..api.typing import NDArray
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import find_columns

__all__ = ["Surface", "make_surface", "read_points"]

Surface = Callable[[NDArray], NDArray]


def make_surface(points: NDArray) -> Surface:
    """Return a function that gives a height at any place.

    Parameters
    ----------
    points : ndarray of shape (n_points, 3)
        Easting, northing and height (m).

    Returns
    -------
    callable
        It takes places of shape (n, 2).
    """
    points = np.asarray(points, dtype=float)
    # A place that is written twice has the mean of its heights.
    place, same = np.unique(
        points[:, :2].round(6), axis=0, return_inverse=True
    )
    height = np.bincount(same.ravel(), points[:, 2])
    height = height / np.bincount(same.ravel())
    if len(place) == 1 or np.ptp(height) == 0:
        return lambda where: np.full(len(where), height[0])
    middle, size = place.mean(axis=0), np.ptp(place)
    surface = RBFInterpolator(
        (place - middle) / size,
        height,
        kernel="linear",
        neighbors=min(len(place), 60),
        smoothing=1e-6,
    )
    return lambda where: surface((where - middle) / size)


def read_points(value: Any, height: str, name: str) -> NDArray:
    """Read places on the map with a height or a depth.

    Parameters
    ----------
    value : DataFrame or array-like
        ``easting``, ``northing`` and ``height`` in this order, or a
        table that has these columns.
    height : str
        Name of the third column: ``"elevation"`` or ``"depth"``.
    name : str
        The option, for the messages.

    Returns
    -------
    ndarray of shape (n_points, 3)
    """
    if isinstance(value, pd.DataFrame):
        wanted = ["easting", "northing", height]
        try:
            found, _ = find_columns(value, wanted, [])
        except SurveyError as error:
            raise ValidationError(f"`{name}`: {error}") from None
        value = value[[found[n] for n in wanted]]
    try:
        out = np.atleast_2d(np.asarray(value, dtype=float))
    except (TypeError, ValueError):
        out = np.empty(0)
    if (
        out.ndim != 2
        or out.shape[1] != 3
        or not len(out)
        or not np.isfinite(out).all()
    ):
        raise ValidationError(
            f"`{name}` needs points (easting, northing, {height}) in "
            "metres."
        )
    return out
