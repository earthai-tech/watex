from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import SurveyError
from ..utils.validation import check_series, find_columns


def check_ground(topography: pd.DataFrame) -> pd.DataFrame:
    """Return ``x`` and ``elevation`` in order."""
    found, _ = find_columns(topography, ["x", "elevation"], [])
    points = topography.sort_values(found["x"])
    return pd.DataFrame(
        {
            "x": check_series(
                points[found["x"]], "x", increasing=True
            ),
            "elevation": check_series(
                points[found["elevation"]], "elevation"
            ),
        }
    )


def flatten(
    topography: pd.DataFrame,
) -> tuple[pd.DataFrame, Callable[[NDArray], NDArray]]:
    """Change distances along the slope into horizontal ones.

    Returns the ground, and the function that moves the electrodes.
    The first point of the ground does not move. Outside of the
    points, the ground is flat.
    """
    ground = check_ground(topography)
    along = ground["x"].to_numpy()
    rise = np.diff(ground["elevation"])
    square = np.diff(along) ** 2 - rise**2
    if (square <= 0).any():
        i = int(np.flatnonzero(square <= 0)[0])
        raise SurveyError(
            f"Between {along[i]:g} and {along[i + 1]:g} m, the ground "
            f"changes by {abs(rise[i]):g} m, more than the distance "
            "along the slope. Are these horizontal distances?"
        )
    x = along[0] + np.append(0, np.cumsum(np.sqrt(square)))

    def move(places: NDArray) -> NDArray:
        places = np.asarray(places, dtype=float)
        out = np.interp(places, along, x)
        before, after = places < along[0], places > along[-1]
        out = np.where(before, places, out)
        # A far electrode is infinite, or not a number.
        out = np.where(after, places - along[-1] + x[-1], out)
        return np.where(np.isnan(places), np.nan, out)

    return ground.assign(x=x), move
