from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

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


def from_tape(
    topography: pd.DataFrame, start: float
) -> Callable[[NDArray], NDArray]:
    """Return the function that moves the electrodes of a tape.

    The ground has horizontal distances, and the electrodes those of a
    tape on the slope. The first electrode, at ``start``, does not
    move. Outside of the points, the ground is flat.
    """
    ground = check_ground(topography)
    x = ground["x"].to_numpy()
    steps = np.hypot(np.diff(x), np.diff(ground["elevation"]))
    along = np.append(0, np.cumsum(steps))
    # Flat ground on both sides, long enough for any electrode.
    more = 1e6 * max(1.0, x[-1] - x[0])
    x = np.concatenate([[x[0] - more], x, [x[-1] + more]])
    along = np.concatenate(
        [[along[0] - more], along, [along[-1] + more]]
    )
    first = np.interp(start, x, along)

    def move(places: NDArray) -> NDArray:
        places = np.asarray(places, dtype=float)
        out = np.interp(places - start + first, along, x)
        return np.where(np.isnan(places), np.nan, out)

    return move


def move_known(
    known: dict[str, Any], move: Callable[[NDArray], NDArray]
) -> dict[str, Any]:
    """Move the known zones and borders with the electrodes."""

    def points(line: Any) -> list[tuple[float, float]]:
        place = np.array(line, dtype=float)
        return [
            tuple(p)
            for p in np.column_stack(
                [move(place[:, 0]), place[:, 1]]
            ).tolist()
        ]

    out: dict[str, Any] = {}
    if "zones" in known:
        out["zones"] = [
            {
                **zone,
                **(
                    {"x": tuple(np.sort(move(zone["x"])).tolist())}
                    if "x" in zone
                    else {"corners": points(zone["corners"])}
                ),
            }
            for zone in known["zones"]
        ]
    if "borders" in known:
        out["borders"] = [points(line) for line in known["borders"]]
    if "water" in known:
        water = known["water"]
        if water.x is not None:
            ends = move(np.array(water.x, dtype=float))
            water = replace(water, x=tuple(ends.tolist()))
        out["water"] = water
    return out
