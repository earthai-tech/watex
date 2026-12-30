"""Several profiles at their places on one map."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..compat.sklearn import (
    POSITIVE,
    YES_NO,
    StrOptions,
    validate_params,
)
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import short
from ._frame import apply_look
from ._map import plot_map
from ._style import MARK, data_color

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_LABELS = {
    "resistivity": ("apparent resistivity", "ohm.m"),
    "chargeability": ("chargeability", "mV/V"),
}


@validate_params(
    {
        "log": YES_NO,
        "compare": [StrOptions(["site", "line"])],
        "fill": [StrOptions(["low", "high", "both", "none"])],
        "height": POSITIVE,
    }
)
def plot_profiles(
    data: pd.DataFrame,
    *,
    color: str = "resistivity",
    line: str = "line",
    log: bool = True,
    compare: str = "site",
    fill: str = "low",
    height: float = 1.0,
    ax: Axes | None = None,
    **options: Any,
) -> Axes:
    """Draw several profiles, each one along its line on the map.

    The line on the ground is the usual value. The curve goes to one
    side of it where the readings are higher, and to the other side
    where they are lower, so the eye follows a low from line to line.
    Unlike a map of colors, nothing is drawn between two lines.

    Parameters
    ----------
    data : DataFrame
        One row for each station, with a column for the name of the
        line, ``station``, the values, and the coordinates of
        :func:`~watex.plot_map`. Without coordinates, the lines must
        have numbers, their distances, and are drawn parallel.
    color : str, default="resistivity"
        Column with the values.
    line : str, default="line"
        Column that names the lines. They can have any direction.
    log : bool, default=True
        Draw the ratio to the usual value, for a resistivity. False
        draws the difference.
    compare : {"site", "line"}, default="site"
        The usual value is the median of the whole site, or of each
        line. ``"line"`` shows the lows of a line that is resistive
        everywhere, but hides that it is.
    fill : {"low", "high", "both", "none"}, default="low"
        Readings to fill: under the usual value, above it, or both.
    height : float, default=1.0
        Height of the curves. With 1, the strongest readings nearly
        reach the next line.
    ax : Axes, optional
        Axes to draw in.
    **options
        Options of :func:`~watex.plot_map`, such as ``crs`` and
        ``background`` for a satellite image.

    Returns
    -------
    Axes

    See Also
    --------
    watex.ResistivityMap : Find what continues from line to line.

    Examples
    --------
    >>> import watex as wx
    >>> stations = wx.datasets.load_gbalo()
    >>> ax = wx.plot_profiles(stations, compare="line")
    """
    if not isinstance(data, pd.DataFrame):
        raise ValidationError(
            f"`data` must be a DataFrame, got {type(data).__name__}."
        )
    missing = [n for n in (line, "station", color) if n not in data]
    if missing:
        raise SurveyError(
            f"Column {missing[0]!r} not found. Columns are: "
            f"{', '.join(map(str, data.columns))}."
        )
    values = data[color].to_numpy(float)
    known = np.isfinite(values)
    if log and (values[known] <= 0).any():
        raise SurveyError("`log` needs values above zero.")
    data = data[known].sort_values("station", kind="stable")
    data, flat = _place(data, line)
    level = np.log(data[color]) if log else data[color].astype(float)
    middle = (
        level.groupby(data[line]).transform("median")
        if compare == "line"
        else level.median()
    )
    away = (level - middle).to_numpy()
    if data[line].nunique() < 2:
        raise SurveyError(
            "The map needs at least two lines. Draw one line with "
            "ResistivityProfiling."
        )

    ax = plot_map(
        data, line=line, ax=ax, **{"size": 3, "margin": 0.2, **options}
    )
    places = data[["easting", "northing"]].to_numpy(float)
    rows = list(data.groupby(line, sort=False).indices.values())
    largest = float(np.percentile(np.abs(away), 98)) or 1.0
    size = 0.9 * height * _between(places, rows) / largest
    side = _side(places, rows)
    paint = {"low": data_color(), "high": MARK}
    usual = np.exp(level.median()) if log else level.median()
    what, unit = _LABELS.get(color, (color, ""))
    text = {
        name: f"{word} the usual {what}"
        + (
            f", {short(usual)} {unit}".rstrip()
            if compare == "site"
            else ""
        )
        for name, word in (("low", "Under"), ("high", "Above"))
    }
    for number, part in enumerate(rows):
        base, curve = places[part], away[part] * size
        base, curve = _with_crossings(base, curve)
        top = base + curve[:, None] * side
        for name, sign in (("low", -1), ("high", 1)):
            if fill not in (name, "both"):
                continue
            edge = base + np.clip(sign * curve, 0, None)[:, None] * (
                sign * side
            )
            ax.fill(
                *np.concatenate([edge, base[::-1]]).T,
                color=paint[name],
                alpha=0.55,
                linewidth=0,
                label=None if number else text[name],
                zorder=2.5,
            )
        ax.plot(*top.T, color="#10303f", linewidth=1.1, zorder=3)
    if flat:
        ax.set(xlabel="Line (m)", ylabel="Station (m)")
    if fill != "none":
        ax.legend(fontsize="small", framealpha=0.9)
    return apply_look(ax)


def _place(data: pd.DataFrame, line: str) -> tuple[pd.DataFrame, bool]:
    """Give metres to each station, from its line if needed."""
    from ..utils.geo import to_utm
    from ..utils.validation import find_columns

    names = ("easting", "northing", "longitude", "latitude")
    found, _ = find_columns(data, (), names)
    if {"easting", "northing"} <= set(found):
        x, y = data[found["easting"]], data[found["northing"]]
    elif {"longitude", "latitude"} <= set(found):
        x, y, _ = to_utm(
            data[found["latitude"]], data[found["longitude"]]
        )
    else:
        x = pd.to_numeric(data[line], errors="coerce")
        if x.isna().any():
            raise SurveyError(
                "Give coordinates to the stations, or name the lines "
                "by their distance in metres."
            )
        y = data["station"]
        return data.assign(easting=x, northing=y), True
    return (
        data.drop(columns=list(found.values())).assign(
            easting=np.asarray(x, float), northing=np.asarray(y, float)
        ),
        False,
    )


def _between(places: np.ndarray, rows: list[np.ndarray]) -> float:
    """Return the usual distance from a line to the nearest one."""
    length = [np.ptp(places[r], axis=0) for r in rows]
    apart = []
    for i, part in enumerate(rows):
        others = np.concatenate(
            [places[r] for j, r in enumerate(rows) if j != i]
        )
        away = places[part][:, None] - others[None]
        apart.append(np.median(np.hypot(*away.T).min(axis=0)))
    # Lines that cross are never far apart.
    least = 0.12 * np.median(np.hypot(*np.transpose(length)))
    return max(float(np.median(apart)), float(least))


def _side(places: np.ndarray, rows: list[np.ndarray]) -> np.ndarray:
    """Return the direction of the high values, for all the lines."""
    # All lines count, whichever way each one was walked.
    spread = sum(np.cov(places[r].T) for r in rows if len(r) > 1)
    along = np.linalg.eigh(spread)[1][:, 1]
    side = np.array([-along[1], along[0]])
    # To the north, or to the east when the lines go north.
    main = side[1] if abs(side[1]) > 1e-6 else side[0]
    return side if main > 0 else -side


def _with_crossings(
    base: np.ndarray, curve: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Add the points where the curve crosses its line."""
    i = np.flatnonzero(curve[:-1] * curve[1:] < 0)
    part = curve[i] / (curve[i] - curve[i + 1])
    points = base[i] + part[:, None] * (base[i + 1] - base[i])
    return (
        np.insert(base, i + 1, points, axis=0),
        np.insert(curve, i + 1, 0.0),
    )
