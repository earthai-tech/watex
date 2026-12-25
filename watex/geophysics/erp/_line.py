"""The line of a profile: smooth or not, its color and its style."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

from ...api._grid import check_color
from ...api.typing import NDArray
from ...compat.sklearn import YES_NO, StrOptions, whole_from
from ...exceptions import ValidationError

STYLES = ("solid", "dashed", "dashdot", "dotted", "none")
_SIGNS = ("-", "--", "-.", ":")

RULES: dict[str, list[Any]] = {
    "smooth": [*YES_NO, whole_from(3)],
    "yscale": [StrOptions(["linear", "log"]), None],
    "line_style": [StrOptions([*STYLES, *_SIGNS])],
}


def check_line(smooth: bool | int, color: str | None) -> None:
    """Check what the rules of the parameters cannot say."""
    if not isinstance(smooth, (bool, np.bool_)) and smooth % 2 == 0:
        raise ValidationError(
            f"`smooth` must be an odd number of stations, such as "
            f"{smooth + 1}, got {smooth}."
        )
    if color is not None:
        check_color(color, "`line_color`")


def make_line(
    station: NDArray, resistivity: NDArray, smooth: bool | int
) -> tuple[NDArray, NDArray]:
    """Return the line to draw.

    The curve never goes above or below the two values that it joins,
    so it does not add an anomaly. A number averages that many
    stations first, on logarithms, and the nearest ones count more.
    """
    if smooth is False or len(station) < 3:
        return station, resistivity
    values = np.log(resistivity)
    if smooth is not True:
        apart = np.arange(len(values))
        apart = np.abs(apart[:, None] - apart)
        weights = np.clip(1 - apart / ((smooth + 1) / 2), 0, None)
        values = weights @ values / weights.sum(axis=1)
    x = np.linspace(station[0], station[-1], 20 * len(station))
    x = np.union1d(x, station)
    return x, np.exp(PchipInterpolator(station, values)(x))
