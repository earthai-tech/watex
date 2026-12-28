"""Temperature of the ground, and what it does to a resistivity."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..io._table import read_table
from ..utils.validation import normalize_name

#: Temperature of the laboratory (°C), and part of the conductivity
#: at this temperature that one more degree adds.
USUAL, SLOPE = 25.0, 0.02
_COLDEST, _HOTTEST = -5.0, 100.0
#: What is accepted, in the words of the messages.
FORMS = (
    "a number (°C), two of them for a range, or a table with `depth` "
    "(m) and `temperature` (°C)"
)


def factor(temperature: Any, reference: float = USUAL) -> Any:
    """Return the resistivity divided by that of the reference.

    The conductivity of water grows by 2 percent of its value at
    25 °C for each degree.
    """
    warm = 1 + SLOPE * (np.asarray(temperature, float) - USUAL)
    return (1 + SLOPE * (reference - USUAL)) / warm


def read_temperature(
    value: Any, name: str = "temperature"
) -> tuple[NDArray, NDArray, NDArray]:
    """Return depths (m), with the lowest and highest temperatures."""
    if isinstance(value, Mapping):
        value = pd.DataFrame(value)
    if isinstance(value, pd.DataFrame):
        if not {"depth", "temperature"} <= set(value):
            raise ValidationError(f"`{name}` must be {FORMS}.")
        table = value[["depth", "temperature"]].astype(float)
        table = table.dropna().sort_values("depth")
        depth, low = table.to_numpy().T
        high = low
        if len(depth) and depth[0] < 0:
            raise ValidationError(
                f"The depths of `{name}` must be 0 or more."
            )
    else:
        try:
            ends = np.atleast_1d(np.asarray(value, dtype=float))
        except (TypeError, ValueError):
            ends = np.array([])
        if ends.shape not in ((1,), (2,)):
            raise ValidationError(f"`{name}` must be {FORMS}.")
        depth, low, high = np.zeros(1), ends[:1], ends[-1:]
    both = np.append(low, high)
    if (
        not len(low)
        or not np.isfinite(both).all()
        or (low > high).any()
        or both.min() < _COLDEST
        or both.max() > _HOTTEST
    ):
        raise ValidationError(
            f"`{name}` must be {FORMS}, between {_COLDEST:g} and "
            f"{_HOTTEST:g} °C, the lowest first."
        )
    return depth, low, high


def at_depth(
    known: tuple[NDArray, NDArray, NDArray],
    depth: NDArray,
    place: float | NDArray = 0.5,
) -> NDArray:
    """Return the temperature at some depths.

    ``place`` goes from the low end (0) to the high end (1).
    """
    deep, low, high = known
    return np.interp(depth, deep, low + place * (high - low))


def _effect(known: tuple, depth: NDArray) -> NDArray:
    return factor(at_depth(known, depth))


def read_dates_of(
    temperatures: Any, dates: Sequence[str]
) -> dict[str, Callable[[NDArray], NDArray]]:
    """Return the effect of the temperature at depths, by date."""
    if isinstance(temperatures, (str, Path)):
        temperatures, _ = read_table(temperatures)
        temperatures = temperatures.rename(columns=normalize_name)
    if isinstance(temperatures, pd.DataFrame):
        if not {"date", "depth", "temperature"} <= set(temperatures):
            raise ValidationError(
                "The table of the temperatures needs the columns "
                "date, depth and temperature."
            )
        temperatures = {
            str(date): table
            for date, table in temperatures.groupby("date")
        }
    if not isinstance(temperatures, Mapping):
        raise ValidationError(
            "Give the temperatures as a dict with the dates, or as a "
            "table with date, depth and temperature."
        )
    given = {str(date): value for date, value in temperatures.items()}
    lost = [date for date in dates if date not in given]
    if lost:
        raise ValidationError(
            f"There is no temperature for {', '.join(lost)}. The "
            f"dates of the surveys are: {', '.join(dates)}."
        )
    return {
        date: partial(
            _effect, read_temperature(given[date], "temperatures")
        )
        for date in dates
    }


def season_temperature(
    dates: Sequence[str],
    *,
    mean: float,
    swing: float,
    warmest: str = "07-20",
    damping: float = 2.2,
) -> pd.DataFrame:
    """Estimate the temperature of the ground at each date.

    The heat of the summer goes down slowly, so the ground is late and
    changes less with the depth. A probe in the ground is better.

    Parameters
    ----------
    dates : sequence of str
        The dates of the surveys, such as ``"2026-07-15"``.
    mean : float
        Mean temperature of the year at the surface (°C).
    swing : float
        Half of the difference between the warmest and the coldest
        month (°C).
    warmest : str, default="07-20"
        Warmest day of the year at the surface: month and day.
    damping : float, default=2.2
        Depth where the swing is divided by 2.7 (m). It is 2.2 m for a
        usual soil, whose heat diffusivity is 0.5 mm2/s.

    Returns
    -------
    DataFrame
        ``date``, ``depth`` (m) and ``temperature`` (°C), for the
        option ``temperatures`` of :meth:`watex.TimeLapse.fit`.

    Examples
    --------
    >>> import watex as wx
    >>> heat = wx.season_temperature(
    ...     ["2026-01-20", "2026-07-20"], mean=15, swing=10
    ... )
    >>> top = heat[heat["depth"] == 0]
    >>> top["temperature"].round().tolist()
    [5.0, 25.0]
    """
    if not (swing >= 0 and damping > 0):
        raise ValidationError(
            "`swing` must be 0 or more, and `damping` above 0."
        )
    names = [str(date) for date in dates]
    when = pd.to_datetime(
        pd.Series(names), errors="coerce", format="ISO8601"
    )
    top = pd.to_datetime(f"2001-{warmest}", errors="coerce")
    if when.isna().any() or pd.isna(top):
        raise ValidationError(
            "Write the dates as 2026-07-15, and `warmest` as 07-20."
        )
    days = when.dt.day_of_year.to_numpy() - top.day_of_year
    depth = damping * np.linspace(0, 6, 25)
    late = depth / damping
    wave = np.cos(2 * np.pi * days[:, None] / 365.25 - late)
    heat = mean + swing * np.exp(-late) * wave
    return pd.DataFrame(
        {
            "date": np.repeat(names, len(depth)),
            "depth": np.tile(depth, len(names)),
            "temperature": heat.ravel(),
        }
    )
