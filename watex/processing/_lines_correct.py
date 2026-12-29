"""Steps for lines: correct the places, the values and the errors."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..survey._ground import move_known
from ..survey._operation import find_windows
from ._lines_tools import (
    FEW_PAIRS,
    IP_COLUMNS,
    fit_reciprocals,
    pair_reciprocals,
    read_places,
    reciprocal_keys,
    spread,
)
from ._work import POLES, Option, Work, step

_MOVED = ("line", "spectral")
_IP_ERROR = "chargeability_error"
#: Smallest error of a chargeability that is joined (mV/V).
_SURE = 0.1
_KNOWN = Option(
    "known",
    "Errors of the file",
    "larger",
    "choice",
    choices={
        "larger": "Keep them if they are larger",
        "replace": "Replace them",
    },
)


@step(
    "exchange_sign",
    "Exchange the sign",
    group="Correct",
    kinds=("line",),
    options=(
        Option(
            "which",
            "Values to change",
            "negative",
            "choice",
            choices={
                "negative": "Only the negative ones",
                "all": "All",
            },
            tip="A negative value can also be noise. Change only the "
            "negative ones if you know that their cables were "
            "exchanged.",
        ),
    ),
)
def exchange_sign(work: Work, *, which: str) -> str:
    """Change the sign of the resistance and the resistivity, when M
    and N were exchanged. The phase and the chargeability stay.
    """
    rows = np.ones(len(work.table), dtype=bool)
    if which == "negative":
        rows = (work.table["resistivity"] < 0).to_numpy()
    names = ["resistance", "resistivity"]
    work.table.loc[rows, names] *= -1
    return f"{int(rows.sum())} value(s) with the other sign."


@step(
    "average_repeats",
    "Average the repeats",
    group="Correct",
    kinds=("line",),
    options=(
        Option(
            "reciprocals",
            "Reciprocals too",
            True,
            "yes",
            tip="Also join the values where AB and MN are exchanged.",
        ),
        Option(
            "middle",
            "Value to keep",
            "mean",
            "choice",
            choices={"mean": "Mean", "median": "Median"},
        ),
    ),
)
def average_repeats(
    work: Work, *, reciprocals: bool, middle: str
) -> str:
    """Join the values measured several times with the same electrodes.
    Their differences give the error of all the values.
    """
    table = work.table
    use = work.use
    keys = reciprocal_keys(work, reciprocals)[use]
    size = keys.groupby(keys).transform("size")
    if not (size > 1).any():
        return "No value was measured twice. Nothing changed."
    names = [
        name
        for name in (
            "resistivity",
            *IP_COLUMNS,
            "error",
            "phase_error",
            *find_windows(table).index,
        )
        if name in table
    ]
    old = table.loc[use, "resistivity"]
    mean = table.loc[use, names].groupby(keys).transform(middle)
    if _IP_ERROR in table and "chargeability" in table:
        _join_chargeability(table[use], keys, mean)
    # With two values, half of the variance is lost in their mean.
    level = mean["resistivity"].abs().replace(0, np.nan)
    gap = (old - mean["resistivity"]) / level
    gap = (gap * np.sqrt(size / (size - 1).clip(lower=1))).fillna(0)
    usual = spread(gap[size > 1])
    own = np.sqrt((gap**2).groupby(keys).transform("sum") / size)
    if "error" in table:
        mean["error"] = np.maximum(mean["error"], own)
    elif usual > 0:
        table["error"] = usual
        mean["error"] = np.maximum(own, usual)
    table.loc[use, list(mean)] = mean
    # The sign of the resistance follows the order of the electrodes.
    factor = work.survey().geometric_factor[use]
    table.loc[use, "resistance"] = mean["resistivity"] / factor
    extra = keys.index[keys.duplicated()]
    work.table = table.drop(index=extra)
    return (
        f"{len(extra)} repeat(s) joined. One value has an error of "
        f"about {100 * usual:.2g} %."
    )


def _join_chargeability(
    table: pd.DataFrame, keys: pd.Series, mean: pd.DataFrame
) -> None:
    """Join the chargeabilities, where a poor repeat counts less."""
    value = table["chargeability"]
    # Without a floor, one curve could count as if it had no error.
    error = table[_IP_ERROR].clip(lower=_SURE)
    weight = 1 / error**2
    total = weight.groupby(keys).transform("sum")
    joined = (weight * value).groupby(keys).transform("sum") / total
    away = weight * (value - joined) ** 2
    scatter = np.sqrt(away.groupby(keys).transform("sum") / total)
    mean["chargeability"] = joined
    mean[_IP_ERROR] = np.maximum(1 / np.sqrt(total), scatter)


@step(
    "move_electrodes",
    "Move the electrodes",
    group="Correct",
    kinds=_MOVED,
    options=(
        Option("by", "Distance", 0.0, unit="m"),
        Option(
            "only",
            "Only those at",
            None,
            "text",
            unit="m",
            tip="Distances of the electrodes to move, such as 10, 45.",
            empty="all, with the ground",
        ),
    ),
)
def move_electrodes(work: Work, *, by: float, only: str | None) -> str:
    """Move all the line, or some electrodes that were planted at
    another place. The resistance stays and the resistivity follows.
    """
    if only is None:
        _place(work, lambda x: x + by, ground=True)
        return f"The line moved by {by:g} m."
    moved = read_places(work, only)
    known = work.survey().electrodes["x"].to_numpy()
    stay = known[~np.isin(known, moved)]
    for one in moved:
        if stay.size and np.abs(stay - one - by).min() < 0.01:
            raise ValidationError(
                f"There is already an electrode at {one + by:g} m."
            )
    _place(work, lambda x: np.where(np.isin(x, moved), x + by, x))
    return f"{len(moved)} electrode(s) moved by {by:g} m."


@step(
    "scale_electrodes",
    "Correct the spacing",
    group="Correct",
    kinds=_MOVED,
    options=(
        Option(
            "spacing",
            "True spacing",
            None,
            low=0.001,
            unit="m",
            tip="Distance between two electrodes, side by side.",
            empty="the same",
        ),
    ),
)
def scale_electrodes(work: Work, *, spacing: float | None) -> str:
    """Give the true spacing of the electrodes, when the instrument had
    another one. The first electrode stays at its place.
    """
    if work.is_buried:
        raise ValidationError(
            "The electrodes of a borehole have their own spacing. "
            "Correct their depths in the file."
        )
    survey = work.survey()
    x, before = survey.stations, survey.spacing
    if spacing is None:
        return f"The spacing is {before:g} m. Nothing changed."
    ratio = spacing / before
    _place(work, lambda p: x[0] + (p - x[0]) * ratio, ground=True)
    return f"The spacing was {before:g} m and is now {spacing:g} m."


@step(
    "reverse_line",
    "Reverse the line",
    group="Correct",
    kinds=_MOVED,
)
def reverse_line(work: Work) -> str:
    """Start from the other end, with the ground. The values stay the
    same. Use it to draw lines side by side in one direction.
    """
    x = work.survey().electrodes["x"].to_numpy()
    _place(work, lambda p: x[0] + x[-1] - p, ground=True)
    return f"The electrode at {x[-1]:g} m is now at {x[0]:g} m."


def _place(
    work: Work,
    move: Callable[[NDArray], NDArray],
    *,
    ground: bool = False,
) -> None:
    """Change the places. The far electrodes stay far."""
    for name in POLES:
        places = move(work.table[name].to_numpy(dtype=float))
        work.table[name] = np.round(places, 6)
    if ground and work.known:
        work.known = move_known(work.known, move)
    if ground and work.coordinates is not None:
        work.coordinates = work.coordinates.assign(
            x=move(work.coordinates["x"].to_numpy(dtype=float))
        ).sort_values("x", ignore_index=True)
    if ground and work.topography is not None:
        x = np.round(move(work.topography["x"].to_numpy()), 6)
        work.topography = work.topography.assign(x=x).sort_values(
            "x", ignore_index=True
        )


@step(
    "error_model",
    "Error of all the values",
    group="Errors",
    kinds=("line",),
    options=(
        Option(
            "percent",
            "Part of the value",
            3.0,
            low=0.01,
            high=100,
            unit="%",
        ),
        Option(
            "floor",
            "Smallest error",
            0.0,
            low=0,
            unit="ohm",
            tip="Error of the resistance, even when it is very small. "
            "The noise of the voltage divided by the current.",
        ),
        _KNOWN,
    ),
)
def error_model(
    work: Work, *, percent: float, floor: float, known: str
) -> str:
    """Give each value an error: a part of the value, and a smallest
    one in ohm. The inversion fits a value less when its error is
    larger.
    """
    error = _set_error(work, percent / 100, floor, known)
    return f"The middle error is {100 * np.median(error):.2g} %."


def _set_error(
    work: Work, part: float, floor: float, known: str
) -> NDArray:
    size = np.abs(work.table["resistance"].to_numpy(dtype=float))
    # A resistance of zero has no error that is a part of it.
    size = np.maximum(size, 1e-12)
    error = part + floor / size
    if known == "larger" and "error" in work.table:
        error = np.maximum(error, work.table["error"])
    work.table["error"] = error
    return np.asarray(error)[work.use]


@step(
    "reciprocal_errors",
    "Error from the reciprocals",
    group="Errors",
    kinds=("line",),
    options=(_KNOWN,),
)
def reciprocal_errors(work: Work, *, known: str) -> str:
    """Find the error of all the values from the pairs where AB and MN
    are exchanged. Do it before you average the repeats.
    """
    pairs = pair_reciprocals(work)
    if len(pairs) < FEW_PAIRS:
        return (
            f"{len(pairs)} reciprocal pair(s), and {FEW_PAIRS} are "
            "needed. Nothing changed."
        )
    part, floor = fit_reciprocals(pairs)
    error = _set_error(work, part, floor, known)
    return (
        f"Error of {100 * part:.2g} % and {floor:.2g} ohm from "
        f"{len(pairs)} pairs. The middle error is "
        f"{100 * np.median(error):.2g} %."
    )
