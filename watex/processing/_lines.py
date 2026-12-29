"""Steps for lines of electrodes: what to leave out."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import ValidationError

# These modules add their steps to the list too.
from . import _lines_correct, _lines_decay, _lines_ip  # noqa: F401
from ._lines_tools import (
    FEW_PAIRS,
    LINES,
    fit_reciprocals,
    gaps,
    pair_reciprocals,
    read_places,
    reciprocal_keys,
    spread,
)
from ._work import DEPTHS, POLES, Option, Work, step

_LOW = Option("low", "From", None, unit="m", empty="start")
_HIGH = Option("high", "To", None, unit="m", empty="end")
#: Least number of values to look for bad electrodes.
_FEW = 20
#: Times its neighbours where a value can not be good.
_ALWAYS = 20.0
_NO_PAIR = "These data have no reciprocal. Nothing changed."


@step(
    "geometry",
    "Large geometric factor",
    group="Reject",
    kinds=LINES,
    options=(
        Option(
            "most",
            "Most",
            None,
            low=1,
            unit="m",
            tip="The voltage is small when the factor is large, so "
            "the noise is large too. When empty, it is 5000 times the "
            "distance between two electrodes.",
            empty="found from the data",
        ),
    ),
)
def geometry(work: Work, *, most: float | None) -> str:
    """Reject the measurements whose geometric factor is too large.
    Their voltage was too small for a good reading.
    """
    survey = work.survey()
    if most is None:
        # A dipole-dipole with a separation of 10 has a factor of 4147
        # times its dipole.
        most = 5000 * survey.spacing
    count = work.reject(np.abs(survey.geometric_factor) > most)
    return f"{count} measurement(s) with a factor over {most:g} m."


@step(
    "negative",
    "Negative resistivities",
    group="Reject",
    kinds=LINES,
)
def negative(work: Work) -> str:
    """Reject the resistivities that are zero or negative. They are
    mostly noise or a bad contact, and the inversion uses logarithms.
    """
    wrong = work.table["resistivity"].to_numpy() <= 0
    many = wrong[work.use].mean() > 0.5
    count = work.reject(wrong)
    note = f"{count} negative or zero value(s) rejected."
    if many:
        note += (
            " Most values were negative: undo, then use "
            "'exchange_sign'."
        )
    return note


@step(
    "line_spikes",
    "Spikes against the neighbours",
    group="Reject",
    kinds=LINES,
    options=(
        Option(
            "times",
            "Limit",
            5.0,
            low=1,
            unit="times the usual gap",
            tip="Lower rejects more. The usual gap is measured on the "
            "line itself, and near each value. A value more than 20 "
            "times its neighbours is always rejected.",
        ),
        Option(
            "least",
            "Smallest gap",
            20.0,
            low=0,
            unit="%",
            tip="A value that is closer than this to its neighbours "
            "is always kept.",
        ),
        Option(
            "neighbours",
            "Neighbours",
            8,
            "whole",
            low=5,
            high=50,
            tip="Values of the pseudosection to compare with.",
        ),
    ),
)
def line_spikes(
    work: Work, *, times: float, least: float, neighbours: int
) -> str:
    """Reject a resistivity that is far from its neighbours on the
    pseudosection. Reject the bad electrodes first: they give many
    wrong values side by side.
    """
    good = work.use & (work.table["resistivity"] > 0).to_numpy()
    if good.sum() <= neighbours:
        return "Too few values to compare. Nothing changed."
    rows = np.flatnonzero(good)
    values = np.log(work.table["resistivity"].to_numpy()[rows])
    gap, usual = gaps(work, rows, values, neighbours)
    # Large errors side by side make the usual gap too large.
    limit = np.minimum(times * usual, np.log(_ALWAYS))
    limit = np.maximum(limit, np.log1p(least / 100))
    count = work.reject(rows[np.abs(gap) > limit])
    return f"{count} spike(s) of {len(rows)} values rejected."


@step(
    "bad_electrodes",
    "Bad electrodes",
    group="Reject",
    kinds=LINES,
    options=(
        Option(
            "places",
            "Electrodes at",
            None,
            "text",
            unit="m",
            tip="Distances of the electrodes to leave out, such as "
            "10, 45. Leave it empty to find them. In a borehole, add "
            "the depth: 10:3 is 3 m deep.",
            empty="found from the data",
        ),
        Option(
            "times",
            "Limit",
            3.0,
            low=1.5,
            unit="times the others",
            tip="An electrode is bad when its values are this many "
            "times farther from their neighbours than the others are. "
            "Used only when no electrode is given.",
        ),
    ),
)
def bad_electrodes(
    work: Work, *, places: str | None, times: float
) -> str:
    """Reject all the values of the electrodes with a bad contact.
    They leave slanted lines of wrong values on the pseudosection.
    """
    x = work.table[list(POLES)].to_numpy()
    if places is None:
        found = find_electrodes(work, times)
    elif work.is_buried:
        return _leave_buried(work, places)
    else:
        found = read_places(work, places)
    if not found:
        return "No bad electrode found."
    count = work.reject(np.isin(x, found).any(axis=1))
    names = ", ".join(f"{one:g}" for one in found)
    return f"Electrode(s) at {names} m: {count} value(s) rejected."


def _leave_buried(work: Work, text: str) -> str:
    """Reject electrodes at a distance and a depth, as ``10:3``."""
    x = work.table[list(POLES)].to_numpy(float)
    deep = work.table[list(DEPTHS)].fillna(0).to_numpy(float)
    wrong = np.zeros(len(x), dtype=bool)
    names = text.replace(";", ",").split(",")
    for name in names:
        try:
            place, _, depth = name.partition(":")
            place, depth = float(place), float(depth or 0)
        except ValueError:
            raise ValidationError(
                "Write the electrodes as a distance and a depth, such "
                f"as '10:3, 10:4', not {text!r}."
            ) from None
        here = np.abs(x - place) < 0.01
        here &= np.abs(deep - depth) < 0.01
        if not here.any():
            raise ValidationError(
                f"There is no electrode at {place:g} m, {depth:g} m "
                "deep."
            )
        wrong |= here.any(axis=1)
    count = work.reject(wrong)
    names = ", ".join(name.strip() for name in names)
    return f"Electrode(s) at {names}: {count} value(s) rejected."


def find_electrodes(work: Work, times: float = 3.0) -> list[float]:
    """Return the places of the electrodes with a bad contact.

    The worst electrode is found first, then the next one without
    its values. The sides of a body in the ground do not count.
    """
    x = work.table[list(POLES)].to_numpy()
    values = work.table["resistivity"].to_numpy(dtype=float)
    good = work.use
    all_places = np.unique(x[good][np.isfinite(x[good])])
    found: list[float] = []
    while len(found) < len(all_places) // 4:
        rows = np.flatnonzero(good & (values > 0))
        if len(rows) < _FEW:
            break
        # A negative value is as wrong as one that is far too large.
        gap = np.full(len(x), 10.0)
        gap[rows], _ = gaps(
            work, rows, np.log(values[rows]), 8, layers=False
        )
        worst = _worst_electrode(gap, x, good, times)
        if worst is None:
            break
        found.append(worst)
        good = good & ~(x == worst).any(axis=1)
    return sorted(found)


def _worst_electrode(
    gap: NDArray, x: NDArray, good: NDArray, times: float
) -> float | None:
    """Return the electrode with the largest gaps, if it is bad."""
    size = np.abs(gap)
    places = np.unique(x[good][np.isfinite(x[good])])
    here = [good & (x == one).any(axis=1) for one in places]
    worst, most = None, np.log(1.1)
    for i, mine in enumerate(here):
        if mine.sum() < 5 or mine.sum() == good.sum():
            continue
        middle = np.median(size[mine])
        if middle < most or middle < times * np.median(
            size[good & ~mine]
        ):
            continue
        # A vertical limit of the ground gives large gaps too, but at
        # several electrodes side by side.
        beside = [
            np.median(size[one & ~mine])
            for one in here[max(i - 2, 0) : i] + here[i + 1 : i + 3]
            if (one & ~mine).sum() >= 3
        ]
        alone = middle >= 2 * max(beside, default=0.0)
        if alone and _is_erratic(gap[mine], x[mine] - places[i]):
            worst, most = float(places[i]), middle
    return worst


def _is_erratic(gap: NDArray, away: NDArray) -> bool:
    """Say if the gaps of an electrode jump from value to value.

    A body of the ground under the electrode gives large gaps too, but
    they change slowly when the other electrodes move away. ``away``
    has the distances to the electrode.
    """
    away = np.nan_to_num(away, nan=1e9)
    role = (away == 0).argmax(axis=1)
    current = away[:, 1] - away[:, 0]
    dipole = away[:, 3] - away[:, 2]
    order = np.lexsort(
        (np.abs(away).sum(axis=1), dipole, current, role)
    )
    jump = np.abs(np.diff(gap[order]))[np.diff(role[order]) == 0]
    # Independent gaps give 1.4 times their usual size.
    return jump.size > 0 and bool(
        np.median(jump) >= 0.85 * np.median(np.abs(gap))
    )


@step(
    "reciprocals",
    "Reciprocals that disagree",
    group="Reject",
    kinds=LINES,
    options=(
        Option(
            "most",
            "Largest difference",
            None,
            low=0,
            unit="%",
            tip="Difference of the two values, as a part of their "
            "mean. When empty, it is 3.5 times the usual one, "
            "larger for a small resistance, and at least 5 %.",
            empty="found from the data",
        ),
    ),
)
def reciprocals(work: Work, *, most: float | None) -> str:
    """Reject both values when the exchange of AB and MN changes the
    result too much. In theory, the two values are equal.
    """
    pairs = pair_reciprocals(work)
    if pairs.empty:
        return _NO_PAIR
    first, second = pairs["first"], pairs["second"]
    with np.errstate(divide="ignore", invalid="ignore"):
        part = 200 * np.abs((first - second) / (first + second))
    part = part.fillna(0)
    if most is not None:
        limit, words = most, f"more than {most:g} %"
    else:
        limit, words = _usual_difference(pairs, part), "too much"
    wrong = pairs.index[part > limit]
    count = work.reject(reciprocal_keys(work).isin(wrong).to_numpy())
    return (
        f"{len(wrong)} of {len(pairs)} pairs differ by {words}: "
        f"{count} value(s) rejected."
    )


def _usual_difference(pairs: pd.DataFrame, part: pd.Series) -> Any:
    """Return the largest normal difference of each pair (%)."""
    usual = spread(part)
    if len(pairs) >= FEW_PAIRS:
        share, floor = fit_reciprocals(pairs)
        size = (pairs["first"] + pairs["second"]).abs() / 2
        size = (size / pairs["factor"]).clip(lower=1e-12)
        # A difference has the errors of two values.
        usual = 100 * np.sqrt(2) * (share + floor / size)
    return np.maximum(5.0, 3.5 * usual)


@step(
    "weak_signal",
    "Weak signal",
    group="Reject",
    kinds=LINES,
    options=(
        Option("voltage", "Least voltage", 0.5, low=0, unit="mV"),
        Option(
            "current",
            "Least current",
            None,
            low=0,
            unit="mA",
            empty="no limit",
        ),
    ),
    needs=("voltage",),
)
def weak_signal(
    work: Work, *, voltage: float, current: float | None
) -> str:
    """Reject the values with a voltage or a current that is too small.
    The noise of the ground is then as large as the signal, and the
    repeated cycles do not always show it.
    """
    weak = work.table["voltage"].abs().to_numpy() < voltage
    if current is not None:
        if "current" not in work.table:
            raise ValidationError("These data have no current.")
        weak = weak | (work.table["current"].to_numpy() < current)
    return f"{work.reject(weak)} value(s) with a weak signal."


@step(
    "largest_error",
    "Largest error",
    group="Reject",
    kinds=LINES,
    options=(Option("most", "Most", 10.0, low=0, unit="%"),),
    needs=("error",),
)
def largest_error(work: Work, *, most: float) -> str:
    """Reject the values with a large error in the file. It comes from
    the repeated cycles of the current, or from another step.
    """
    count = work.reject(work.table["error"].to_numpy() > most / 100)
    return f"{count} value(s) with an error over {most:g} %."


@step(
    "distance_range",
    "Part of the line",
    group="Reject",
    kinds=LINES,
    options=(
        _LOW,
        _HIGH,
        Option(
            "inside",
            "What must be inside",
            "electrodes",
            "choice",
            choices={
                "electrodes": "All the electrodes",
                "middle": "The middle of the measurement",
            },
        ),
    ),
)
def distance_range(
    work: Work, *, low: float | None, high: float | None, inside: str
) -> str:
    """Keep only a part of the line. Electrodes that are very far
    away do not count.
    """
    low, high = _read_range(low, high)
    if inside == "middle":
        place = work.survey().pseudo_position()[["x"]].to_numpy()
    else:
        place = work.table[list(POLES)].to_numpy()
    # A far electrode has no place, and is never outside.
    outside = ((place < low) | (place > high)).any(axis=1)
    return f"{work.reject(outside)} value(s) outside of the range."


@step(
    "depth_range",
    "Range of pseudo-depth",
    group="Reject",
    kinds=LINES,
    options=(_LOW, _HIGH),
)
def depth_range(
    work: Work, *, low: float | None, high: float | None
) -> str:
    """Keep only a range of pseudo-depth, as on the pseudosection. The
    deepest values have the weakest voltage.
    """
    low, high = _read_range(low, high)
    depth = work.survey().pseudo_position()["depth"].to_numpy()
    outside = (depth < low) | (depth > high)
    return f"{work.reject(outside)} value(s) outside of the range."


def _read_range(
    low: float | None, high: float | None
) -> tuple[float, float]:
    if low is None and high is None:
        raise ValidationError("Give `low`, `high` or both.")
    low = -np.inf if low is None else low
    high = np.inf if high is None else high
    if not low < high:
        raise ValidationError(
            f"`low` must be less than `high`, got {low:g} and "
            f"{high:g}."
        )
    return low, high


@step(
    "independent",
    "Sums of other values",
    group="Reject",
    kinds=LINES,
)
def independent(work: Work) -> str:
    """Reject the values that others already give. For one current,
    the voltage from M1 to M3 is the sum of M1 to M2 and M2 to M3.
    """
    used = np.flatnonzero(work.use)
    kept = work.survey().select(used)._independent_rows()
    count = work.reject(np.delete(used, kept))
    return f"{count} value(s) that repeat others rejected."
