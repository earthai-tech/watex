"""Steps for soundings (VES) and profiles (ERP)."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ._points_curves import (
    LEAST,
    expect_sounding,
    find_segments,
    find_shifts,
    find_spikes,
    largest_change,
    mean_at,
    read_curve,
    replace_rows,
    rows_between,
    running_level,
    shift_of_each,
    smooth_curve,
    usual_step,
    write_curve,
)
from ._work import Option, Work, step

_POINTS = ("sounding", "profile")


# Steps for both ---------------------------------------------------


@step(
    "spikes",
    "Spikes",
    group="Reject",
    kinds=_POINTS,
    options=(
        Option(
            "action",
            "Do",
            "reject",
            "choice",
            choices={
                "reject": "Reject them",
                "replace": "Write what the neighbours say",
            },
        ),
        Option(
            "limit",
            "Limit",
            4.0,
            low=1,
            unit="times the noise",
            tip="Less finds more spikes, and more good values too.",
        ),
        Option(
            "least",
            "Smallest spike",
            20.0,
            low=1,
            unit="%",
            tip="A smaller difference is never a spike.",
        ),
        Option(
            "side",
            "Look for",
            "both",
            "choice",
            choices={
                "both": "High and low values",
                "high": "High values only",
                "low": "Low values only",
            },
            tip="On a profile, a low value at one station can be a "
            "narrow fracture. High values only will keep it.",
        ),
    ),
)
def spikes(
    work: Work, *, action: str, limit: float, least: float, side: str
) -> str:
    """Find single values far from what their neighbours say. The
    sides of an anomaly and the jumps of MN are not spikes.

    On a profile this is a Hampel filter (Pearson et al., 2016). On
    a sounding, the lines between the neighbours take the place of
    their median, because the curve rises and falls.
    """
    rows, x, y = read_curve(work)
    found, expected = find_spikes(work, rows, x, y, limit, least, side)
    if action == "reject":
        return f"{work.reject(rows[found])} spike(s) rejected."
    write_curve(work, rows[found], expected[found])
    return f"{int(found.sum())} spike(s) replaced."


@step(
    "smooth",
    "Smooth the curve",
    group="Smooth",
    kinds=_POINTS,
    options=(
        Option(
            "points",
            "Values",
            5,
            "whole",
            low=5,
            tip="How many neighbours make one value. More gives a "
            "smoother curve, and hides narrow anomalies.",
        ),
    ),
)
def smooth(work: Work, *, points: int) -> str:
    """Fit a small parabola around each value, to lower the noise.
    Reject the spikes first. The jumps of MN stay.
    """
    rows, x, y = read_curve(work)
    if len(np.unique(x)) < LEAST:
        raise ValidationError(
            f"Smoothing needs values at {LEAST} places or more."
        )
    shift = shift_of_each(work, rows, x, y)
    new = smooth_curve(x, y - shift, points) + shift
    write_curve(work, rows, new)
    return f"Curve smoothed: {largest_change(new - y)}% at most."


@step(
    "factor",
    "Multiply by a factor",
    group="Correct",
    kinds=_POINTS,
    options=(
        Option(
            "factor",
            "Factor",
            1.0,
            low=1e-6,
            tip="For example 0.5, if the geometric factor was twice "
            "too large.",
        ),
    ),
)
def factor(work: Work, *, factor: float) -> str:
    """Multiply all the resistivities by the same number, to correct
    a wrong geometric factor or unit.
    """
    work.table["resistivity"] = work.table["resistivity"] * factor
    return f"Resistivity multiplied by {factor:g}."


@step(
    "repeats",
    "Average the repeats",
    group="Correct",
    kinds=_POINTS,
)
def repeats(work: Work) -> str:
    """Replace the values measured twice at the same place by their
    mean. A sounding keeps one value for each MN.
    """
    keys = ["station"] if work.kind == "profile" else ["ab2", "mn2"]
    used = work.table[work.table["use"]]
    log = np.log(used["resistivity"])
    mean = np.exp(
        log.groupby([used[k] for k in keys], dropna=False).transform(
            "mean"
        )
    )
    first = ~used.duplicated(keys)
    work.table.loc[used.index, "resistivity"] = mean
    work.table = work.table.drop(index=used.index[~first])
    return f"{int((~first).sum())} repeat(s) joined."


# Steps for a sounding ---------------------------------------------


@step(
    "segments",
    "Join the MN segments",
    group="Correct",
    kinds=("sounding",),
    options=(
        Option(
            "to",
            "Move them to",
            "mean",
            "choice",
            choices={
                "mean": "Their mean",
                "smallest": "The smallest MN",
                "largest": "The largest MN",
            },
            tip="The segment that does not move. Nothing in the data "
            "says which one is right.",
        ),
        Option(
            "least",
            "Smallest jump",
            5.0,
            low=0,
            unit="%",
            tip="A smaller jump stays. It comes from the noise, or "
            "from the length of MN, which the inversion knows.",
        ),
        Option(
            "merge",
            "One value at each AB/2",
            False,
            "yes",
            tip="Average the values that share an AB/2 once moved.",
        ),
    ),
)
def segments(work: Work, *, to: str, least: float, merge: bool) -> str:
    """Move the parts of the curve measured with different MN, up or
    down, so that they agree where they share an AB/2.
    """
    rows, x, y = read_curve(work)
    names, segment = find_segments(work, rows)
    if len(names) < 2:
        return "Only one segment: nothing to join."
    shift, holes = find_shifts(x, y, segment, least)
    if to != "mean":
        shift = shift - shift[0 if to == "smallest" else -1]
    # Rejected values follow their segment.
    mn2 = work.table["mn2"].to_numpy(dtype=float)
    for name, one in zip(names, shift, strict=True):
        work.table.loc[mn2 == name, "resistivity"] *= np.exp(-one)
    moves = ", ".join(
        f"MN/2 = {name:g} m by {np.exp(-one):.3g}"
        for name, one in zip(names, shift, strict=True)
    )
    note = f"Segments multiplied: {moves}."
    if holes:
        note += (
            f" {holes} pair(s) share no AB/2: their curves were "
            "continued."
        )
    if merge:
        used = work.table.iloc[rows].sort_values(["ab2", "mn2"])
        log = np.log(used["resistivity"])
        mean = np.exp(log.groupby(used["ab2"]).transform("mean"))
        work.table.loc[used.index, "resistivity"] = mean
        extra = used.index[used.duplicated("ab2")]
        work.table = work.table.drop(index=extra)
        note += f" {len(extra)} value(s) merged."
    return note


@step(
    "steep",
    "Rise steeper than 45 degrees",
    group="Reject",
    kinds=("sounding",),
    options=(
        Option(
            "tolerance",
            "Tolerance",
            10.0,
            low=0,
            unit="%",
            tip="Allowed over the line at 45 degrees, for the noise "
            "of the measurements.",
        ),
    ),
)
def steep(work: Work, *, tolerance: float) -> str:
    """Reject the values that make the curve rise by more than 45
    degrees on logarithmic axes. No horizontal layers can do this.

    Over an insulating rock the apparent resistivity grows as AB/2,
    which is the line at 45 degrees. A fall can be steeper.
    """
    rows, x, y = read_curve(work)
    _, segment = find_segments(work, rows)
    left = np.arange(len(y))
    while len(left) > 1:
        # Rise from each row to each column, over the 45 degrees.
        rise = np.subtract.outer(y[left] - x[left], y[left] - x[left])
        over = rise.T - np.log1p(tolerance / 100)
        after = np.less.outer(x[left], x[left])
        same = np.equal.outer(segment[left], segment[left])
        over = np.where(after & same, over, 0).clip(0)
        wrong = (over > 0).sum(axis=0) + (over > 0).sum(axis=1)
        if not wrong.any():
            break
        shift = shift_of_each(work, rows[left], x[left], y[left])
        away = np.zeros(len(left))
        if len(left) >= LEAST:
            values = y[left] - shift
            away = np.abs(values - expect_sounding(x[left], values))
        # The value in most of the wrong pairs, then the farthest.
        worst = np.lexsort((away, wrong))[-1]
        left = np.delete(left, worst)
    lost = np.setdiff1d(np.arange(len(y)), left)
    count = work.reject(rows[lost])
    return f"{count} value(s) with a rise over 45 degrees."


def _outside(
    values: pd.Series, low: float | None, high: float | None
) -> NDArray:
    """Return what is out of the range, and refuse a wrong range."""
    if low is None and high is None:
        raise ValidationError("Give at least one end of the range.")
    if low is not None and high is not None and low > high:
        raise ValidationError(
            f"`low` ({low:g}) must be less than `high` ({high:g})."
        )
    out = np.zeros(len(values), dtype=bool)
    if low is not None:
        out |= values.to_numpy(dtype=float) < low
    if high is not None:
        out |= values.to_numpy(dtype=float) > high
    return out


@step(
    "spacings",
    "Range of AB/2",
    group="Reject",
    kinds=("sounding",),
    options=(
        Option("low", "From", None, low=0, unit="m", empty="first"),
        Option("high", "To", None, low=0, unit="m", empty="last"),
    ),
)
def spacings(
    work: Work, *, low: float | None, high: float | None
) -> str:
    """Keep only a range of AB/2, for example without the last
    values, where the current was too weak.
    """
    count = work.reject(_outside(work.table["ab2"], low, high))
    return f"{count} value(s) outside of the range of AB/2."


@step(
    "even_spacings",
    "Regular AB/2",
    group="Smooth",
    kinds=("sounding",),
    options=(
        Option(
            "per_decade",
            "Values per decade",
            10,
            "whole",
            low=3,
            high=100,
            tip="A decade is from 1 to 10 m, or from 10 to 100 m.",
        ),
    ),
)
def even_spacings(work: Work, *, per_decade: int) -> str:
    """Read the curve at AB/2 that are regular on a logarithmic axis.
    The MN segments are joined at their mean, and MN is lost.
    """
    from scipy.interpolate import PchipInterpolator

    rows, x, y = read_curve(work)
    places, values = mean_at(x, y - shift_of_each(work, rows, x, y))
    if len(places) < 3:
        raise ValidationError("This needs three AB/2 or more.")
    long = places[-1] - places[0]
    count = max(round(long / np.log(10) * per_decade) + 1, 3)
    at = np.linspace(places[0], places[-1], count)
    new = pd.DataFrame(
        {
            "ab2": np.exp(at),
            "mn2": np.nan,
            "resistivity": np.exp(
                PchipInterpolator(places, values)(at)
            ),
            "use": True,
        }
    )
    replace_rows(work, new)
    return f"{len(rows)} value(s) read again at {count} AB/2."


# Steps for a profile ----------------------------------------------


@step(
    "stations",
    "Range of stations",
    group="Reject",
    kinds=("profile",),
    options=(
        Option("low", "From", None, unit="m", empty="first"),
        Option("high", "To", None, unit="m", empty="last"),
        Option(
            "part",
            "Reject",
            "outside",
            "choice",
            choices={
                "outside": "What is outside",
                "inside": "What is inside",
            },
            tip="Inside is for a part spoiled by a fence, a pipe or a "
            "power line.",
        ),
    ),
)
def stations(
    work: Work, *, low: float | None, high: float | None, part: str
) -> str:
    """Keep only a part of the profile, or leave a part out."""
    out = _outside(work.table["station"], low, high)
    count = work.reject(out if part == "outside" else ~out)
    return f"{count} station(s) {part} of the range rejected."


_HOLES = Option(
    "most",
    "Largest hole",
    2,
    "whole",
    low=0,
    unit="stations",
    tip="A hole with more missing stations stays empty, because the "
    "ground there is not known.",
)


@step(
    "missing",
    "Fill the missing stations",
    group="Correct",
    kinds=("profile",),
    options=(_HOLES,),
)
def missing(work: Work, *, most: int) -> str:
    """Calculate the stations that were skipped or rejected, from
    their neighbours. The distance between stations is found.
    """
    places = np.unique(read_curve(work)[1])
    usual, at, kept = usual_step(places), [], 0
    for a, b in pairwise(places):
        # 1.5 steps is an irregular line, 1.75 steps is a hole.
        count = int((b - a) / usual + 0.25) - 1
        if count > most:
            kept += 1
        elif count > 0:
            at.extend(np.linspace(a, b, count + 2)[1:-1])
    note = f"{len(at)} station(s) filled, one each {usual:g} m."
    if at:
        new = rows_between(work, np.array(at))
        work.table = pd.concat([work.table, new], ignore_index=True)
        work.table = work.table.sort_values("station", kind="stable")
    if kept:
        note += f" {kept} larger hole(s) stay empty."
    return note


@step(
    "trend",
    "Remove the trend",
    group="Correct",
    kinds=("profile",),
    options=(
        Option(
            "length",
            "Length",
            None,
            low=0,
            unit="m",
            empty="straight line",
            tip="Empty removes a straight line. A length removes the "
            "slower changes than this distance: take five times the "
            "width of an anomaly, or more.",
        ),
    ),
)
def trend(work: Work, *, length: float | None) -> str:
    """Remove a slow change along the profile, so that anomalies are
    compared on the same level. The median does not change.

    The straight line is the median of all the slopes (Sen, 1968),
    so an anomaly does not turn it.
    """
    from scipy.stats import theilslopes

    rows, x, y = read_curve(work)
    usual = usual_step(x)
    if length is None:
        slope, _, low, high = theilslopes(y, x)
        if low <= 0 <= high:
            return "No clear trend: nothing changed."
        change = slope * (x - np.median(x))
        note = f"Trend of {100 * np.expm1(100 * slope):.3g}% per 100 m"
    else:
        if length < 6 * usual:
            raise ValidationError(
                f"`length` must be {6 * usual:g} m or more: six times "
                "the distance between stations."
            )
        change = running_level(x, y, length)
        note = f"Trend over {length:g} m"
    new = y - change
    new += np.median(y) - np.median(new)
    write_curve(work, rows, new)
    return f"{note} removed: {largest_change(new - y)}% at most."


@step(
    "even_stations",
    "Regular stations",
    group="Smooth",
    kinds=("profile",),
    options=(
        Option(
            "distance",
            "Distance",
            None,
            low=0.01,
            unit="m",
            empty="the usual one",
        ),
        _HOLES,
    ),
)
def even_stations(
    work: Work, *, distance: float | None, most: int
) -> str:
    """Read the profile at stations with the same distance between
    them, from the first station.
    """
    rows, x, _ = read_curve(work)
    places, usual = np.unique(x), usual_step(x)
    if distance is None:
        distance = usual
    long = places[-1] - places[0]
    count = int(long / distance + 1e-6) + 1
    if count < 2 or count > 100_000:
        raise ValidationError(
            f"`distance` of {distance:g} m does not suit a profile of "
            f"{long:g} m."
        )
    at = places[0] + distance * np.arange(count)
    at = np.minimum(at, places[-1])
    after = np.searchsorted(places, at).clip(1)
    hole = places[after] - places[after - 1]
    away = np.minimum(places[after] - at, at - places[after - 1])
    good = (hole < (most + 1.75) * usual) | (away < 1e-6 * usual)
    replace_rows(work, rows_between(work, at[good]))
    return (
        f"{len(rows)} value(s) read again at {int(good.sum())} "
        f"stations, one each {distance:g} m."
    )


@step(
    "move_stations",
    "Move or reverse the line",
    group="Edit",
    kinds=("profile",),
    options=(
        Option("shift", "Move by", 0.0, unit="m"),
        Option(
            "scale",
            "Multiply the distances by",
            1.0,
            low=1e-6,
            tip="For example 2, if the stations were 10 m apart and "
            "the file says 5 m.",
        ),
        Option(
            "reverse",
            "Exchange the two ends",
            False,
            "yes",
            tip="For a line measured from the other end.",
        ),
    ),
)
def move_stations(
    work: Work, *, shift: float, scale: float, reverse: bool
) -> str:
    """Correct the places of the stations. The resistivities and the
    coordinates stay with their station.
    """
    place = work.table["station"].to_numpy(dtype=float)
    first, last = place.min(), place.max()
    if reverse:
        place = first + last - place
    place = first + scale * (place - first) + shift
    work.table["station"] = place
    work.table = work.table.sort_values("station", kind="stable")
    note = "Line reversed: it" if reverse else "The line"
    return f"{note} goes from {place.min():g} to {place.max():g} m."
