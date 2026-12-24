"""Tables and figures of the work in the field."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..exceptions import ValidationError
from ..plotting import DATA, MARK, fit_log_axis
from ..plotting._look import read_look
from ..processing._work import Work
from ..survey import ElectricalSurvey
from ._common import (
    INSTRUMENT,
    LINES,
    MAD,
    compare,
    enough,
    frame,
    is_log,
    patterns,
    pick,
    quantity,
    split,
)
from ._registry import view

#: An electrode is to check if its measurements are this many times
#: farther from their neighbours than usual.
_BAD = 3.0
_FEWEST = 4

# -- electrodes -----------------------------------------------------


def judge_electrodes(work: Work) -> pd.DataFrame:
    """Return the quality of each electrode.

    A bad electrode spoils all the measurements that use it, and each
    of them has three other electrodes. So the worst electrode is
    found first, then its measurements are left out and the next one
    is looked for.
    """
    survey = work.survey()
    rows = survey.data[list("abmn")].to_numpy()
    count = len(survey.electrodes)
    near = compare(work)
    # Where the ground changes fast, the limit is softer.
    usual = near.usual * np.sqrt(np.fmax(1, near.around / near.usual))
    size = np.minimum(np.abs(near.residual) / usual, 10)
    size[near.wrong] = 10
    known = np.isfinite(size)
    uses = [(rows == i).any(axis=1) for i in range(count)]

    def middles(left: np.ndarray) -> np.ndarray:
        out = np.zeros(count)
        for i, one in enumerate(uses):
            some = size[one & left]
            if len(some) >= _FEWEST:
                out[i] = np.median(some)
        return out

    first = middles(known)
    left, bad = known.copy(), np.zeros(count, dtype=bool)
    for _ in range(count // 4):
        now = middles(left)
        worst = int(now.argmax())
        if now[worst] < _BAD * np.median(size[left]):
            break
        bad[worst] = True
        left &= ~uses[worst]
        if not left.any():
            break
    percent = near.percent
    out = []
    for i, one in enumerate(uses):
        some = percent[one & np.isfinite(percent)]
        out.append(
            {
                "electrode": i + 1,
                "x": survey.electrodes["x"].iloc[i],
                "current": int((rows[:, :2] == i).sum()),
                "potential": int((rows[:, 2:] == i).sum()),
                "rejected_percent": 100 * (~work.use[one]).mean()
                if one.any()
                else 0.0,
                "difference_percent": np.median(some)
                if some.size
                else np.nan,
                "ratio": first[i] / np.median(size[known]),
                "check": bool(bad[i]),
            }
        )
    return frame(out, "electrode")


@view(
    "electrodes",
    "Quality of each electrode",
    group="Operation",
    makes="table",
    kinds=LINES,
    when=enough,
)
def electrodes(work: Work) -> pd.DataFrame:
    """How far the measurements of each electrode are from their
    neighbours. One over 3 times the usual difference is to check:
    poor contact, wrong place, or a sharp limit in the ground.
    """
    return judge_electrodes(work)


@view(
    "electrode_plot",
    "Quality of each electrode",
    group="Operation",
    makes="figure",
    kinds=LINES,
    when=enough,
)
def electrode_plot(work: Work, ax: Any) -> None:
    """One bar for each electrode: the usual difference between its
    measurements and their neighbours. A bar that stands alone is a
    bad electrode.
    """
    look = read_look({})
    table = judge_electrodes(work)
    x = table["x"].to_numpy()
    width = 0.75 * np.median(np.diff(x))
    height = table["difference_percent"].fillna(0).to_numpy()
    for rows, color, text in (
        (~table["check"].to_numpy(), DATA, "Usual"),
        (table["check"].to_numpy(), MARK, "To check"),
    ):
        if rows.any():
            ax.bar(
                x[rows],
                height[rows],
                width=width,
                color=color,
                label=look.say(text),
            )
    ax.axhline(
        np.median(height),
        color=look.color("outlet"),
        linewidth=1,
        linestyle="--",
        label=look.say("Median"),
    )
    ax.set_xlabel(look.say("Place of the electrode (m)"))
    ax.set_ylabel(look.say("Difference from the neighbours (%)"))
    title = look.say(
        "{n} of {m} electrodes to check",
        n=int(table["check"].sum()),
        m=len(table),
    )
    look.finish(ax, look.heading(title), grid="y")


# -- coverage -------------------------------------------------------


def find_missing(work: Work) -> pd.DataFrame:
    """Return ``x`` and ``depth`` of holes in a regular line.

    A hole is a place where the same array, moved by its usual step,
    has a measurement before and after, but none there.
    """
    empty = pd.DataFrame({"x": [], "depth": []}, dtype=float)
    if work.kind == "sounding":
        return empty
    if work.kind == "profile":
        x = np.unique(work.table["station"].round(3))
        if len(x) < _FEWEST:
            return empty
        gap = np.diff(x)
        step = np.median(gap)
        out = [
            x[i] + step * np.arange(1, round(gap[i] / step))
            for i in np.flatnonzero(gap > 1.5 * step)
        ]
        if not out:
            return empty
        return pd.DataFrame({"x": np.concatenate(out), "depth": 0.0})
    survey = work.survey()
    rows = _join_reciprocals(survey.data[list("abmn")].to_numpy())
    number, start = patterns(rows)
    x = np.append(survey.electrodes["x"].to_numpy(), np.nan)
    holes = []
    for one in range(number.max() + 1):
        inside = np.flatnonzero(number == one)
        places = np.unique(start[inside])
        if len(places) < _FEWEST:
            continue
        gaps, counts = np.unique(np.diff(places), return_counts=True)
        step = gaps[counts.argmax()]
        # Without a usual step, nothing is missing.
        if counts.max() < 0.6 * counts.sum():
            continue
        wanted = np.arange(places[0], places[-1] + 1, step)
        lost = np.setdiff1d(wanted, places)
        first = rows[inside[0]]
        moved = first + (lost - start[inside[0]])[:, None]
        moved[:, first < 0] = -1
        holes.append(moved)
    holes = np.concatenate(holes) if holes else np.empty((0, 4), int)
    if not len(holes):
        return empty
    table = pd.DataFrame(x[holes], columns=list("abmn"))
    # The far electrode of a dipole must be B or N.
    for near, away in (("a", "b"), ("m", "n")):
        empty_one = table[near].isna()
        table.loc[empty_one, near] = table.loc[empty_one, away]
        table.loc[empty_one, away] = np.nan
    # On the same ground, so that the depths agree.
    return ElectricalSurvey(table, survey.topography).pseudo_position()


def _join_reciprocals(rows: np.ndarray) -> np.ndarray:
    """Give the same order to arrays that measure the same thing."""
    pairs = np.sort(rows.reshape(-1, 2, 2), axis=2)
    one, two = pairs[:, 0], pairs[:, 1]
    later = (one[:, 0] > two[:, 0]) | (
        (one[:, 0] == two[:, 0]) & (one[:, 1] > two[:, 1])
    )
    first = np.where(later[:, None], two, one)
    second = np.where(later[:, None], one, two)
    return np.column_stack([first, second])


@view(
    "coverage",
    "Coverage of each depth",
    group="Operation",
    makes="table",
)
def coverage(work: Work) -> pd.DataFrame:
    """Measurements made, used and missing at each depth, or in each
    decade of AB/2. A profile has one row.
    """
    holes = find_missing(work)
    if work.kind == "profile":
        x = work.table["station"]
        return pd.DataFrame(
            {
                "from": [x.min()],
                "to": [x.max()],
                "measured": [len(x)],
                "used": [int(work.use.sum())],
                "missing": [len(holes)],
                "used_percent": [
                    100 * work.use.sum() / (len(x) + len(holes))
                ],
            },
            index=pd.Index(["Profile"], name="part"),
        )
    depth = quantity(work, "depth")
    if work.kind == "sounding":
        decade = np.floor(np.log10(depth) + 1e-9)
        parts = [(10.0**d, decade == d) for d in np.unique(decade)]
    else:
        parts = split(depth)
    rows = []
    ends = [depth[inside].max() for _, inside in parts]
    level = np.searchsorted(
        np.array(ends) * (1 + 1e-6), holes["depth"].to_numpy()
    ).clip(max=len(parts) - 1)
    for i, (middle, inside) in enumerate(parts):
        used = int((inside & work.use).sum())
        lost = int((level == i).sum())
        made = int(inside.sum())
        rows.append(
            {
                "depth": middle,
                "measured": made,
                "used": used,
                "missing": lost,
                "used_percent": 100 * used / (made + lost),
            }
        )
    table = frame(rows, "depth")
    if work.kind == "sounding":
        table.index.name = "ab2_from"
    return table


@view(
    "coverage_map",
    "Used, rejected and missing",
    group="Operation",
    makes="figure",
    kinds=("profile", *LINES),
)
def coverage_map(work: Work, ax: Any) -> None:
    """Every measurement at its place. A hole in the points is a part
    of the section that the inversion only guesses.
    """
    look = read_look({})
    x = quantity(work, "position")
    holes = find_missing(work)
    if work.is_line:
        y = quantity(work, "depth")
        ax.set_ylim(1.06 * max(y.max(), holes["depth"].max() or 0), 0)
        ax.set_ylabel(look.say("Pseudo-depth (m)"))
    else:
        y = work.table["resistivity"].to_numpy(float)
        ax.set_ylabel(look.say("Apparent resistivity (ohm.m)"))
        holes["depth"] = np.interp(holes["x"], *_sorted(x, y))
    for places, height, text, options in (
        (
            x[work.use],
            y[work.use],
            "Used",
            {"marker": "o", "color": DATA, "markersize": 4},
        ),
        (
            x[~work.use],
            y[~work.use],
            "Rejected",
            {"marker": "x", "color": MARK, "markersize": 6},
        ),
        (
            holes["x"],
            holes["depth"],
            "Missing",
            {
                "marker": "s",
                "color": "#c0392b",
                "markerfacecolor": "none",
                "markersize": 5,
            },
        ),
    ):
        if len(places):
            ax.plot(
                places,
                height,
                linestyle="none",
                label=look.say(text),
                **options,
            )
    ax.set_xlabel(look.say("Distance (m)"))
    total = len(x) + len(holes)
    title = look.say(
        "{p:.0f} % of the places are used",
        p=100 * work.use.sum() / total,
    )
    look.finish(ax, look.heading(title))


def _sorted(x: np.ndarray, y: np.ndarray) -> tuple:
    order = np.argsort(x)
    return x[order], y[order]


# -- instrument -----------------------------------------------------

#: Limit, if more is better, and advice.
USUAL = {
    "deviation": (
        5.0,
        False,
        "The stacks do not agree. Add stacks, and wait after rain or "
        "near a source of noise.",
    ),
    "contact": (
        10.0,
        False,
        "The electrodes have a poor contact. Water them, push them "
        "deeper, or add electrodes beside them.",
    ),
    "voltage": (
        1.0,
        True,
        "The voltage is very small. Use more current, or a longer MN.",
    ),
    "current": (
        10.0,
        True,
        "The current is small. Improve the contact of A and B.",
    ),
    "stack": (
        3.0,
        True,
        "There are too few stacks to know the error.",
    ),
}


def judge_instrument(work: Work) -> pd.DataFrame:
    """Compare what the instrument says with the usual limits."""
    rows = []
    for name, (limit, more, advice) in USUAL.items():
        if name not in work.table:
            continue
        values = np.abs(quantity(work, name)[work.use])
        values = values[np.isfinite(values)]
        if not values.size:
            continue
        wrong = values < limit if more else values > limit
        share = 100 * wrong.mean()
        rows.append(
            {
                "quantity": name,
                "what": INSTRUMENT[name],
                "count": values.size,
                "median": np.median(values),
                "worst_tenth": np.percentile(
                    values, 10 if more else 90
                ),
                "limit": limit,
                "beyond_percent": share,
                "advice": advice if share > 10 else "",
            }
        )
    return frame(rows, "quantity") if rows else pd.DataFrame()


def _has_instrument(work: Work) -> bool:
    return any(name in work.table for name in USUAL)


@view(
    "instrument",
    "Current, voltage and contacts",
    group="Operation",
    makes="table",
    when=_has_instrument,
)
def instrument(work: Work) -> pd.DataFrame:
    """What the instrument wrote, against usual limits: deviation of
    the stacks under 5 %, contact under 10 kohm, voltage over 1 mV,
    current over 10 mA, 3 stacks or more.
    """
    table = judge_instrument(work)
    if table.empty:
        raise ValidationError("The instrument wrote no value.")
    return table


@view(
    "instrument_plot",
    "Instrument along the line",
    group="Operation",
    makes="figure",
    options=(
        pick(
            "column",
            "Value",
            {"auto": "The first in the file", **INSTRUMENT},
            "auto",
        ),
        pick(
            "against",
            "Against",
            {
                "position": "Distance",
                "order": "Order of the measurements",
            },
            "position",
        ),
    ),
    when=_has_instrument,
)
def instrument_plot(
    work: Work, ax: Any, *, column: str, against: str
) -> None:
    """One value of the instrument for each measurement. Bad values at
    one place come from the ground or an electrode, and bad values at
    one moment from the instrument or the weather.
    """
    look = read_look({})
    if column == "auto":
        column = next(n for n in USUAL if n in work.table)
    values = quantity(work, column)
    if column != "sp":
        values = np.abs(values)
    if work.kind == "sounding" or against == "order":
        x = np.arange(1, len(values) + 1)
        name = "Order of the measurements"
    else:
        x, name = quantity(work, "position"), "Distance (m)"
    use = work.use & np.isfinite(values)
    if not use.any():
        raise ValidationError(f"No measurement has a {column}.")
    if is_log(column, values[use]):
        fit_log_axis(ax.yaxis, values[use])
    ax.plot(
        x[use],
        values[use],
        linestyle="none",
        marker="o",
        markersize=4,
        color=DATA,
        label=look.say("Measurements in use"),
    )
    if column in USUAL:
        limit, more, _ = USUAL[column]
        wrong = use & (values < limit if more else values > limit)
        if wrong.any():
            ax.plot(
                x[wrong],
                values[wrong],
                linestyle="none",
                marker="o",
                markersize=5,
                color=MARK,
                label=look.say("Beyond the usual limit"),
            )
        low, high = ax.get_ylim()
        if low < limit < high:
            ax.axhline(
                limit,
                color=MARK,
                linewidth=1.2,
                linestyle="--",
                label=look.say("Usual limit"),
            )
    ax.set_xlabel(look.say(name))
    ax.set_ylabel(look.say(INSTRUMENT[column]))
    look.finish(ax, look.heading(look.say(INSTRUMENT[column])))


# -- time -----------------------------------------------------------


def _times(work: Work) -> pd.Series:
    return work.table["date"].dropna().sort_values()


def _has_times(work: Work) -> bool:
    return "date" in work.table and _times(work).nunique() > 1


@view(
    "progress",
    "Progress of the work",
    group="Operation",
    makes="table",
    when=_has_times,
)
def progress(work: Work) -> pd.DataFrame:
    """Start, end and speed of each day, with its longest stop and the
    share of its measurements that are still used.
    """
    times = _times(work)
    rows = []
    for day, some in times.groupby(times.dt.date):
        hours = (some.iloc[-1] - some.iloc[0]).total_seconds() / 3600
        stops = some.diff().dt.total_seconds().max() / 60
        rows.append(
            {
                "day": str(day),
                "start": some.iloc[0].strftime("%H:%M"),
                "end": some.iloc[-1].strftime("%H:%M"),
                "measurements": len(some),
                "each_hour": len(some) / hours if hours else np.nan,
                "longest_stop_min": stops,
                "used_percent": 100
                * work.table.loc[some.index, "use"].mean(),
            }
        )
    return frame(rows, "day")


@view(
    "progress_plot",
    "Progress of the work",
    group="Operation",
    makes="figure",
    when=_has_times,
)
def progress_plot(work: Work, ax: Any) -> None:
    """Measurements made since the start. A flat part is a stop, and
    many rejected ones together show a bad moment.
    """
    look = read_look({})
    times = _times(work)
    count = np.arange(1, len(times) + 1)
    ax.step(
        times,
        count,
        where="post",
        color=DATA,
        linewidth=look.line_width + 0.4,
        label=look.say("Measurements made"),
    )
    lost = ~work.table.loc[times.index, "use"].to_numpy(dtype=bool)
    if lost.any():
        ax.plot(
            times[lost],
            count[lost],
            linestyle="none",
            marker="x",
            color=MARK,
            label=look.say("Rejected"),
        )
    look.dates(ax)
    ax.set_ylabel(look.say("Number of measurements"))
    ax.set_ylim(0, None)
    look.finish(ax, look.heading(look.say("Progress of the work")))


# -- recordings -----------------------------------------------------


@view(
    "recordings",
    "Quality of each recording",
    group="Operation",
    makes="table",
    kinds=("recordings",),
)
def recordings(work: Work) -> pd.DataFrame:
    """Current of each recording, its repeats, and how far they are
    from each other. Large differences are noise during the recording.
    """
    used = work.table[work.use]
    rows = []
    for shot in work.recordings.shots:
        size = np.abs(shot.current)
        ratio = shot.voltage / np.where(size > 0, shot.current, np.nan)
        apart = _spread(ratio)
        good = apart[np.isfinite(apart)]
        rows.append(
            {
                "name": shot.name,
                "a": shot.a,
                "channels": len(shot.m),
                "used": int(
                    np.isclose(used["a"], shot.a, atol=1e-3).sum()
                ),
                "repeats": len(shot.current),
                "current_ma": 1000 * float(size.mean()),
                "current_change_percent": 100
                * float(np.ptp(size.mean(axis=1)) / size.mean()),
                "difference_percent": float(np.median(good))
                if good.size
                else np.nan,
            }
        )
    return frame(rows, "name")


def _spread(ratio: np.ndarray) -> np.ndarray:
    """Return how far the repeats are, for each channel (%)."""
    if ratio.shape[1] < 2:
        return np.full(len(ratio), np.nan)
    middle = np.median(ratio.real, axis=1) + 1j * np.median(
        ratio.imag, axis=1
    )
    away = np.abs(ratio - middle[:, None])
    size = np.maximum(np.abs(middle), 1e-300)
    # The middle one is not independent if there are few repeats.
    return 100 * np.median(
        MAD * np.median(away, axis=1) / size, axis=1
    )


@view(
    "recording_plot",
    "Quality of each recording",
    group="Operation",
    makes="figure",
    kinds=("recordings",),
    panels=2,
)
def recording_plot(work: Work, axes: Any) -> None:
    """Left, the current of each place. Right, how far its repeats
    are from each other. A weak current gives large differences.
    """
    look = read_look({})
    table = recordings(work)
    for ax, name, text, color in (
        (axes[0], "current_ma", "Current (mA)", DATA),
        (
            axes[1],
            "difference_percent",
            "Difference of the repeats (%)",
            "#f2a600",
        ),
    ):
        values = table[name].to_numpy(dtype=float)
        ax.plot(
            table["a"],
            values,
            linestyle="none",
            marker="o",
            color=color,
            label=look.say("One recording"),
        )
        known = values[np.isfinite(values)]
        if known.size:
            ax.axhline(
                np.median(known),
                color=look.color("outlet"),
                linewidth=1,
                linestyle="--",
                label=look.say("Median"),
            )
        ax.set_ylim(0, None)
        ax.set_xlabel(look.say("Place of A (m)"))
        ax.set_ylabel(look.say(text))
        look.finish(ax, look.heading(look.say(text)))
