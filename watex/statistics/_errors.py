"""Tables and figures of the errors: repeats, model, limits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from ..exceptions import ValidationError
from ..plotting import MARK, data_color, fit_log_axis
from ..plotting._look import read_look
from ..processing._work import Work
from ._common import (
    LINES,
    MAD,
    QUANTITIES,
    compare,
    enough,
    frame,
    known_quantities,
    number,
    pick,
    quantity,
    set_axis,
)
from ._registry import view

# -- repeats and reciprocals ----------------------------------------

_KINDS = {
    "repeat": "Same electrodes, measured again",
    "reciprocal": "Current and potential electrodes exchanged",
    "mn_change": "Same AB/2 with another MN",
}


def find_pairs(work: Work) -> pd.DataFrame:
    """Return the measurements that must give the same value.

    ``first`` and ``second`` are rows, ``one`` and ``two`` are their
    values: resistances for a line, resistivities otherwise.
    """
    use = np.flatnonzero(work.use)
    if work.is_line:
        return _pair_lines(work, use)
    table = work.table
    value = table["resistivity"].to_numpy(dtype=float)
    if work.kind == "profile":
        keys = [(x,) for x in table["station"].round(3)]
        return _join(_chain(keys, use), value, "repeat")
    ab2 = table["ab2"].round(3).to_numpy()
    mn2 = table["mn2"].round(3).fillna(-1).to_numpy()
    same = _chain(list(zip(ab2, mn2, strict=True)), use)
    pairs = [_join(same, value, "repeat")]
    firsts = [
        rows[0]
        for rows in _gather(list(zip(ab2, mn2, strict=True)), use)
    ]
    other = _chain([(x,) for x in ab2], np.array(firsts, dtype=int))
    pairs.append(_join(other, value, "mn_change"))
    return pd.concat(pairs, ignore_index=True)


def _gather(keys: list[tuple], use: np.ndarray) -> list[list[int]]:
    found: dict[tuple, list[int]] = {}
    for row in use:
        found.setdefault(keys[row], []).append(int(row))
    return list(found.values())


def _chain(
    keys: list[tuple], use: np.ndarray
) -> list[tuple[int, int]]:
    """Pair each measurement with the next one at the same place."""
    return [
        pair
        for rows in _gather(keys, use)
        for pair in zip(rows, rows[1:], strict=False)
    ]


def _join(
    pairs: list[tuple[int, int]], value: np.ndarray, kind: str
) -> pd.DataFrame:
    rows = np.array(pairs, dtype=int).reshape(-1, 2)
    one, two = value[rows[:, 0]], value[rows[:, 1]]
    size = np.maximum(np.abs(one + two) / 2, 1e-300)
    return pd.DataFrame(
        {
            "kind": kind,
            "first": rows[:, 0],
            "second": rows[:, 1],
            "one": one,
            "two": two,
            "percent": 100 * np.abs(one - two) / size,
        }
    )


def _pair_lines(work: Work, use: np.ndarray) -> pd.DataFrame:
    places = work.survey().data[list("abmn")].to_numpy()
    value = work.table["resistance"].to_numpy(dtype=float).copy()
    # Exchanging A and B, or M and N, changes only the sign.
    current, potential = places[:, :2], places[:, 2:]
    turned = (current[:, 0] > current[:, 1]) != (
        potential[:, 0] > potential[:, 1]
    )
    value[turned] *= -1
    current = [tuple(p) for p in np.sort(current, axis=1).tolist()]
    potential = [tuple(p) for p in np.sort(potential, axis=1).tolist()]
    keys = list(zip(current, potential, strict=True))
    repeats = _join(_chain(keys, use), value, "repeat")
    first = {}
    for row in use:
        first.setdefault(keys[row], int(row))
    pairs = [
        (row, first[p, c])
        for (c, p), row in first.items()
        if c < p and (p, c) in first
    ]
    turns = _join(pairs, value, "reciprocal")
    return pd.concat([repeats, turns], ignore_index=True)


def _has_pairs(work: Work) -> bool:
    return len(find_pairs(work)) > 0


@view(
    "repeats",
    "Repeats and reciprocals",
    group="Quality",
    makes="table",
    when=_has_pairs,
)
def repeats(work: Work) -> pd.DataFrame:
    """Difference between measurements that must give the same value.
    This is the true error of the instrument and of the electrodes.
    """
    pairs = find_pairs(work)
    rows = []
    for kind, some in pairs.groupby("kind", sort=False):
        size = some["percent"]
        rows.append(
            {
                "kind": kind,
                "what": _KINDS[kind],
                "pairs": len(some),
                "median_percent": size.median(),
                "worst_tenth_percent": size.quantile(0.9),
                "over_5_percent": 100 * (size > 5).mean(),
            }
        )
    return frame(rows, "kind")


@view(
    "repeat_pairs",
    "Every repeated pair",
    group="Quality",
    makes="table",
    when=_has_pairs,
)
def repeat_pairs(work: Work) -> pd.DataFrame:
    """Each pair of measurements that must give the same value, with
    the largest difference first, and their numbers in the data.
    """
    pairs = find_pairs(work).sort_values("percent", ascending=False)
    pairs = pairs.rename(columns={"percent": "difference_percent"})
    return pairs.reset_index(drop=True).rename_axis("pair")


@view(
    "repeat_plot",
    "Repeats against each other",
    group="Quality",
    makes="figure",
    when=_has_pairs,
)
def repeat_plot(work: Work, ax: Any) -> None:
    """The second value against the first one. Good pairs are on the
    line.
    """
    look = read_look({})
    pairs = find_pairs(work)
    both = pairs[["one", "two"]].to_numpy()
    # The sign only says how the electrodes were connected.
    both = np.where(both.sum(axis=1) < 0, -1, 1)[:, None] * both
    pairs = pairs.assign(one=both[:, 0], two=both[:, 1])
    good = (both > 0).all()
    if good:
        # Before the points, so that the limits stay as chosen.
        fit_log_axis(ax.xaxis, both.ravel())
        fit_log_axis(ax.yaxis, both.ravel())
    names = {
        "repeat": "Repeats",
        "reciprocal": "Reciprocals",
        "mn_change": "Change of MN",
    }
    colors = look.color_of(list(names))
    for kind, some in pairs.groupby("kind", sort=False):
        ax.plot(
            some["one"],
            some["two"],
            linestyle="none",
            marker="o",
            markersize=5,
            alpha=0.75,
            color=colors[kind],
            label=look.say(names[kind]),
        )
    ends = [both.min(), both.max()]
    ax.plot(
        ends,
        ends,
        color=look.color("outlet"),
        linewidth=1,
        label=look.say("Equal"),
    )
    name = "resistance" if work.is_line else "resistivity"
    unit = look.say(QUANTITIES[name])
    ax.set_xlabel(look.say("First: {name}", name=unit))
    ax.set_ylabel(look.say("Second: {name}", name=unit))
    title = look.say(
        "{n} pairs, usual difference {p:.1f} %",
        n=len(pairs),
        p=pairs["percent"].median(),
    )
    look.finish(ax, look.heading(title))


# -- model of the error ---------------------------------------------

_SOURCES = {
    "reciprocal": "Reciprocals",
    "repeat": "Repeats",
    "stated": "Error of the file",
    "neighbours": "Difference from the neighbours",
}
_ENOUGH_PAIRS = 20


def _errors(work: Work, source: str) -> tuple[np.ndarray, np.ndarray]:
    """Return resistances and the size of their errors (ohm)."""
    size = np.abs(work.table["resistance"].to_numpy(dtype=float))
    if source in ("reciprocal", "repeat"):
        pairs = find_pairs(work)
        pairs = pairs[pairs["kind"] == source]
        value = (pairs["one"] + pairs["two"]).abs().to_numpy() / 2
        gap = (pairs["one"] - pairs["two"]).abs().to_numpy()
        # Both have an error, so their difference has more.
        error = gap / np.sqrt(2)
    elif source == "stated":
        value, error = size, size * quantity(work, "error")
        value, error = value[work.use], error[work.use]
    else:
        value = size
        error = size * compare(work).percent / 100
    good = np.isfinite(error) & (value > 0)
    return value[good], error[good]


def error_sources(work: Work) -> list[str]:
    """Return what can tell the error, the best one first."""
    counts = find_pairs(work)["kind"].value_counts()
    out = [
        n
        for n in ("reciprocal", "repeat")
        if counts.get(n, 0) >= _ENOUGH_PAIRS
    ]
    if "error" in work.table and work.use.sum() >= _ENOUGH_PAIRS:
        out.append("stated")
    if enough(work) and work.use.sum() >= _ENOUGH_PAIRS:
        out.append("neighbours")
    return out


def fit_error(work: Work, source: str) -> dict[str, Any]:
    """Fit a floor (ohm) plus a part of the resistance."""
    value, error = _errors(work, source)
    order = np.argsort(value)
    parts = np.array_split(order, np.clip(len(order) // 10, 2, 20))
    middle = np.array([np.median(value[p]) for p in parts])
    usual = np.array([np.median(error[p]) for p in parts])
    if source == "stated":
        # These are deviations already: a line through the groups.
        weight = 1 / np.maximum(usual, 1e-12 + 1e-3 * middle)
        base = np.column_stack([np.ones(len(middle)), middle])
        base = base * weight[:, None]
        # Columns of the same size help the solver.
        scale = np.linalg.norm(base, axis=0)
        found, _ = nnls(base / scale, usual * weight)
        floor, part = found / scale
    else:
        # From the median to one standard deviation.
        usual = MAD * usual
        floor, part = _most_likely(value, error)
    return {
        "value": value,
        "error": error,
        "middle": middle,
        "usual": usual,
        "floor": floor,
        "part": part,
    }


#: Scale of Student's distribution with 4 degrees of freedom, when it
#: is fitted to errors that are normal with a deviation of 1.
_STUDENT = 0.831


def _most_likely(
    value: np.ndarray, error: np.ndarray
) -> tuple[float, float]:
    """Find the floor and the part that make the errors most likely.

    The errors follow Student's distribution, so that a few very large
    ones do not change the answer.
    """
    middle = float(np.median(value))
    ratio = float(np.median(error / value))
    if ratio <= 0:
        return 0.0, 0.0

    def unlikely(logs: np.ndarray) -> float:
        floor, part = np.exp(np.clip(logs, -25, 5))
        size = _STUDENT * ratio * (floor * middle + part * value)
        away = error / size
        return float(
            np.sum(np.log(size) + 2.5 * np.log1p(away**2 / 4))
        )

    # The floor and the part can each be the larger one.
    found = min(
        (
            minimize(unlikely, start, method="Nelder-Mead")
            for start in ([-4.0, 0.4], [-0.5, -0.5], [0.4, -4.0])
        ),
        key=lambda one: one.fun,
    )
    floor, part = np.exp(np.clip(found.x, -25, 5))
    floor, part = ratio * floor * middle, ratio * part
    # Almost nothing is written as nothing.
    if floor < 1e-3 * part * value.min():
        floor = 0.0
    if part * value.max() < 1e-3 * floor:
        part = 0.0
    return floor, part


def _has_errors(work: Work) -> bool:
    return bool(error_sources(work))


@view(
    "error_model",
    "Error of the resistance",
    group="Quality",
    makes="table",
    kinds=LINES,
    when=_has_errors,
)
def error_model(work: Work) -> pd.DataFrame:
    """The error is a floor in ohm, plus a percentage of the
    resistance. The reciprocals give the best answer. The neighbours
    give too much, because the ground also changes.
    """
    rows = []
    for source in error_sources(work):
        found = fit_error(work, source)
        rows.append(
            {
                "source": source,
                "what": _SOURCES[source],
                "count": len(found["value"]),
                "floor_ohm": found["floor"],
                "percent": 100 * found["part"],
            }
        )
    return frame(rows, "source")


@view(
    "error_plot",
    "Error and resistance",
    group="Quality",
    makes="figure",
    kinds=LINES,
    options=(
        pick(
            "source",
            "Error from",
            {"auto": "The best that the data have", **_SOURCES},
            "auto",
        ),
    ),
    when=_has_errors,
)
def error_plot(work: Work, ax: Any, *, source: str) -> None:
    """The error against the resistance. Small resistances have a
    larger part of error, because the voltage was small.
    """
    look = read_look({})
    known = error_sources(work)
    if source == "auto":
        source = known[0]
    if source not in known:
        raise ValidationError(
            f"These data have too few errors of {source!r}. Use one "
            f"of {', '.join(map(repr, known))}."
        )
    found = fit_error(work, source)
    seen = found["error"] > 0
    value, error = found["value"][seen], found["error"][seen]
    if not seen.any():
        raise ValidationError("All these errors are 0.")
    fit_log_axis(ax.xaxis, value)
    # Two equal values can give an error of almost 0.
    shown = error[error >= np.percentile(error, 1)]
    fit_log_axis(ax.yaxis, np.append(shown, error.max()))
    ax.plot(
        value,
        error,
        linestyle="none",
        marker="o",
        markersize=3.5,
        color=look.color("none"),
        alpha=0.7,
        label=look.say(_SOURCES[source]),
    )
    ax.plot(
        found["middle"],
        found["usual"],
        linestyle="none",
        marker="s",
        markersize=6,
        color=data_color(),
        label=look.say("Usual error of a group"),
    )
    line = np.geomspace(value.min(), value.max(), 100)
    ax.plot(
        line,
        found["floor"] + found["part"] * line,
        color=MARK,
        linewidth=look.line_width + 0.6,
        label=look.say(
            "{a} ohm + {b:.1f} %",
            a=number(found["floor"]),
            b=100 * found["part"],
        ),
    )
    ax.set_xlabel(look.say(QUANTITIES["resistance"]))
    ax.set_ylabel(look.say("Error (ohm)"))
    look.finish(ax, look.heading(look.say("Error of the resistance")))


# -- share kept by a limit ------------------------------------------

_LIMITED = {
    "auto": "Usual for these data",
    **{
        name: QUANTITIES[name]
        for name in (
            *("neighbours", "error", "phase_error"),
            *("geometric_factor", "deviation", "contact"),
        )
    },
}
_QUANTITY = pick("column", "Limit on", _LIMITED, "auto")


def _limited(work: Work, column: str) -> tuple[str, np.ndarray]:
    if column == "auto":
        column = "neighbours"
        known = known_quantities(work)
        for name in ("deviation", "error", "phase_error"):
            # An error that is the same everywhere has no limit.
            if name in known and _varies(quantity(work, name)):
                column = name
                break
    values = quantity(work, column)[work.use]
    if column == "neighbours":
        # Smaller differences say nothing more.
        values = np.maximum(values, 0.1)
    values = np.sort(values[np.isfinite(values)])
    if not values.size:
        raise ValidationError(f"No measurement has a {column}.")
    return column, values


def _varies(values: np.ndarray) -> bool:
    some = values[np.isfinite(values)]
    return bool(some.size and np.ptp(some) > 1e-9 * np.abs(some).max())


def _can_limit(work: Work) -> bool:
    known = known_quantities(work)
    return any(name in known for name in _LIMITED)


@view(
    "limits_kept",
    "Limit to keep a share",
    group="Quality",
    makes="table",
    options=(_QUANTITY,),
    when=_can_limit,
)
def limits_kept(work: Work, *, column: str) -> pd.DataFrame:
    """The limit that keeps 50 to 100 percent of the measurements. Use
    it before a step that rejects over a limit.
    """
    name, values = _limited(work, column)
    share = np.array([50, 75, 80, 90, 95, 98, 100])
    limit = np.percentile(values, share, method="higher")
    return pd.DataFrame(
        {
            "limit": limit,
            "kept": [int((values <= one).sum()) for one in limit],
            "limit_on": name,
        },
        index=pd.Index(share, name="kept_percent"),
    )


@view(
    "share_kept",
    "Share kept by a limit",
    group="Quality",
    makes="figure",
    options=(_QUANTITY,),
    when=_can_limit,
)
def share_kept(work: Work, ax: Any, *, column: str) -> None:
    """How much each limit keeps. A good limit is after the bend of
    the curve: under it, you lose good measurements.
    """
    look = read_look({})
    name, values = _limited(work, column)
    share = 100 * np.arange(1, len(values) + 1) / len(values)
    ax.step(
        values,
        share,
        where="post",
        color=data_color(),
        linewidth=look.line_width + 0.4,
        label=look.say("Kept under the limit"),
    )
    for part in (90, 95):
        limit = np.percentile(values, part, method="higher")
        ax.plot(limit, part, marker="o", color=MARK)
        ax.annotate(
            look.say("{p} % under {v}", p=part, v=number(limit)),
            (limit, part),
            xytext=(8, -5),
            textcoords="offset points",
            va="top",
        )
    set_axis(ax.xaxis, name, values, look)
    ax.set_ylim(0, 105)
    ax.set_ylabel(look.say("Measurements kept (%)"))
    look.finish(ax, look.heading(look.say("Share kept by a limit")))
