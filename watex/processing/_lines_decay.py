"""Steps for the decay of the voltage after the current stops."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..survey._operation import find_windows
from ._work import Option, Work, step

#: A curve needs this many windows to have a shape.
FEWEST = 5
#: With this many, a steep start is seen apart from the rest.
_MANY = 8


def has_decays(work: Work) -> bool:
    """Say if the data have curves with enough windows."""
    return len(find_windows(work.table)) >= FEWEST


def smooth_terms(time: NDArray) -> NDArray:
    """Return the columns whose sum is a smooth decay.

    ``time`` is a logarithm. With few windows, there is no term for a
    steep start: it would follow the noise.
    """
    terms = np.vander(time - time.mean(), 3)
    if len(time) < _MANY:
        return terms
    steep = np.exp(-3 * (time - time.min()))
    return np.column_stack([terms, steep])


def judge_decays(work: Work) -> pd.DataFrame:
    """Return how smooth the curve of each measurement is.

    A true decay is smooth against the logarithm of the time. The
    curve is compared with a parabola there, plus a steep start: the
    coupling of the cables is smooth too, and is no noise.
    ``scatter_percent`` is the usual distance, as a part of the mean
    of the curve. ``falls`` is False for a curve that ends higher than
    it starts.
    """
    windows = find_windows(work.table)
    value = work.table[windows.index].to_numpy(dtype=float)
    time = np.log(windows.mean(axis=1).to_numpy())
    known = np.isfinite(value)
    out = pd.DataFrame(
        {"mean": np.nan, "scatter_percent": np.nan, "falls": False},
        index=work.table.index,
    )
    # Measurements with the same windows are calculated together.
    plans, which = np.unique(known, axis=0, return_inverse=True)
    for number, plan in enumerate(plans):
        if plan.sum() < FEWEST:
            continue
        rows = np.flatnonzero(which.ravel() == number)
        curve, at = value[np.ix_(rows, plan)], time[plan]
        terms = smooth_terms(at)
        shape = np.linalg.lstsq(terms, curve.T, rcond=None)[0]
        left = curve - (terms @ shape).T
        free = max(1, plan.sum() - terms.shape[1])
        size = np.sqrt((left**2).sum(axis=1) / free)
        mean = curve.mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            scatter = 100 * size / np.abs(mean)
        third = max(1, plan.sum() // 3)
        out.iloc[rows, 0] = mean
        out.iloc[rows, 1] = scatter
        out["falls"] = out["falls"].to_numpy() | _mark(
            len(out),
            rows,
            curve[:, :third].mean(axis=1)
            >= curve[:, -third:].mean(axis=1),
        )
    return out


def _mark(size: int, rows: NDArray, values: NDArray) -> NDArray:
    out = np.zeros(size, dtype=bool)
    out[rows] = values
    return out


def _need_decays(work: Work) -> None:
    if not has_decays(work):
        raise ValidationError(
            f"A decay needs {FEWEST} windows or more. These data have "
            f"{len(find_windows(work.table))}. The .bin file of a "
            "Syscal has them, or columns such as decay_60_100 (ms)."
        )


@step(
    "decay_shape",
    "Irregular decay curves",
    group="Reject",
    kinds=("line",),
    options=(
        Option(
            "scatter",
            "Limit",
            10.0,
            low=0.1,
            unit="% of the curve",
            tip="Usual distance of the windows from a smooth curve. "
            "Lower rejects more.",
        ),
        Option(
            "rising",
            "Also reject a curve that rises or is negative",
            True,
            "yes",
        ),
    ),
    when=has_decays,
)
def decay_shape(work: Work, *, scatter: float, rising: bool) -> str:
    """Reject the measurements whose voltage does not die smoothly
    after the current stops. Noise and poor contacts give such curves.
    The resistivity goes too.
    """
    _need_decays(work)
    table = judge_decays(work)
    bad = table["scatter_percent"] > scatter
    count = work.reject(bad.to_numpy())
    note = f"{count} irregular curve(s) rejected."
    if rising:
        known = table["mean"].notna()
        wrong = known & (~table["falls"] | (table["mean"] <= 0))
        count = work.reject(wrong.to_numpy())
        note += f" {count} rising or negative curve(s) rejected."
    return note


@step(
    "ip_errors",
    "Error of each chargeability",
    group="Errors",
    kinds=("line",),
    options=(
        Option(
            "times",
            "Size",
            1.4,
            low=0.1,
            unit="times the scatter of the curve",
            tip="The noise moves all the windows together, so the "
            "mean of a curve is no better than one window.",
        ),
        Option(
            "least",
            "Smallest error",
            0.2,
            low=0,
            unit="mV/V",
        ),
    ),
    when=has_decays,
)
def ip_errors(work: Work, *, times: float, least: float) -> str:
    """Give each chargeability an error, from the scatter of its decay
    curve. A poor chargeability then counts less, and its resistivity,
    which is often good, stays. Do it before you average the repeats.
    """
    _need_decays(work)
    table = judge_decays(work)
    size = table["scatter_percent"] * table["mean"].abs() / 100
    error = np.maximum(times * size, least)
    if "chargeability_error" in work.table:
        error = np.maximum(error, work.table["chargeability_error"])
    work.table["chargeability_error"] = error
    # Without a curve, nothing tells how good the value is.
    good = error[work.use].dropna()
    return (
        f"The middle error is {good.median():.2g} mV/V, and a tenth "
        f"of the values have more than {good.quantile(0.9):.2g}."
    )


@step(
    "decay_window",
    "Chargeability from chosen windows",
    group="Correct",
    kinds=("line",),
    options=(
        Option(
            "start",
            "From",
            None,
            low=0,
            unit="ms",
            empty="the first",
            tip="Begin later to avoid the coupling of the cables, "
            "which is strong in the first windows.",
        ),
        Option(
            "end",
            "To",
            None,
            low=0,
            unit="ms",
            empty="the last",
            tip="Stop earlier if the last windows are only noise.",
        ),
    ),
    when=has_decays,
)
def decay_window(
    work: Work, *, start: float | None, end: float | None
) -> str:
    """Calculate the chargeability again, as the mean of the windows
    between two times after the current stops.
    """
    _need_decays(work)
    windows = find_windows(work.table)
    low = -np.inf if start is None else start
    high = np.inf if end is None else end
    chosen = windows[
        (windows["start"] >= low) & (windows["end"] <= high)
    ]
    if chosen.empty:
        raise ValidationError(
            "No window is between these times. The windows go "
            f"from {windows['start'].min():g} to "
            f"{windows['end'].max():g} ms."
        )
    value = work.table[chosen.index].to_numpy(dtype=float)
    width = (chosen["end"] - chosen["start"]).to_numpy()
    known = np.isfinite(value)
    total = (known * width).sum(axis=1)
    with np.errstate(invalid="ignore"):
        mean = np.nansum(value * width, axis=1) / total
    if "chargeability" in work.table:
        old = work.table["chargeability"].to_numpy(dtype=float)
        mean = np.where(total > 0, mean, old)
    elif (total == 0).any():
        raise ValidationError(
            "Some measurements have no value in these windows. Choose "
            "a longer time."
        )
    work.table["chargeability"] = mean
    return (
        f"The chargeability is the mean of {len(chosen)} window(s), "
        f"from {chosen['start'].min():g} to "
        f"{chosen['end'].max():g} ms."
    )
