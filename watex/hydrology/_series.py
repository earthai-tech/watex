"""Series with a regular step: features, travel time, and gaps."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..api.typing import NDArray, SurveyLike
from ..exceptions import SurveyError
from ..io import read_river

HOUR = pd.Timedelta("1h")
# What the river did before, on some hours to some weeks.
_WINDOWS = tuple(
    pd.Timedelta(w) for w in ("6h", "1D", "3D", "10D", "30D")
)
_MOST_ROWS = 2_000_000


def as_river(data: SurveyLike) -> pd.DataFrame:
    """Return a table of `read_river`, read again only if needed."""
    if (
        isinstance(data, pd.DataFrame)
        and "log" in data.attrs
        and "date" in data
        and data["date"].is_monotonic_increasing
    ):
        return data
    return read_river(data)


def usual_step(dates: pd.Series) -> pd.Timedelta:
    """Return the usual time between two rows."""
    if len(dates) < 2:
        raise SurveyError("The series needs at least 2 dates.")
    return dates.diff().median()


def regular(
    frame: pd.DataFrame, step: pd.Timedelta, start=None, end=None
) -> pd.DataFrame:
    """Return the mean of each step, or NaN without any value."""
    start = (frame["date"].iloc[0] if start is None else start).floor(
        step
    )
    end = (frame["date"].iloc[-1] if end is None else end).floor(step)
    number = int((end - start) / step) + 1
    if number > _MOST_ROWS:
        raise SurveyError(
            f"A step of {step} gives {number} rows. Choose a longer "
            "`step`, such as '1h' or '1D'."
        )
    place = ((frame["date"] - start) // step).to_numpy()
    good = (place >= 0) & (place < number)
    values = frame.drop(columns="date").select_dtypes("number")
    out = values[good].groupby(place[good]).mean()
    out = out.reindex(range(number))
    dates = start + step * np.arange(number)
    out.insert(0, "date", dates)
    return out


def log_values(values: NDArray) -> NDArray:
    """Return logarithms, where zeros take half the least value."""
    values = np.asarray(values, dtype=float)
    positive = values[values > 0]
    if not positive.size:
        return np.full(values.shape, np.nan)
    return np.log(np.where(values == 0, positive.min() / 2, values))


def travel_time(
    here: NDArray, there: NDArray, most: int, step: int
) -> tuple[int, float]:
    """Find the shift of ``there`` that looks most like ``here``.

    Returns the number of steps, positive when the other station sees
    the water first, and the correlation.
    """
    best = 0, 0.0
    for shift in range(-most, most + 1, step):
        moved = moved_by(there, shift)
        good = np.isfinite(here) & np.isfinite(moved)
        if good.sum() < 30:
            continue
        a, b = here[good], moved[good]
        if a.std() == 0 or b.std() == 0:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if r > best[1]:
            best = shift, r
    return best


def moved_by(values: NDArray, shift: int) -> NDArray:
    """Move a series later by ``shift`` steps."""
    out = np.full(len(values), np.nan)
    if abs(shift) >= len(values):
        return out
    if shift > 0:
        out[shift:] = values[:-shift]
    elif shift < 0:
        out[:shift] = values[-shift:]
    else:
        out[:] = values
    return out


def history_features(
    name: str, values: NDArray, step: pd.Timedelta
) -> dict[str, NDArray]:
    """Return a series, and how it differs from its past means."""
    series = pd.Series(values)
    out = {name: values}
    for window in _WINDOWS:
        size = int(window / step)
        if size < 3:
            continue
        mean = series.rolling(size, min_periods=1).mean().to_numpy()
        out[f"{name}, against {window / HOUR:g} h"] = values - mean
        if len(out) == 5:
            break
    return out


class Memory(NamedTuple):
    """How long an error of the model lasts.

    ``steps`` is the time after which the error is forgotten, and
    ``share`` the part of the error that lasts at all.
    """

    steps: float
    share: float


def error_memory(errors: NDArray) -> Memory:
    """Measure the memory of errors that have holes."""
    known = np.isfinite(errors)
    centered = np.where(known, errors - np.nanmean(errors), 0.0)
    variance = np.sum(centered**2) / known.sum()
    if variance == 0:
        return Memory(1.0, 0.0)
    most = len(errors) // 3
    lags = np.unique(np.geomspace(1, max(most, 2), 60).astype(int))
    found = []
    for lag in lags:
        pairs = np.sum(known[lag:] & known[:-lag])
        if pairs < 20:
            break
        total = np.sum(centered[lag:] * centered[:-lag])
        r = total / pairs / variance
        found.append((lag, r))
        if r < 0.1:
            break
    if not found or found[0][1] <= 0.05:
        return Memory(1.0, 0.0)
    lag, r = (
        np.array(v, dtype=float) for v in zip(*found, strict=True)
    )
    good = r > 0.1
    if good.sum() < 2:
        return Memory(1.0, float(min(r[0], 1.0)))
    slope, level = np.polyfit(lag[good], np.log(r[good]), 1)
    steps = -1 / slope if slope < 0 else float(lag[good][-1])
    return Memory(
        float(max(steps, 1.0)), float(np.clip(np.exp(level), 0, 1))
    )


def bridge(
    errors: NDArray, known: NDArray, memory: Memory
) -> tuple[NDArray, NDArray]:
    """Carry the errors at both sides of a gap into it.

    Returns the expected error of each step, and the part of the
    variance that stays. The error follows a process that forgets its
    past (Ornstein-Uhlenbeck), known at both sides of the gap.
    """
    number = len(errors)
    index = np.arange(number)
    before = np.where(known, index, -1)
    before = np.maximum.accumulate(before)
    after = np.where(known, index, number)
    after = np.minimum.accumulate(after[::-1])[::-1]
    # Far from any value, nothing is known: the weights vanish.
    far = 50 * memory.steps
    a = np.where(before >= 0, index - before, far)
    b = np.where(after < number, after - index, far)
    a, b = (np.minimum(d, far) / memory.steps for d in (a, b))
    whole = -np.expm1(-2 * (a + b))
    whole = np.where(whole > 0, whole, 1.0)
    left = np.exp(-a) * -np.expm1(-2 * b) / whole
    right = np.exp(-b) * -np.expm1(-2 * a) / whole
    left, right = np.where(known, 1.0, left), np.where(known, 0, right)
    e = np.where(known, errors, 0.0)
    first = np.where(before >= 0, e[np.maximum(before, 0)], 0.0)
    last = np.where(
        after < number, e[np.minimum(after, number - 1)], 0.0
    )
    kept = -np.expm1(-2 * a) * -np.expm1(-2 * b) / whole
    share = memory.share
    return (
        share * (left * first + right * last),
        1 - share**2 * (1 - kept),
    )


def draw_errors(
    number: int, memory: Memory, random: np.random.RandomState
) -> NDArray:
    """Draw errors with this memory, with a variance of 1."""
    keep = np.exp(-1 / memory.steps)
    noise = random.standard_normal(number)
    noise[1:] *= np.sqrt(1 - keep**2)
    slow = lfilter([1.0], [1.0, -keep], noise)
    share = memory.share
    fast = random.standard_normal(number)
    return np.sqrt(share) * slow + np.sqrt(1 - share) * fast
