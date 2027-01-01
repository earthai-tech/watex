from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kendalltau, theilslopes

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..io import read_plant, read_station
from ..io._plant import RAW
from ..io._station import PROBES, one_site
from ..utils.validation import check_option, short

if TYPE_CHECKING:
    from matplotlib.axes import Axes

SENSORS = (*RAW, "settled_turbidity")
UNITS = {
    "turbidity": "NTU",
    "settled_turbidity": "NTU",
    "conductivity": "µS/cm",
    "temperature": "°C",
    "alkalinity": "mg/L of CaCO3",
    "dissolved_oxygen": "mg/L",
    "chlorine": "mg/L",
}
# Outside, the value is impossible for the water of a plant.
_POSSIBLE = {"ph": (0.0, 14.0), "temperature": (0.0, 50.0)}
# These add errors. The others multiply them.
_LINEAR = ("ph", "temperature")
# Difference with the hand samples that matters, as a part or a value.
_MATTERS = {"ph": 0.2, "temperature": 1.0}
_MONTH = 30.44
# A record is "stuck" when chance makes it once in so many records.
_RARE = 0.01
_COLUMNS = ["quantity", "problem", "start", "end", "values", "detail"]
_FIRST = ("impossible", "saturated", "stuck", "jump")


class _Run(NamedTuple):
    start: int
    end: int  # after the last one


@register(
    "treatment.sensors",
    summary="Stuck, saturated, jumping and drifting sensors",
    status="experimental",
    assumptions=(
        "The water changes from one value to the next one. A jump is "
        "searched only if there is a value each hour or more often."
    ),
    reference=Reference(
        authors=("Sen, Pranab Kumar",),
        year=1968,
        title=(
            "Estimates of the Regression Coefficient Based on "
            "Kendall's Tau"
        ),
        journal="Journal of the American Statistical Association",
        volume="63",
        pages="1379-1389",
        doi="10.1080/01621459.1968.10480934",
    ),
)
@with_docs(SHARED_DOCS)
class SensorCheck(BaseSurveyModel):
    """Find the values that the sensors got wrong.

    A sensor in raw water gets dirty, stays on one value, reaches the
    top of its range in a flood, or drifts. A dose that is calculated
    from such a value is wrong too. WATex marks these values, and
    compares the sensors with the samples that you measure by hand.

    Parameters
    ----------
    limits : dict, optional
        Range of each instrument, such as ``{"turbidity": (0, 1000)}``.
        A value at the top of the range is saturated: the true one can
        be much higher. Without it, WATex looks for a top that the
        sensor reaches again and again.
    sensors : list of str, optional
        Columns to check. By default, the raw and the settled water.
    %(verbose)s

    Attributes
    ----------
    clean_ : DataFrame
        The records, without the wrong values: they are missing.
    problems_ : DataFrame
        One row for each problem: ``quantity``, ``problem``,
        ``start``, ``end``, number of ``values``, and ``detail``.
    drift_ : DataFrame
        For each sensor with hand samples: number of ``pairs``, usual
        ``difference`` (sensor against sample, in percent, or in the
        unit for pH and temperature), its change ``per_month``, and
        ``p_value``, the chance to see such a change without a drift.
    rejected_ : int
        Number of wrong values.
    share_ : float
        The same, as a part of all the values (percent).
    data_ : DataFrame
        The records, as WATex read them.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    watex.GapFiller : Estimate the missing values of a river.
    simulate_plant : An invented plant with these faults.

    Notes
    -----
    ``"stuck"`` is the same value many times. How many depends on the
    sensor: a pH with one digit repeats often, a turbidity with three
    digits does not. WATex counts how often a value is repeated in
    your record, and marks a run that chance would give in fewer than
    one record of 100.

    ``"jump"`` is one or two values far from those before and after.
    A flood stays for hours, so it is not a jump. With one value a
    day, nothing tells them apart, and WATex does not look for jumps.

    A drift is slow, and the sensor alone never shows it. It needs
    samples measured by hand, at least 8. Wrong values are left out
    of the comparison. A drift is reported, not corrected: clean and
    calibrate the sensor.

    Examples
    --------
    >>> import watex as wx
    >>> plant = wx.simulate_plant()
    >>> check = wx.SensorCheck(limits={"turbidity": (0, 1000)})
    >>> check = check.fit(plant.records, samples=plant.samples)
    >>> sorted(set(check.problems_["problem"]))
    ['drift', 'jump', 'saturated', 'stuck']
    """

    _kind = "Check of the sensors"
    _reader = staticmethod(read_plant)
    _results = {"rejected": "", "share": "%"}
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "limits": [Mapping, None],
        "sensors": ["array-like", None],
    }

    def __init__(
        self,
        *,
        limits: Mapping[str, tuple[float, float]] | None = None,
        sensors: Sequence[str] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.limits = limits
        self.sensors = sensors
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        samples: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
        site: str | None = None,
    ) -> SensorCheck:
        """Check the records.

        Parameters
        ----------
        %(data_survey)s
            One row for each date. The table of
            :func:`~watex.io.read_station` is accepted too.
        samples : str, path-like or DataFrame, optional
            Raw water measured by hand, with ``date`` and the same
            columns as the sensors.
        %(columns)s
        %(sheet)s
        site : str, optional
            The station, if the table of ``read_station`` has several.

        Returns
        -------
        SensorCheck
            The fitted object.
        """
        self._plant = not _is_station(data)
        if self._plant:
            frame = read_plant(data, columns=columns, sheet=sheet)
        else:
            frame = read_station(data, site=site, columns=columns)
            one_site(frame)
        log = list(frame.attrs["log"])
        names = self._choose(frame)
        limits = self._read_limits(names)
        date = frame["date"]
        step = date.diff().median()
        hourly = len(frame) > 2 and step <= pd.Timedelta("1h")
        if not hourly:
            log.append(
                "There is less than one value each hour, so a jump of "
                "a sensor cannot be told from a short flood."
            )
        rows: list[dict[str, Any]] = []
        clean, bad = frame.copy(), 0
        self._marks: dict[str, NDArray] = {}
        for name in names:
            values = frame[name].to_numpy(dtype=float)
            marks = np.full(len(values), "", dtype=object)
            for problem, run, detail in _look(
                name, values, limits.get(name), hourly
            ):
                inside = slice(run.start, run.end)
                marks[inside] = problem
                rows.append(
                    {
                        "quantity": name,
                        "problem": problem,
                        "start": date[run.start],
                        "end": date[run.end - 1],
                        "values": int(
                            np.isfinite(values[inside]).sum()
                        ),
                        "detail": detail,
                    }
                )
            wrong = (marks != "") & np.isfinite(values)
            bad += int(wrong.sum())
            clean.loc[wrong, name] = np.nan
            self._marks[name] = marks
        self.drift_, slow = self._compare(clean, samples, step, log)
        rows += slow
        table = pd.DataFrame(rows, columns=_COLUMNS)
        self.problems_ = table.sort_values(
            "start", kind="stable"
        ).reset_index(drop=True)
        total = int(np.isfinite(frame[names].to_numpy(float)).sum())
        self.data_, self.clean_ = frame, clean
        self.rejected_ = bad
        self.share_ = 100 * bad / max(total, 1)
        self._tell(log)
        clean.attrs["log"] = list(log)
        return self._finish(log)

    @with_docs(SHARED_DOCS)
    def plot(
        self, sensor: str | None = None, *, ax: Axes | None = None
    ) -> Axes:
        """Draw a sensor, with its wrong values.

        Parameters
        ----------
        sensor : str, optional
            Column to draw. By default, the one with most wrong
            values.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_sensor

        self._check_fitted()
        if sensor is None:
            count = {
                n: np.sum(m != "") for n, m in self._marks.items()
            }
            sensor = max(count, key=lambda n: count[n])
        check_option(sensor, self._marks, "sensor")
        return plot_sensor(self, sensor, ax)

    def _choose(self, frame: pd.DataFrame) -> list[str]:
        if self.sensors is None:
            known = SENSORS if self._plant else PROBES
            names = [n for n in known if n in frame]
            if not names:
                raise SurveyError(
                    "No sensor was found. Name its column with "
                    "`columns`, or give your own with `sensors`."
                )
            return names
        names = list(self.sensors)
        for name in names:
            known = [c for c in frame if c not in ("date", "site")]
            check_option(name, known, "sensors")
        return names

    def _read_limits(
        self, names: list[str]
    ) -> dict[str, tuple[float, float]]:
        out = {}
        for name, pair in dict(self.limits or {}).items():
            check_option(name, names, "limits")
            try:
                low, high = map(float, pair)
            except (TypeError, ValueError):
                low = high = np.nan
            if not low < high:
                raise ValidationError(
                    f"The limits of {name!r} must be two numbers, the "
                    f"lowest first, such as (0, 1000). Got {pair!r}."
                )
            out[name] = (low, high)
        return out

    def _compare(
        self,
        clean: pd.DataFrame,
        samples: SurveyLike | None,
        step: Any,
        log: list[str],
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        """Compare the sensors with the hand samples."""
        columns = ["pairs", "difference", "per_month", "p_value"]
        names = ["quantity", *columns]
        if samples is None:
            log.append(
                "Without samples measured by hand, a slow drift stays "
                "hidden. Give them with `samples`."
            )
            return pd.DataFrame(columns=names), []
        hand = read_plant(samples)
        near = pd.merge_asof(
            hand,
            clean,
            on="date",
            direction="nearest",
            tolerance=step if pd.notna(step) else None,
            suffixes=("_hand", ""),
        )
        rows, slow = [], []
        for name in self._marks:
            if f"{name}_hand" not in near:
                continue
            a, b = near[name], near[f"{name}_hand"]
            good = a.notna() & b.notna()
            if name not in _LINEAR:
                good &= (a > 0) & (b > 0)
            if good.sum() < 8:
                log.append(
                    f"`{name}` has {int(good.sum())} hand sample(s) "
                    "at the date of a good value. A drift needs 8."
                )
                continue
            date = near["date"][good]
            row, problem = _drift(name, date, a[good], b[good])
            rows.append({"quantity": name, **row})
            if problem:
                slow.append(problem)
        return pd.DataFrame(rows, columns=names), slow

    def _tell(self, log: list[str]) -> None:
        table = self.problems_
        for name in self._marks:
            part = table[table["quantity"] == name]
            texts = [
                f"{part.loc[part['problem'] == p, 'values'].sum()} {p}"
                for p in _FIRST
                if (part["problem"] == p).any()
            ]
            if texts:
                log.append(
                    f"`{name}`: {', '.join(texts)} value(s) were "
                    "removed."
                )
            slow = part["problem"].isin(["drift", "difference"])
            log += list(part.loc[slow, "detail"])
        top = table["problem"].eq("saturated")
        if top.any() and self._plant:
            log.append(
                "At the top of its range, a sensor hides the worst of "
                "a flood. Do a jar test: do not calculate a dose from "
                "it."
            )


def _is_station(data: Any) -> bool:
    """Say if a table comes from ``read_station``."""
    return isinstance(data, pd.DataFrame) and "every" in data.attrs


def _look(
    name: str,
    values: NDArray,
    limits: tuple[float, float] | None,
    hourly: bool,
) -> list[tuple[str, _Run, str]]:
    """Return the problems of a sensor. A value has only one."""
    free = np.isfinite(values)
    out: list[tuple[str, _Run, str]] = []

    def add(problem: str, wrong: NDArray, text: Any) -> None:
        for run in _runs(wrong & free):
            out.append((problem, run, text(run)))
        free[wrong] = False

    low, high = _POSSIBLE.get(name, (0.0, np.inf))
    wrong = (values < low) | (values > high)
    if limits is not None:
        wrong |= values < limits[0]
        wrong |= values > limits[1]
    add("impossible", wrong, lambda r: _one(values, r))
    top = limits[1] if limits is not None else _find_top(values, free)
    add(
        "saturated",
        values >= top,
        lambda r: f"at {short(top)}, the top of the sensor",
    )
    same = np.zeros(len(values), dtype=bool)
    for run in _find_stuck(name, values, free):
        same[run.start : run.end] = True
    add(
        "stuck",
        same,
        lambda r: (
            f"{short(values[r.start])} for {r.end - r.start} values"
        ),
    )
    if hourly:
        add(
            "jump",
            _jumps(name, values, free),
            lambda r: _one(values, r),
        )
    return out


def _one(values: NDArray, run: _Run) -> str:
    part = values[run.start : run.end]
    if run.end - run.start == 1:
        return short(part[0])
    return f"{short(part.min())} to {short(part.max())}"


def _runs(wrong: NDArray) -> list[_Run]:
    edge = np.diff(np.r_[0, wrong.astype(int), 0])
    return [
        _Run(int(a), int(b))
        for a, b in zip(
            np.flatnonzero(edge == 1),
            np.flatnonzero(edge == -1),
            strict=True,
        )
    ]


def _equal_runs(values: NDArray, free: NDArray) -> list[_Run]:
    """Return the runs of equal values, longer than one."""
    same = np.zeros(len(values), dtype=bool)
    same[1:] = (values[1:] == values[:-1]) & free[1:] & free[:-1]
    return [_Run(r.start - 1, r.end) for r in _runs(same)]


def _find_top(values: NDArray, free: NDArray) -> float:
    """Return the top of a sensor that reached it, or infinity.

    A flood has one highest value. A top is reached many times, far
    above the usual values.
    """
    known = values[free]
    if len(known) < 10:
        return np.inf
    top = known.max()
    at_top = np.flatnonzero((values == top) & free)
    in_a_row = max(r.end - r.start for r in _runs(values == top))
    far = top > 5 * np.median(known) > 0
    return (
        top if far and len(at_top) >= 3 and in_a_row >= 3 else np.inf
    )


def _find_stuck(
    name: str, values: NDArray, free: NDArray
) -> list[_Run]:
    """Return the runs that are too long for a sensor that works."""
    runs = _equal_runs(values, free)
    size = np.array([r.end - r.start for r in runs])
    known = int(free.sum())
    most = _longest_by_chance(size, known, known)
    level = values.copy()
    if name not in _LINEAR:
        level = np.log(np.maximum(values, 1e-3))
    near = 0.1 if name in _LINEAR else np.log(1.5)
    starts = np.array([r.start for r in runs], dtype=int)
    out = []
    for i in np.flatnonzero(size > most):
        # A display of 0.1 NTU repeats 1.0 often, and 250 never. So
        # the values of the same size decide. Runs far too long are
        # left out of them, and so is this one.
        here = level[starts[i]]
        others = np.abs(level[starts] - here) < near
        others &= size < 3 * most
        others[i] = False
        alike = int((np.abs(level[free] - here) < near).sum())
        alike -= int(size[i])
        if alike >= 30:
            limit = _longest_by_chance(size[others], alike, known)
            if size[i] <= limit:
                continue
        out.append(runs[i])
    return out


def _longest_by_chance(size: NDArray, known: int, whole: int) -> float:
    """Return the longest run that chance gives in ``known`` values.

    The chance to repeat a value comes from the runs that are not too
    long, and the limit from this chance, until both agree.
    """
    limit = 5.0
    for _ in range(100):
        kept = size[size <= limit]
        pairs = known - 1 - (size[size > limit] - 1).sum()
        chance = ((kept - 1).sum() + 1) / (max(pairs, 0) + 2)
        found = 1 + np.log(whole / _RARE) / -np.log(min(chance, 0.99))
        found = max(5.0, found)
        if found <= limit:
            break
        limit = found
    return limit


def _jumps(name: str, values: NDArray, free: NDArray) -> NDArray:
    """Find one or two values far from both sides."""
    level = values.copy()
    if name not in _LINEAR:
        level = np.log(np.maximum(values, 1e-3))
    index = np.flatnonzero(free)
    x = level[index]
    wrong = np.zeros(len(values), dtype=bool)
    if len(x) < 10:
        return wrong
    change = np.abs(np.diff(x))
    # The usual change, and the resolution of the display.
    usual = max(np.median(change), np.quantile(change, 0.9) / 2, 1e-9)
    least = {"ph": 0.3, "temperature": 1.5}.get(name, np.log(1.5))
    limit = max(12 * usual, least)
    for size in (1, 2):
        before, after = x[: -size - 1], x[size + 1 :]
        for k in range(size):
            middle = x[1 + k : 1 + k + len(before)]
            up = np.minimum(middle - before, middle - after)
            down = np.minimum(before - middle, after - middle)
            far = np.maximum(up, down) > limit
            # Both sides must agree with each other.
            far &= np.abs(after - before) < limit / 2
            wrong[index[1 + k : 1 + k + len(before)][far]] = True
    return wrong


def _drift(
    name: str, date: pd.Series, sensor: pd.Series, hand: pd.Series
) -> tuple[dict[str, float], dict[str, Any] | None]:
    """Compare a sensor with the samples, and look for a trend."""
    linear = name in _LINEAR
    if linear:
        gap = (sensor - hand).to_numpy()
    else:
        gap = np.log(sensor / hand).to_numpy()
    month = (date - date.iloc[0]) / pd.Timedelta(days=_MONTH)
    month = month.to_numpy(dtype=float)
    slope = theilslopes(gap, month).slope if np.ptp(month) else 0.0
    p_value = kendalltau(month, gap).pvalue
    p_value = 1.0 if np.isnan(p_value) else float(p_value)
    usual = float(np.median(gap))

    def show(value: float) -> float:
        return float(value if linear else 100 * np.expm1(value))

    row = {
        "pairs": len(gap),
        "difference": show(usual),
        "per_month": show(slope),
        "p_value": p_value,
    }
    matters = _MATTERS.get(name, np.log(1.1))
    unit = {"ph": "", "temperature": " °C"}.get(name, "%")
    problem = None
    whole = slope * np.ptp(month)
    above = int((gap > 0).sum())
    sided = binomtest(above, len(gap)).pvalue
    if p_value < 0.01 and abs(whole) > matters:
        side = "rises" if slope > 0 else "falls"
        problem = (
            "drift",
            (
                f"`{name}` {side} by {short(abs(show(slope)))}{unit} "
                "each month against the hand samples. Clean and "
                "calibrate the sensor."
            ),
        )
    elif sided < 0.01 and abs(usual) > matters:
        side = "above" if usual > 0 else "below"
        problem = (
            "difference",
            (
                f"`{name}` is usually {short(abs(show(usual)))}{unit} "
                f"{side} the hand samples. Calibrate the sensor, or "
                "check the two methods."
            ),
        )
    if problem is None:
        return row, None
    return row, {
        "quantity": name,
        "problem": problem[0],
        "start": date.iloc[0],
        "end": date.iloc[-1],
        "values": len(gap),
        "detail": problem[1],
    }
