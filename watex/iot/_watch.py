from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import COUNT, DURATION, POSITIVE
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..io import read_station
from ..io._river import to_dates
from ..io._station import PROBES, fill_slots, one_site
from ..io._table import read_table
from ..utils.validation import check_option, short

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: From the best to the worst.
STATES = ("green", "grey", "orange", "red")
UNITS = {
    "turbidity": " NTU",
    "conductivity": " µS/cm",
    "temperature": " °C",
    "dissolved_oxygen": " mg/L",
    "chlorine": " mg/L",
}
NAMES = {"ph": "pH"}


class Kind(NamedTuple):
    """How a quantity of the water changes."""

    #: The changes multiply the value, and do not add to it.
    relative: bool
    #: Smallest change that is worth an alert: 1.5 times, or 0.3 pH.
    least: float
    #: Outside, the probe is wrong.
    possible: tuple[float, float]


KINDS = {
    "turbidity": Kind(True, 1.5, (0.0, 1e5)),
    "conductivity": Kind(True, 1.1, (0.0, 2e5)),
    "temperature": Kind(False, 1.5, (0.0, 50.0)),
    "ph": Kind(False, 0.3, (0.0, 14.0)),
    "dissolved_oxygen": Kind(False, 1.0, (0.0, 30.0)),
    "chlorine": Kind(False, 0.3, (0.0, 20.0)),
}
_OTHER = Kind(True, 1.3, (0.0, np.inf))
# Below this value, a part of it means nothing.
_FLOOR = {"turbidity": 0.5, "conductivity": 5.0}
# The largest of the usual changes, as a quantile.
_USUAL = 0.9
#: After this time, the new water is the usual one.
_HOLD = "2D"
#: Rain of a day that can change a river (mm).
_RAIN = 5.0
# What can be said of a value, the worst first, and its state.
_CASES = [
    "outside",
    "unusual",
    "missing",
    "impossible",
    "stuck",
    "learning",
]
_RANKS = {"outside": 3, "unusual": 2}
_ALERTS = [
    "start",
    "end",
    "state",
    "quantity",
    "value",
    "reason",
    "flood",
]


@register(
    "iot.water_watch",
    summary="State of the water at each measurement, and the alerts",
    status="experimental",
    assumptions=(
        "A pollution changes the water more than usual at this "
        "place, in some hours or in two days."
    ),
)
@with_docs(SHARED_DOCS)
class WaterWatch(BaseSurveyModel):
    """Follow the water of a station, and say when it is not usual.

    Each measurement gets a state:

    - ``"green"``: the values are known, and nothing is unusual;
    - ``"orange"``: the water changed much more than usual at this
      place, and the next measurement confirmed it;
    - ``"red"``: a value is outside your limits. The first one is
      enough;
    - ``"grey"``: a value is missing, or its probe is doubtful. This
      is never a green.

    Each state uses only what was known at its date, so the past
    shows what the station would have said.

    Parameters
    ----------
    limits : dict, optional
        Range that is accepted at this place, such as
        ``{"turbidity": 50, "ph": (6.5, 8.5)}``. One number is the
        highest value. WATex gives none: they depend on the use of
        the water.
    sensitivity : float, default=3.0
        How many times larger than the usual ones a change must be.
        A smaller number sees more, with more false alerts.
    change : str, default="6h"
        The value is compared with those of this time before, to see
        a sudden pollution.
    slow : str or None, default="2D"
        The same with a longer time, to see a slow one. With None,
        there are fewer false alerts, and a pollution that takes a
        day to come is missed.
    window : str, default="14D"
        Time that says which changes are usual. It follows the
        season.
    confirm : int, default=2
        Measurements in a row that make an orange or a grey alert.
    quiet : str, default="6h"
        Two alerts closer than this are the same one.
    %(verbose)s

    Attributes
    ----------
    states_ : DataFrame
        One row for each expected date: ``state``, ``reason``, and
        ``flood``, True when the river or the rain explains a change.
    alerts_ : DataFrame
        One row for each alert: ``start``, ``end``, ``state``,
        ``quantity``, its most unusual ``value``, ``reason`` and
        ``flood``.
    orange_, red_, grey_ : int
        Number of alerts of each state.
    green_share_ : float
        Part of the dates that are green (percent).
    received_ : float
        Part of the expected messages that arrived (percent).
    state_ : str
        The last state.
    data_ : DataFrame
        The records on regular dates. A lost message is a row of
        missing values.

    See Also
    --------
    watex.AlertReview : Count what the alerts saw and missed.
    watex.ProbeCorrection : Correct the probes first.

    Notes
    -----
    The change is the value against the median of the last 6 hours,
    and against that of the last 2 days. Each one is compared with the
    90 %% quantile of such changes in the last 14 days.
    For the turbidity and the conductivity, it is a ratio.

    The rule of three standard deviations looks at the level, not at
    the change. On real rivers, it saw fewer sudden pollutions, and
    gave three times more false alerts: see the guide.

    An orange alert ends when the water is as it was before, or after
    two days: the new water is then the usual one. If the water gets
    worse during an alert, after ``quiet``, a new one begins.

    In a flood, every river changes fast. An unusual change is then
    not an alert, if the station measures the ``level``, the ``flow``
    or the ``rain``. A slow change is not looked for during ``slow``
    after the flood. Your limits still work.

    The first days teach what is usual, about a third of ``window``.
    Until then the state is grey, unless a limit is passed.

    Green does not mean safe to drink: these probes do not see germs
    or metals.

    Examples
    --------
    >>> import watex as wx
    >>> station = wx.simulate_station(90)
    >>> watch = wx.WaterWatch({"turbidity": 400, "ph": (6, 9)})
    >>> watch = watch.fit(station.records)
    >>> sorted(watch.states_["state"].unique())
    ['green', 'grey', 'orange', 'red']
    """

    _kind = "Watch of a water"
    _reader = staticmethod(read_station)
    _results = {
        "state": "",
        "orange": "",
        "red": "",
        "grey": "",
        "green_share": "%",
        "received": "%",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "limits": [Mapping, None],
        "sensitivity": POSITIVE,
        "change": DURATION,
        "slow": [*DURATION, None],
        "window": DURATION,
        "confirm": COUNT,
        "quiet": DURATION,
    }

    def __init__(
        self,
        limits: Mapping[str, Any] | None = None,
        *,
        sensitivity: float = 3.0,
        change: str = "6h",
        slow: str | None = "2D",
        window: str = "14D",
        confirm: int = 2,
        quiet: str = "6h",
        verbose: int | bool | None = None,
    ) -> None:
        self.limits = limits
        self.sensitivity = sensitivity
        self.change = change
        self.slow = slow
        self.window = window
        self.confirm = confirm
        self.quiet = quiet
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        visits: SurveyLike | Sequence[Any] | None = None,
        site: str | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> WaterWatch:
        """Give the state of each date of a record.

        Parameters
        ----------
        %(data_survey)s
            The records of a station, as for ``read_station``.
        visits : sequence of dates, DataFrame or path, optional
            When somebody cleaned the probes: dates, or a table with
            ``date``. A clean probe jumps, and this is not an alert.
        site : str, optional
            The station, if the records have several.
        %(columns)s
        %(sheet)s

        Returns
        -------
        WaterWatch
            The fitted object.
        """
        frame = read_station(
            data, site=site, columns=columns, sheet=sheet
        )
        name = one_site(frame)
        log = list(frame.attrs["log"])
        step = next(iter(frame.attrs["every"].values()))
        if pd.isna(step) or len(frame) < 3:
            raise ValidationError(
                "At least 3 measurements are needed to follow a water."
            )
        names = [n for n in PROBES if n in frame]
        self._limits = self._read_limits(list(frame.columns))
        names += [n for n in self._limits if n not in names]
        if not names:
            raise ValidationError(
                "The record has no probe of WATex: "
                f"{', '.join(PROBES)}. Name yours with `limits`."
            )
        if pd.Timedelta(self.change) < 3 * step:
            raise ValidationError(
                f"`change` is {self.change}, and the station measures "
                f"every {step}. Use at least {3 * step}."
            )
        if pd.Timedelta(self.window) < 4 * pd.Timedelta(self.change):
            raise ValidationError(
                "`window` must be at least 4 times `change`."
            )
        self._times = [self.change]
        if self.slow is not None:
            if pd.Timedelta(self.slow) <= pd.Timedelta(self.change):
                raise ValidationError(
                    "`slow` must be longer than `change`, or None."
                )
            self._times.append(self.slow)
        self._names, self._step, self._site = names, step, name
        self._visits = _read_dates(visits, name)
        table = fill_slots(frame, step)
        self.data_ = table
        self.states_, self._changes = self._judge(table)
        self.alerts_ = self._group(self.states_, table)
        kinds = self.alerts_["state"].value_counts()
        self.orange_ = int(kinds.get("orange", 0))
        self.red_ = int(kinds.get("red", 0))
        self.grey_ = int(kinds.get("grey", 0))
        state = self.states_["state"]
        self.state_ = str(state.iloc[-1])
        self.green_share_ = float(100 * (state == "green").mean())
        self.received_ = 100 * float(
            next(iter(frame.attrs["received"].values()))
        )
        self._tell(log)
        return self._finish(log)

    @with_docs(SHARED_DOCS)
    def predict(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
    ) -> pd.DataFrame:
        """Give the state of the messages that came after the record.

        Parameters
        ----------
        %(data_survey)s
            The new messages only.
        %(columns)s

        Returns
        -------
        DataFrame
            The rows of ``states_`` for the new dates.
        """
        self._check_fitted()
        new = read_station(
            data, site=self._pick(data), columns=columns
        )
        last = self.data_["date"].iloc[-1]
        new = new[new["date"] > last + self._step / 2]
        if new.empty:
            raise ValidationError(
                f"No message is later than {last}, the last one that "
                "is known."
            )
        absent = [n for n in self._names if n not in new]
        new = new.assign(**dict.fromkeys(absent, np.nan))
        keep = [c for c in self.data_ if c in new]
        whole = pd.concat(
            [self.data_[keep], new[keep]], ignore_index=True
        )
        states, _ = self._judge(fill_slots(whole, self._step))
        return states.iloc[len(self.data_) :].reset_index(drop=True)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``alerts_``.

        Returns
        -------
        DataFrame
            One row for each alert.
        """
        self._check_fitted()
        return self.alerts_.copy()

    def messages(
        self, state: str | None = None, *, most: int = 160
    ) -> list[str]:
        """Write a short text for each alert, ready for an SMS.

        WATex does not send it: give it to the service of your choice.

        Parameters
        ----------
        state : str, optional
            Only the alerts ``"orange"``, ``"red"`` or ``"grey"``.
        most : int, default=160
            Longest text. An SMS has 160 letters without accents.

        Returns
        -------
        list of str

        Examples
        --------
        >>> import watex as wx
        >>> station = wx.simulate_station(90)
        >>> watch = wx.WaterWatch({"turbidity": 400})
        >>> watch = watch.fit(station.records)
        >>> all(len(t) <= 160 for t in watch.messages())
        True
        """
        self._check_fitted()
        table = self.alerts_
        if state is not None:
            check_option(state, STATES[1:], "state")
            table = table[table["state"] == state]
        place = f" {self._site}" if self._site else ""
        todo = {
            "red": "Take a sample now.",
            "orange": "Look at the site, take a sample.",
            "grey": "Check the station.",
        }
        out = []
        for row in table.itertuples():
            head = (
                f"{row.state.upper()}{place} {row.start:%d/%m %H:%M}"
            )
            # These signs cost a whole SMS each 70 letters.
            text = row.reason.replace("µ", "u").replace("°", "")
            room = most - len(head) - len(todo[row.state]) - 4
            if len(text) > room:
                text = text[: max(room - 3, 0)] + "..."
            out.append(f"{head}: {text}. {todo[row.state]}"[:most])
        return out

    def rules(self) -> dict[str, Any]:
        """Return the rules of today, for the board of the station.

        With them, a station gives its alerts without a network. The
        usual changes follow the season, so send new rules each week.

        Returns
        -------
        dict
            ``made``, ``every_minutes``, ``confirm``, and for each
            quantity: ``low``, ``high``, the limits; ``relative``,
            True for a ratio; ``before``, the number of measurements
            whose median is compared with the new one; and
            ``change``, the change that is unusual. ``slow_before``
            and ``slow_change`` are the same for a slow pollution.
        """
        self._check_fitted()
        size = self._size(self.change)
        out: dict[str, Any] = {}
        for name in self._names:
            low, high = self._limits.get(name, (None, None))
            kind = KINDS.get(name, _OTHER)
            ends = self._changes[name][["sudden", "slow"]].iloc[-1]
            if kind.relative:
                ends = np.exp(ends)
            out[name] = {
                "low": _finite(low),
                "high": _finite(high),
                "relative": kind.relative,
                "before": size,
                "change": _finite(ends["sudden"]),
            }
            if self.slow is not None:
                out[name] |= {
                    "slow_before": self._size(self.slow),
                    "slow_change": _finite(ends["slow"]),
                }
        last = self.data_["date"].iloc[-1]
        return {
            "site": self._site,
            "made": last.isoformat(),
            "every_minutes": self._step / pd.Timedelta("1min"),
            "confirm": self.confirm,
            "quantities": out,
        }

    def write_rules(self, path: str | Path) -> Path:
        """Write :meth:`rules` in a JSON file.

        Parameters
        ----------
        path : path-like
            File to write.

        Returns
        -------
        Path
        """
        path = Path(path)
        text = json.dumps(self.rules(), indent=1)
        path.write_text(text + "\n", encoding="utf-8")
        return path

    @with_docs(SHARED_DOCS)
    def plot(
        self, sensor: str | None = None, *, ax: Axes | None = None
    ) -> Axes:
        """Draw a probe, with the states behind it.

        Parameters
        ----------
        sensor : str, optional
            Column to draw. By default, the one with most alerts.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_watch

        self._check_fitted()
        if sensor is None:
            count = {
                n: self.alerts_["quantity"]
                .str.contains(n, regex=False)
                .sum()
                for n in self._names
            }
            sensor = max(count, key=lambda n: count[n])
        check_option(sensor, self._names, "sensor")
        return plot_watch(self, sensor, ax)

    def _pick(self, data: Any) -> str | None:
        """Name the station only if the new table has one."""
        if self._site is None:
            return None
        frame = read_station(data)
        return self._site if "site" in frame else None

    def _size(self, time: str) -> int:
        return max(1, round(pd.Timedelta(time) / self._step))

    def _read_limits(
        self, columns: list[str]
    ) -> dict[str, tuple[float, float]]:
        out = {}
        for name, given in (self.limits or {}).items():
            known = [c for c in columns if c not in ("date", "site")]
            check_option(name, known, "limits")
            try:
                ends = np.atleast_1d(np.asarray(given, dtype=float))
            except (TypeError, ValueError):
                ends = np.array([np.nan, np.nan])
            if len(ends) == 1:
                ends = np.array([-np.inf, ends[0]])
            if len(ends) != 2 or not ends[0] < ends[1]:
                raise ValidationError(
                    f"The limit of {name!r} is its highest value, or "
                    f"(lowest, highest). Got {given!r}."
                )
            out[name] = (float(ends[0]), float(ends[1]))
        return out

    def _judge(
        self, table: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """Return the state of each row, from the rows before it."""
        n = len(table)
        flood = self._find_floods(table)
        level = np.zeros(n, dtype=int)
        reasons = np.full(n, "", dtype=object)
        learning = np.zeros(n, dtype=bool)
        changes, worse = {}, np.zeros(n, dtype=bool)
        for name in self._names:
            kind = KINDS.get(name, _OTHER)
            values = table[name].astype(float)
            low, high = kind.possible
            wrong = (values < low) | (values > high)
            stuck = self._find_stuck(values)
            good = values.mask(wrong | stuck)
            unusual, moved = self._find_changes(
                name, good, kind, flood, table["date"]
            )
            changes[name] = moved
            worse |= moved["worse"].to_numpy()
            least, most = self._limits.get(name, (-np.inf, np.inf))
            outside = ((good < least) | (good > most)).to_numpy()
            young = (good.notna() & moved["limit"].isna()).to_numpy()
            learning |= young
            unit, label = UNITS.get(name, ""), NAMES.get(name, name)
            found = np.select(
                [outside, unusual, values.isna(), wrong, stuck, young],
                _CASES,
                "",
            )
            for i in np.flatnonzero(found != ""):
                rank = _RANKS.get(found[i], 1)
                now = f"{label} {short(values[i])}{unit}"
                text = {
                    "outside": now,
                    "unusual": (
                        f"{now}, was {short(moved['before'][i])} "
                        "before"
                    ),
                    "missing": f"no {label}",
                    "impossible": f"{now} is impossible",
                    "stuck": f"{label} is stuck",
                    "learning": f"learning what is usual for {label}",
                }[found[i]]
                if rank == 3:
                    end = least if values[i] < least else most
                    text += f", limit {short(end)}"
                if rank > level[i]:
                    level[i], reasons[i] = rank, text
                elif rank == level[i]:
                    reasons[i] += f", {text}"
        states = pd.DataFrame(
            {
                "date": table["date"],
                "state": np.array(STATES, dtype=object)[level],
                "reason": reasons,
                "flood": flood.to_numpy(),
            }
        )
        states["learning"] = learning
        self._worse = worse
        return states, changes

    def _find_changes(
        self,
        name: str,
        values: pd.Series,
        kind: Kind,
        flood: pd.Series,
        date: pd.Series,
    ) -> tuple[NDArray, pd.DataFrame]:
        """Find the sudden changes, then the slow ones."""
        unusual = np.zeros(len(values), dtype=bool)
        kept = None
        for time in self._times:
            moved = self._compare(name, values, kind, time)
            over = moved["change"].abs() > moved["limit"]
            # The same side, in measurements that follow each other.
            side = np.sign(moved["change"]).where(over, 0.0)
            same = side.ne(0)
            for k in range(1, self.confirm):
                same &= side.eq(side.shift(k))
            same &= ~self._find_visits(date, time)
            if kept is None:
                same &= ~flood
            else:
                # A flood stays in the level before for that long.
                size = self._size(time)
                recent = flood.rolling(size + 1, min_periods=1).max()
                same &= recent.eq(0)
            if kept is None:
                # A new jump, if it goes farther from the usual water.
                jump = same & ~same.shift(1, fill_value=False)
                way = np.sign(moved["change"])
            found = self._follow(moved, same, self._size(time))
            if kept is None:
                kept = moved
                kept["sudden"] = moved["limit"]
                kept["slow"] = np.nan
            else:
                kept["slow"] = moved["limit"]
                new = found & ~unusual
                columns = ["change", "limit", "before"]
                kept.loc[new, columns] = moved.loc[new, columns]
            unusual |= found
        kept["worse"] = (
            jump & unusual & way.eq(np.sign(kept["change"]))
        )
        if kind.relative:
            kept["before"] = np.exp(kept["before"])
        return unusual, kept

    def _compare(
        self, name: str, values: pd.Series, kind: Kind, time: str
    ) -> pd.DataFrame:
        """Compare each value with the hours and the days before."""
        level = values
        if kind.relative:
            level = np.log(values.clip(lower=_FLOOR.get(name, 1e-6)))
        size = self._size(time)
        before = level.shift(1).rolling(
            size, min_periods=max(2, size // 2)
        )
        before = before.median()
        change = level - before
        days = self._size(self.window)
        # The last hours are not in the usual ones: a pollution must
        # not hide itself.
        usual = change.abs().shift(size)
        usual = usual.rolling(days, min_periods=max(4, days // 3))
        usual = usual.quantile(_USUAL)
        least = np.log(kind.least) if kind.relative else kind.least
        limit = (self.sensitivity * usual).clip(lower=least)
        return pd.DataFrame(
            {
                "level": level,
                "change": change,
                "limit": limit,
                "before": before,
            }
        )

    def _follow(
        self, moved: pd.DataFrame, start: pd.Series, after: int
    ) -> NDArray:
        """Keep an alert until the water is as it was before.

        Without this, the return to the usual water would be a second
        alert, as large as the first one.
        """
        level = moved["level"].to_numpy(dtype=float)
        limit = moved["limit"].to_numpy(dtype=float)
        change = moved["change"].to_numpy(dtype=float, copy=True)
        begins = start.to_numpy(dtype=bool)
        before = moved["before"].to_numpy(dtype=float, copy=True)
        out = np.zeros(len(level), dtype=bool)
        longest = self._size(_HOLD)
        free = 0
        for i in np.flatnonzero(begins):
            if i < free:
                continue
            usual = level[i] - change[i]
            part = np.abs(level[i : i + longest] - usual)
            # A missing value does not end an alert.
            back = np.flatnonzero(part <= limit[i])
            size = int(back[0]) if len(back) else len(part)
            out[i : i + size] = np.isfinite(part[:size])
            # All the alert is compared with the water before it.
            before[i : i + size] = usual
            change[i : i + size] = level[i : i + size] - usual
            # The last hours still hold the alert, so the next ones
            # are compared with the water before it.
            free = i + size
            rest = slice(free, free + after)
            before[rest] = usual
            change[rest] = level[rest] - usual
            far = np.abs(change[rest]) > limit[i]
            again = far & begins[rest]
            if len(back):
                free += int(np.argmax(again)) if again.any() else after
        moved["change"], moved["before"] = change, before
        return out

    def _find_stuck(self, values: pd.Series) -> pd.Series:
        """Find a probe that repeats the same value for too long."""
        new = values.ne(values.shift()) | values.isna()
        run = values.groupby(new.cumsum()).cumcount() + 1
        day = self._size("1D")
        # A pH with one digit repeats often, and its past says it.
        past = run.shift(day).expanding(day).quantile(0.99)
        limit = (3 * past).clip(lower=max(12, self._size("3h")))
        limit = limit.fillna(float(max(24, self._size("1D"))))
        return (run > limit) & values.notna()

    def _find_visits(self, date: pd.Series, time: str) -> pd.Series:
        """Mark the hours after a cleaning, when a probe jumps."""
        out = pd.Series(False, index=date.index)
        for when in self._visits:
            wait = date - when
            out |= (wait > -self._step) & (wait <= pd.Timedelta(time))
        return out

    def _find_floods(self, table: pd.DataFrame) -> pd.Series:
        """Say when the river rises, or when it rained a lot."""
        out = pd.Series(False, index=table.index)
        two, month = self._size("2D"), self._size("30D")
        for name in ("level", "flow"):
            if name not in table or table[name].notna().sum() < 3:
                continue
            water = table[name].ffill(limit=self._size("6h"))
            lowest = water.rolling(two, min_periods=1).min()
            rise = water - lowest
            past = rise.shift(1).expanding(max(3, month // 10))
            out |= (rise > past.quantile(0.9)) & (rise > 0)
        if "rain" in table:
            day = table["rain"].rolling(
                self._size("1D"), min_periods=1
            )
            out |= day.sum() >= _RAIN
        return out

    def _group(
        self, states: pd.DataFrame, table: pd.DataFrame
    ) -> pd.DataFrame:
        """Join the dates of the same alert."""
        quiet = self._size(self.quiet)
        state = states["state"].to_numpy()
        rows = []
        water = np.flatnonzero(np.isin(state, ("orange", "red")))
        for part in self._split_worse(water, state, quiet):
            red = part[state[part] == "red"]
            shown = red if len(red) else part
            size = [self._surprise(i, table) for i in shown]
            best = shown[int(np.argmax([s[0] for s in size]))]
            name = size[int(np.argmax([s[0] for s in size]))][1]
            rows.append(
                {
                    "start": states["date"][part[0]],
                    "end": states["date"][part[-1]],
                    "state": "red" if len(red) else "orange",
                    "quantity": name,
                    "value": float(table[name][best]),
                    "reason": states["reason"][best],
                    "flood": bool(states["flood"][part].any()),
                }
            )
        grey = np.flatnonzero(
            (state == "grey") & ~states["learning"].to_numpy()
        )
        for part in _split(grey, quiet):
            longest = max(len(p) for p in _split(part, 1))
            if longest < self.confirm:
                continue
            words = states["reason"][part].mode().iloc[0]
            rows.append(
                {
                    "start": states["date"][part[0]],
                    "end": states["date"][part[-1]],
                    "state": "grey",
                    "quantity": "",
                    "value": np.nan,
                    "reason": words,
                    "flood": False,
                }
            )
        out = pd.DataFrame(rows, columns=_ALERTS)
        return out.sort_values("start", kind="stable").reset_index(
            drop=True
        )

    def _split_worse(
        self, water: NDArray, state: NDArray, quiet: int
    ) -> list[NDArray]:
        """Split the alerts, also where the water gets worse again.

        A pollution that comes during an older alert must be told.
        """
        out = []
        for part in _split(water, quiet):
            red = state[part] == "red"
            first = red & (np.cumsum(red) == 1)
            cuts = [0]
            for k in np.flatnonzero(self._worse[part] | first):
                if part[k] - part[cuts[-1]] > quiet:
                    cuts.append(int(k))
            out += np.split(part, cuts[1:])
        return out

    def _surprise(
        self, row: int, table: pd.DataFrame
    ) -> tuple[float, str]:
        """Return how unusual a row is, and its worst quantity."""
        best = -1.0, self._names[0]
        for name in self._names:
            value = table[name][row]
            if np.isnan(value):
                continue
            low, high = self._limits.get(name, (-np.inf, np.inf))
            moved = self._changes_of(name, row)
            size = moved
            if not low <= value <= high:
                end = low if value < low else high
                size = 1e3 + abs(value - end) / max(abs(end), 1e-9)
            if size > best[0]:
                best = float(size), name
        return best

    def _changes_of(self, name: str, row: int) -> float:
        table = self._changes[name]
        ratio = abs(table["change"][row]) / table["limit"][row]
        return 0.0 if np.isnan(ratio) else float(ratio)

    def _tell(self, log: list[str]) -> None:
        if not self._limits:
            log.append(
                "Without `limits`, no state can be red. Give those of "
                "your site."
            )
        known = [
            n for n in ("level", "flow", "rain") if n in self.data_
        ]
        if not known:
            log.append(
                "The record has no level, flow or rain, so a flood "
                "looks like a pollution."
            )
        days = self.states_["learning"].sum() * self._step
        if days > pd.Timedelta(0):
            log.append(
                "WATex needed "
                f"{days / pd.Timedelta('1D'):.1f} days to learn what "
                "is usual here."
            )
        if self.state_ != "green":
            log.append(f"The last state is {self.state_}.")


def _read_dates(visits: Any, site: str | None) -> list[pd.Timestamp]:
    """Return the dates of the visits, each one once."""
    if visits is None:
        return []
    if isinstance(visits, (str, Path)):
        visits, _ = read_table(visits)
    if isinstance(visits, pd.DataFrame):
        if "date" not in visits:
            raise ValidationError("The visits have no column date.")
        if site is not None and "site" in visits:
            visits = visits[visits["site"].astype(str) == site]
        visits = visits["date"]
    dates = to_dates(pd.Series(list(visits), dtype=object), None, [])
    return sorted(dates.dropna().unique())


def _split(rows: NDArray, gap: int) -> list[NDArray]:
    if not len(rows):
        return []
    return np.split(rows, np.flatnonzero(np.diff(rows) > gap) + 1)


def _finite(value: float | None) -> float | None:
    """JSON has no word for infinity."""
    if value is None or not np.isfinite(value):
        return None
    return float(f"{value:.6g}")
