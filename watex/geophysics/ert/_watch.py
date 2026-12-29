from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import Delaunay

from ...api.docs import SHARED_DOCS
from ...api.registry import Reference, register
from ...api.typing import NDArray
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    POSITIVE,
    StrOptions,
    whole_from,
)
from ...decorators import with_docs
from ...exceptions import ValidationError
from ...utils.validation import check_option
from ._timelapse import _SMALL, TimeLapse

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_LOOK_FOR = ("fall", "rise", "both")
_COMPARE = ("line", "alone")
_VALUES = ("resistivity", "polarization")
#: Chances in 100 that a normal date stays inside of its limits.
_CHANCE = 0.99
#: A normal range from fewer dates is hardly known.
_MANY = 10
_YEAR = 330
#: A zone that is measured less than this says little.
_SEEN = 0.5
_COLUMNS = ("x1", "x2", "depth1", "depth2")
_COLORS = {"normal": "#2f6f4f", "watch": "#e08a00", "alarm": "#c92a2a"}


@register(
    "ert.watch",
    summary="Alarms on zones of a line that is measured often",
    status="experimental",
    assumptions=(
        "The first dates are normal: no leak yet, and they hold the "
        "dry and the wet seasons. An alarm asks for a visit. It does "
        "not prove a leak, and its absence does not prove that there "
        "is none."
    ),
    reference=Reference(
        authors=(
            "Dimech, A.",
            "Cheng, L.",
            "Chouteau, M.",
            "Chambers, J.",
            "Uhlemann, S.",
            "Wilkinson, P.",
            "Meldrum, P.",
            "Mary, B.",
            "Fabien-Ouellet, G.",
            "Isabelle, A.",
        ),
        year=2022,
        title=(
            "A review on applications of time-lapse electrical "
            "resistivity tomography over the last 30 years: "
            "perspectives for mining waste monitoring"
        ),
        journal="Surveys in Geophysics",
        volume="43",
        pages="1699-1759",
        doi="10.1007/s10712-022-09731-2",
    ),
)
@with_docs(SHARED_DOCS)
class ZoneWatch(BaseSurveyModel):
    """Raise an alarm when a zone of the ground leaves its usual range.

    The rain and the seasons change the resistivity of every ground.
    So the first dates teach what is usual for each zone, and each
    later date is compared with them.

    Parameters
    ----------
    zones : DataFrame or mapping
        The zones to follow: a table with ``zone``, ``x1``, ``x2``,
        ``depth1`` and ``depth2`` (m), or a dict such as
        ``{"foot": (60, 80, 0, 5)}``. A column ``limit`` gives a zone
        its own limit (%).
    n_normal : int, default=10
        Number of first dates that are normal, at least 3. A complete
        year is better.
    limit : float, optional
        Change that is too much (%). By default, each zone learns it
        from the normal dates.
    look_for : {"fall", "rise", "both"}, default="fall"
        Water and salt make the resistivity fall. A void or a drying
        makes it rise.
    compare : {"line", "alone"}, default="line"
        ``"line"`` takes away what the rest of the line does at the
        same depth, such as the effect of the rain and of the
        temperature. ``"alone"`` keeps it.
    value : {"resistivity", "polarization"}, default="resistivity"
        What to follow. ``"polarization"`` needs a ``TimeLapse`` made
        with :class:`~watex.IP`. In a landfill, new leachate often
        makes it rise: use ``look_for="rise"``.
    repeat : int, default=2
        Number of dates in a row outside of the limits that make an
        alarm. Before, the zone is only to watch.
    %(verbose)s

    Attributes
    ----------
    history_ : DataFrame
        One row for each date and zone: the ``resistivity`` (ohm.m)
        or the polarization that is followed, its ``change`` since
        the first date (%), the ``difference`` with the normal dates
        (%), its limits ``low`` and ``high`` (%), and the ``state``:
        ``"learning"``, ``"normal"``, ``"watch"`` or ``"alarm"``.
    zones_ : DataFrame
        One row for each zone: its place, its state at the last date,
        the smallest ``fall`` and ``rise`` that it can show (%),
        ``since``, the first date of an alarm that still lasts, and
        ``seen``, the part of the zone that the line measures.
    alarms_ : DataFrame
        One row for each alarm: its zone, its first and last date, and
        the largest difference (%).
    n_alarms_ : int
        Number of zones in alarm at the last date.
    n_dates_ : int
        Number of dates.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=16)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> usual = mesh.fill(300)
    >>> leak = usual.copy()
    >>> leak[mesh.box(x=(30, 45), depth=(0, 8))] = 150
    >>> lines = {
    ...     f"week {i}": wx.Ground2D(
    ...         mesh, usual if i < 5 else leak
    ...     ).simulate(plan, noise=0.005, random_state=i)
    ...     for i in range(7)
    ... }
    >>> lapse = wx.TimeLapse().fit(lines)
    >>> watch = wx.ZoneWatch({"foot": (30, 45, 0, 8)}, n_normal=5)
    >>> watch.fit(lapse).zones_["state"].tolist()
    ['alarm']
    """

    _kind = "Watch of the zones"
    _results = {"n_dates": "", "n_alarms": ""}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "zones": [pd.DataFrame, Mapping],
        "n_normal": [whole_from(3)],
        "limit": [*POSITIVE, None],
        "look_for": [StrOptions(_LOOK_FOR)],
        "compare": [StrOptions(_COMPARE)],
        "value": [StrOptions(_VALUES)],
        "repeat": [whole_from(1)],
    }

    def __init__(
        self,
        zones: pd.DataFrame | Mapping[str, Any],
        *,
        n_normal: int = 10,
        limit: float | None = None,
        look_for: str = "fall",
        compare: str = "line",
        value: str = "resistivity",
        repeat: int = 2,
        verbose: int | bool | None = None,
    ) -> None:
        self.zones = zones
        self.n_normal = n_normal
        self.limit = limit
        self.look_for = look_for
        self.compare = compare
        self.value = value
        self.repeat = repeat
        self.verbose = verbose

    def fit(self, lapse: TimeLapse) -> ZoneWatch:
        """Learn the normal dates, then judge the later ones.

        Parameters
        ----------
        lapse : TimeLapse
            The changes of the line, already fitted.

        Returns
        -------
        ZoneWatch
            The fitted object.
        """
        if not isinstance(lapse, TimeLapse):
            raise ValidationError(
                "Give a fitted TimeLapse, such as "
                "TimeLapse().fit(surveys)."
            )
        lapse._check_fitted()
        if self.value == "polarization" and lapse.ip_ is None:
            raise ValidationError(
                "This TimeLapse has no polarization. Make it with "
                "TimeLapse(IP())."
            )
        dates, count = lapse.dates_, self.n_normal
        if len(dates) <= count:
            raise ValidationError(
                f"There are {len(dates)} dates, and the first {count} "
                "teach what is normal. Give more dates, or fewer in "
                "`n_normal` (3 or more)."
            )
        zones = _read_zones(self.zones)
        log: list[str] = []
        self._check_dates(dates, log)
        rows, tables = [], []
        for zone in zones.itertuples(index=False):
            table = self._follow(zone, lapse, log)
            tables.append(table)
            rows.append(self._judge(zone, table))
            share = _see(lapse, zone)
            rows[-1]["seen"] = share
            if share < _SEEN:
                log.append(
                    f"{zone.zone}: the line measures only {share:.0%} "
                    "of this zone. No alarm says little there. Move "
                    "it, or use a longer line."
                )
        self.history_ = pd.concat(tables, ignore_index=True)
        self.zones_ = pd.DataFrame(rows)
        self.alarms_ = _find_alarms(tables)
        self.n_alarms_ = int((self.zones_["state"] == "alarm").sum())
        self.n_dates_ = len(dates)
        for name, misfit in lapse.quality_["misfit"].items():
            if misfit > 300 * lapse.change_error:
                log.append(
                    f"{name}: the data are not explained well (misfit "
                    f"{misfit:.1f}%). Check the electrodes before you "
                    "trust an alarm of this date."
                )
        self.lapse_ = lapse
        return self._finish(log)

    def _check_dates(self, dates: list[str], log: list[str]) -> None:
        count = self.n_normal
        if self.limit is None and count < _MANY:
            log.append(
                f"Only {count} normal dates: the limits are wide, "
                f"and a small change is not seen. Use {_MANY} dates "
                "or more."
            )
        when = read_dates(dates)
        if when is None:
            return
        if not when.is_monotonic_increasing:
            raise ValidationError(
                "The dates are not in the order of time."
            )
        length = (when[count - 1] - when[0]).days
        if length < _YEAR:
            log.append(
                f"The normal dates cover {length} days. A season "
                "that they do not hold can raise a false alarm. "
                "Increase `n_normal` when a year is measured."
            )

    def _follow(
        self, zone: Any, lapse: TimeLapse, log: list[str]
    ) -> pd.DataFrame:
        """Return the history of one zone, with its limits."""
        x, depth = (zone.x1, zone.x2), (zone.depth1, zone.depth2)
        found = lapse.zone(x, depth)
        polarized = self.value == "polarization"
        name = lapse.ip_ if polarized else "resistivity"
        table = lapse.ip_sections_ if polarized else lapse.sections_
        logs = np.log(np.abs(found[name].to_numpy()))
        moved = logs - logs[0]
        value = moved
        if self.compare == "line":
            rest = _move_of_rest(table, lapse.dates_, x, depth)
            if rest is None:
                log.append(
                    f"{zone.zone}: the line is too short to compare "
                    "this zone with the rest of it."
                )
            else:
                value = moved - rest
        count = self.n_normal
        known = value[:count]
        value = value - known.mean()
        own = getattr(zone, "limit", None)
        limit = self.limit if own is None or pd.isna(own) else own
        if limit is None:
            size = _learn_limit(known)
            low, high = -size, size
        else:
            low = np.log1p(-min(limit, 99.0) / 100)
            high = np.log1p(limit / 100)
        out = np.zeros(len(value), dtype=bool)
        if self.look_for != "rise":
            out |= value < low
        if self.look_for != "fall":
            out |= value > high
        state = np.where(out, "watch", "normal").astype(object)
        state[_last_in_a_row(out, self.repeat, count)] = "alarm"
        state[:count] = "learning"
        return pd.DataFrame(
            {
                "date": lapse.dates_,
                "zone": zone.zone,
                name: found[name].to_numpy(),
                "change": 100 * np.expm1(moved),
                "difference": 100 * np.expm1(value),
                "low": 100 * np.expm1(low),
                "high": 100 * np.expm1(high),
                "state": state,
            }
        )

    def _judge(self, zone: Any, table: pd.DataFrame) -> dict[str, Any]:
        """Return the row of a zone at the last date."""
        last = table.iloc[-1]
        since = ""
        if last["state"] == "alarm":
            calm = np.flatnonzero(table["state"] != "alarm")
            since = table["date"].iloc[calm[-1] + 1]
        return {
            "zone": zone.zone,
            **{name: getattr(zone, name) for name in _COLUMNS},
            "state": last["state"],
            "difference": last["difference"],
            "fall": -last["low"],
            "rise": last["high"],
            "since": since,
        }

    def plot(self, zone: str | None = None, ax: Axes | None = None):
        """Draw the history of a zone with its limits.

        Parameters
        ----------
        zone : str, optional
            Its name. By default, the first one.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ...plotting import new_axes, tidy

        self._check_fitted()
        names = self.zones_["zone"].tolist()
        zone = check_option(zone or names[0], names, "zone")
        table = self.history_[self.history_["zone"] == zone]
        when = read_dates(table["date"].tolist())
        place = np.arange(len(table)) if when is None else when
        ax = new_axes(ax, (9, 3.8))
        ax.axhspan(
            *(table["low"].iloc[0], table["high"].iloc[0]),
            *(0, 1),
            color="#2f6f4f",
            alpha=0.1,
            linewidth=0,
            label="Usual range",
        )
        last = place[self.n_normal - 1]
        ax.axvline(last, color="#8a93a0", linestyle=":", linewidth=1)
        ax.annotate(
            "normal dates end",
            (last, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-4, -4),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8,
            color="#5b6572",
        )
        value = table["difference"].to_numpy()
        ax.plot(place, value, color="#8a93a0", linewidth=1)
        state = table["state"].replace("learning", "normal")
        for name, color in _COLORS.items():
            here = (state == name).to_numpy()
            if here.any():
                ax.plot(
                    place[here],
                    value[here],
                    linestyle="",
                    marker={"normal": "o", "watch": "D"}.get(
                        name, "s"
                    ),
                    markersize=5,
                    color=color,
                    label=name.capitalize(),
                )
        if when is None:
            step = max(1, len(table) // 12)
            ax.set_xticks(place[::step], table["date"][::step])
        ax.set_ylabel("Difference with\nthe normal dates (%)")
        # Not in tidy: its legend would cover the dates.
        return tidy(ax, zone, below=-0.2)

    def write_report(
        self,
        path: str | Path,
        *,
        title: str = "Monitoring",
        author: str = "",
        reviewer: str = "",
    ) -> Path:
        """Write the report of the last date, to check and sign.

        Parameters
        ----------
        path : str or Path
            The file to write, such as ``"december.html"``. A browser
            opens it, and prints it to paper or PDF.
        title : str, default="Monitoring"
            Name of the dam or of the site.
        author : str, optional
            Who made the study.
        reviewer : str, optional
            The engineer who checked it. Without a name, the report
            says that nobody has.

        Returns
        -------
        Path
            The file.
        """
        from ._watch_report import write_report

        self._check_fitted()
        return write_report(self, Path(path), title, author, reviewer)


def read_dates(names: list[str]) -> pd.DatetimeIndex | None:
    """Return the names as dates, or None if one is not a date."""
    # "week 3" and "12" are not dates, but pandas tries.
    if not all(sum(c.isdigit() for c in name) >= 6 for name in names):
        return None
    found = pd.to_datetime(
        pd.Series(names), errors="coerce", format="ISO8601"
    )
    return None if found.isna().any() else pd.DatetimeIndex(found)


def _read_zones(zones: Any) -> pd.DataFrame:
    """Return a table of the zones, checked."""
    if isinstance(zones, Mapping):
        rows = []
        for name, limits in zones.items():
            if len(limits) != 4 or not all(
                isinstance(v, Real) for v in limits
            ):
                raise ValidationError(
                    f"{name!r} needs four numbers in m: x1, x2, "
                    f"depth1, depth2. Got {limits!r}."
                )
            rows.append((name, *limits))
        zones = pd.DataFrame(rows, columns=["zone", *_COLUMNS])
    lost = [c for c in ("zone", *_COLUMNS) if c not in zones]
    if lost:
        raise ValidationError(
            f"The table of the zones has no column {lost}."
        )
    if zones.empty:
        raise ValidationError("Give one zone or more to watch.")
    zones = zones.astype(
        {"zone": str, **dict.fromkeys(_COLUMNS, float)}
    )
    if zones["zone"].duplicated().any():
        raise ValidationError("Each zone needs its own name.")
    wrong = ~(
        (zones["x1"] < zones["x2"])
        & (zones["depth1"] < zones["depth2"])
        & (zones["depth1"] >= 0)
    )
    if wrong.any():
        raise ValidationError(
            f"{zones.loc[wrong, 'zone'].iloc[0]!r} needs x1 < x2 and "
            "0 <= depth1 < depth2."
        )
    return zones.reset_index(drop=True)


def _see(lapse: TimeLapse, zone: Any) -> float:
    """Return the part of a zone where there are measurements."""
    place = lapse.ert_.survey_.pseudo_position()
    x, depth = place["x"].to_numpy(), place["depth"].to_numpy()
    top = [[x.min(), 0.0], [x.max(), 0.0]]
    known = Delaunay(np.vstack([top, np.column_stack([x, depth])]))
    points = np.meshgrid(
        np.linspace(zone.x1, zone.x2, 21),
        np.linspace(zone.depth1, zone.depth2, 21),
    )
    points = np.column_stack([one.ravel() for one in points])
    return float((known.find_simplex(points) >= 0).mean())


def _move_of_rest(
    table: pd.DataFrame,
    dates: list[str],
    x: tuple[float, float],
    depth: tuple[float, float],
) -> NDArray | None:
    """Return the change of the line at this depth, out of the zone.

    It is a logarithm, for each date. The blocks near the zone are not
    used: a change in the zone spreads there.
    """
    margin = (x[1] - x[0]) / 2
    beside = ~table["x"].between(x[0] - margin, x[1] + margin)
    rest = table[beside & table["depth"].between(*depth)]
    span = table["x"].max() - table["x"].min()
    if len(rest) < _MANY or np.ptp(rest["x"]) < span / 4:
        return None
    logs = np.log(np.abs(rest[dates].to_numpy()))
    # The median forgets another leak elsewhere on the line.
    return np.median(logs - logs[:, :1], axis=0)


def _learn_limit(known: NDArray) -> float:
    """Return what a normal date can reach, as a logarithm."""
    count = len(known)
    wide = stats.t.ppf((1 + _CHANCE) / 2, count - 1)
    size = wide * known.std(ddof=1) * np.sqrt(1 + 1 / count)
    return float(max(size, np.log1p(_SMALL)))


def _last_in_a_row(out: NDArray, repeat: int, start: int) -> NDArray:
    """Mark the dates that end a series long enough."""
    count, marks = 0, np.zeros(len(out), dtype=bool)
    for i in range(start, len(out)):
        count = count + 1 if out[i] else 0
        marks[i] = count >= repeat
    return marks


def _find_alarms(tables: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for table in tables:
        on = (table["state"] == "alarm").to_numpy()
        starts = np.flatnonzero(on & ~np.roll(on, 1))
        for start in starts:
            calm = np.flatnonzero(~on[start:])
            end = start + calm[0] if len(calm) else len(on)
            part = table.iloc[start:end]
            worst = part["difference"].abs().idxmax()
            rows.append(
                (
                    table["zone"].iloc[0],
                    part["date"].iloc[0],
                    part["date"].iloc[-1],
                    part.loc[worst, "difference"],
                )
            )
    return pd.DataFrame(
        rows, columns=["zone", "from", "to", "largest"]
    )
