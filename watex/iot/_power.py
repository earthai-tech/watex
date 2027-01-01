from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import ArrayLike, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    DURATION,
    FRACTION,
    NOT_NEGATIVE,
    POSITIVE,
)
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io._table import read_table
from ..utils.validation import check_series

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PER = ("measure", "message", "always")
_DAY = pd.Timedelta("1D")


@register(
    "iot.station_power",
    summary="Solar panel and battery that a station needs",
    status="stable",
    assumptions=(
        "Each day is the same, and the currents are those that you "
        "measured or read in the data sheets."
    ),
)
@with_docs(SHARED_DOCS)
class StationPower(BaseSurveyModel):
    """Find if a solar station has enough energy, also without sun.

    The energy of a day is the sum of what each part takes, for the
    time that it works. The panel must give it back in the worst
    month, and the battery must last for the cloudy days.

    Parameters
    ----------
    battery : float
        Energy of the full battery (Wh): its voltage times its Ah.
    panel : float
        Power of the solar panel (W), as written on it.
    every : str, default="15min"
        Time between two measurements.
    send : str, default="1h"
        Time between two messages.
    sun : float, default=4.0
        Sun of a day in the worst month, in hours of full sun, which
        is the same number as the kWh/m² of a day.
    reserve : float, default=5.0
        Days without sun that the station must survive.
    losses : float, default=0.3
        Part of the energy of the panel that is lost: heat, dust,
        charger, battery.
    usable : float, default=0.8
        Part of the battery that can be used without damage.
    %(verbose)s

    Attributes
    ----------
    daily_ : float
        Energy that the station takes in a day (Wh).
    lasts_ : float
        Days that the full battery lasts without sun.
    battery_needed_ : float
        Smallest battery for ``reserve`` days (Wh).
    panel_needed_ : float
        Smallest panel for a day of ``sun`` (W).
    enough_ : bool
        True if the battery and the panel are both large enough.
    table_ : DataFrame
        The parts, with the energy of each one in a day (``daily``,
        Wh) and its ``share`` (percent).

    Notes
    -----
    The smallest panel only replaces the energy of a day. A larger one
    fills the battery again after the clouds: ``simulate`` shows it
    with the sun of each day.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> parts = pd.DataFrame(
    ...     [
    ...         ("board asleep", 3.7, 0.5, None, "always"),
    ...         ("probes", 5.0, 120, 30, "measure"),
    ...         ("network", 3.7, 250, 40, "message"),
    ...     ],
    ...     columns=["name", "volts", "current", "seconds", "per"],
    ... )
    >>> power = wx.StationPower(battery=22, panel=6).fit(parts)
    >>> round(power.daily_, 2), power.enough_
    (0.77, True)
    """

    _kind = "Energy of a station"
    _results = {
        "daily": "Wh",
        "lasts": "days",
        "battery_needed": "Wh",
        "panel_needed": "W",
        "enough": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "battery": POSITIVE,
        "panel": NOT_NEGATIVE,
        "every": DURATION,
        "send": DURATION,
        "sun": POSITIVE,
        "reserve": POSITIVE,
        "losses": FRACTION,
        "usable": FRACTION,
    }

    def __init__(
        self,
        battery: float,
        panel: float,
        *,
        every: str = "15min",
        send: str = "1h",
        sun: float = 4.0,
        reserve: float = 5.0,
        losses: float = 0.3,
        usable: float = 0.8,
        verbose: int | bool | None = None,
    ) -> None:
        self.battery = battery
        self.panel = panel
        self.every = every
        self.send = send
        self.sun = sun
        self.reserve = reserve
        self.losses = losses
        self.usable = usable
        self.verbose = verbose

    def fit(self, parts: SurveyLike) -> StationPower:
        """Add the energy of the parts.

        Parameters
        ----------
        parts : DataFrame or path
            One row for each part: ``name``, ``volts``, ``current``
            (mA), ``seconds`` of work each time, and ``per``:
            ``"measure"``, ``"message"`` or ``"always"``.

        Returns
        -------
        StationPower
            The fitted object.
        """
        table = _read_parts(parts)
        times = {
            "measure": _DAY / pd.Timedelta(self.every),
            "message": _DAY / pd.Timedelta(self.send),
        }
        hours = [
            24.0
            if r.per == "always"
            else times[r.per] * r.seconds / 3600
            for r in table.itertuples()
        ]
        log: list[str] = []
        busy = np.array(hours) > 24
        if busy.any():
            name = table["name"][int(np.argmax(busy))]
            raise SurveyError(
                f"The part {name!r} would work more than 24 hours a "
                "day. Check its `seconds`."
            )
        table["daily"] = (
            table["volts"] * table["current"] / 1000 * hours
        )
        self.daily_ = float(table["daily"].sum())
        table["share"] = 100 * table["daily"] / self.daily_
        self.table_ = table
        kept = self.battery * self.usable
        self.lasts_ = kept / self.daily_
        self.battery_needed_ = self.daily_ * self.reserve / self.usable
        self.panel_needed_ = self.daily_ / (
            self.sun * (1 - self.losses)
        )
        self.enough_ = bool(
            self.lasts_ >= self.reserve
            and self.panel >= self.panel_needed_
        )
        if self.lasts_ < self.reserve:
            log.append(
                f"The battery lasts {self.lasts_:.1f} days without "
                f"sun, and you asked for {self.reserve:g}."
            )
        if self.panel < self.panel_needed_:
            log.append(
                f"The panel gives less than the station takes: at "
                f"least {self.panel_needed_:.1f} W are needed."
            )
        top = table.loc[table["daily"].idxmax()]
        log.append(
            f"The part {top['name']!r} takes {top['share']:.0f} % of "
            "the energy."
        )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each part.
        """
        self._check_fitted()
        return self.table_.copy()

    def simulate(
        self, sun: ArrayLike, *, start: float = 1.0
    ) -> pd.DataFrame:
        """Follow the battery, day after day.

        Parameters
        ----------
        sun : array-like
            Sun of each day, in hours of full sun (kWh/m²).
        start : float, default=1.0
            Part of the battery that is full on the first day.

        Returns
        -------
        DataFrame
            ``day``, ``sun``, ``charge``, the part of the battery
            that is full in the evening, and ``works``, False if the
            station stopped that day.
        """
        self._check_fitted()
        sun = check_series(sun, "sun")
        if (sun < 0).any() or not 0 <= start <= 1:
            raise SurveyError(
                "`sun` must be 0 or more, and `start` from 0 to 1."
            )
        empty = self.battery * (1 - self.usable)
        charge, rows = self.battery * start, []
        for day, hours in enumerate(sun, 1):
            # A night comes before the sun.
            low = charge - self.daily_
            works = low >= empty - 1e-9
            gain = self.panel * hours * (1 - self.losses)
            charge = min(max(low, empty) + gain, self.battery)
            rows.append((day, hours, charge / self.battery, works))
        return pd.DataFrame(
            rows, columns=["day", "sun", "charge", "works"]
        )

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the energy that each part takes in a day.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_power

        self._check_fitted()
        return plot_power(self, ax)


def _read_parts(parts: SurveyLike) -> pd.DataFrame:
    table, _ = read_table(parts)
    table = table.rename(columns=lambda c: str(c).strip().lower())
    names = ("name", "volts", "current", "per")
    absent = [n for n in names if n not in table]
    if absent:
        raise SurveyError(
            f"The parts have no column {', '.join(absent)}."
        )
    out = pd.DataFrame({"name": table["name"].astype(str)})
    for name in ("volts", "current", "seconds"):
        values = table.get(name, pd.Series(np.nan, index=table.index))
        out[name] = pd.to_numeric(values, errors="coerce")
    out["per"] = table["per"].astype(str).str.strip().str.lower()
    wrong = ~out["per"].isin(PER)
    if wrong.any():
        raise SurveyError(
            f"`per` is {', '.join(PER)}, got "
            f"{out['per'][wrong].iloc[0]!r}."
        )
    timed = out["per"] != "always"
    for bad, why in (
        (~(out["volts"] > 0), "needs `volts`, above 0"),
        (~(out["current"] >= 0), "needs `current`, in mA"),
        (timed & ~(out["seconds"] > 0), "needs its `seconds`"),
    ):
        if bad.any():
            name = out["name"][bad].iloc[0]
            raise SurveyError(f"The part {name!r} {why}.")
    if not (out["current"] > 0).any():
        raise SurveyError("No part takes a current.")
    return out.reset_index(drop=True)
