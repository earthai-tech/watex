from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import DURATION
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..hydrology._series import travel_time
from ..io import read_station
from ..io._station import fill_slots
from ..utils.validation import check_option
from ._watch import KINDS, WaterWatch

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Under this correlation, the two stations do not see the same water.
_LINK = 0.3


@register(
    "iot.station_network",
    summary="Time between stations, and where a pollution came in",
    status="experimental",
    assumptions=(
        "The stations follow each other on the same river, and the "
        "time between them does not change much."
    ),
)
@with_docs(SHARED_DOCS)
class StationNetwork(BaseSurveyModel):
    """Find the reach of a river where a pollution came in.

    The same water passes each station, some hours later. Once these
    hours are known, the alerts of all the stations can be joined: the
    pollution came in just above the first station that saw it.

    Parameters
    ----------
    order : sequence of str
        Names of the stations, from upstream to downstream.
    quantity : str, default="turbidity"
        What is compared between the stations.
    most : str, default="2D"
        Longest time between two stations.
    hours : sequence of float, optional
        Time between each station and the next one, if you know it. By
        default, WATex finds it in the records.
    %(verbose)s

    Attributes
    ----------
    reaches_ : DataFrame
        One row for each reach: ``from``, ``to``, ``hours`` and
        ``link``, the correlation of the two stations at this time.
    hours_ : float
        Time of the water from the first to the last station.
    data_ : dict
        The records of each station.

    See Also
    --------
    watex.TurbidityForecast : Use a station upstream to see a flood.

    Notes
    -----
    WATex compares the changes inside a day, because the slow ones are
    the same everywhere. The times change with the flow: they are
    shorter in a flood.

    Examples
    --------
    >>> import watex as wx
    >>> river = wx.simulate_station(60, sites=3)
    >>> network = wx.StationNetwork(["S1", "S2", "S3"])
    >>> network = network.fit(river.records)
    >>> network.reaches_["hours"].tolist()
    [3.0, 3.0]
    """

    _kind = "Network of stations"
    _reader = staticmethod(read_station)
    _results = {"hours": "h"}
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "order": ["array-like"],
        "quantity": [str],
        "most": DURATION,
        "hours": ["array-like", None],
    }

    def __init__(
        self,
        order: Sequence[str],
        *,
        quantity: str = "turbidity",
        most: str = "2D",
        hours: Sequence[float] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.order = order
        self.quantity = quantity
        self.most = most
        self.hours = hours
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> StationNetwork:
        """Find the time of the water between the stations.

        Parameters
        ----------
        %(data_survey)s
            The records of all the stations, with a column ``site``.
        %(columns)s
        %(sheet)s

        Returns
        -------
        StationNetwork
            The fitted object.
        """
        frame = read_station(data, columns=columns, sheet=sheet)
        log = list(frame.attrs["log"])
        order = [str(s) for s in self.order]
        if len(order) < 2 or len(set(order)) < len(order):
            raise ValidationError(
                "`order` needs two different stations or more."
            )
        known = (
            frame["site"].unique().tolist() if "site" in frame else []
        )
        for name in order:
            check_option(name, known, "order")
        check_option(
            self.quantity,
            [c for c in frame if c not in ("date", "site")],
            "quantity",
        )
        step = max(frame.attrs["every"][s] for s in order)
        self.data_ = {
            s: fill_slots(
                frame[frame["site"] == s].reset_index(drop=True), step
            )
            for s in order
        }
        given = self._read_hours(len(order) - 1)
        rows = []
        for k, (up, down) in enumerate(
            zip(order, order[1:], strict=False)
        ):
            shift, link = self._compare(up, down, step)
            hours = shift * step / pd.Timedelta("1h")
            if given is not None:
                hours = given[k]
            elif link < _LINK or shift < 0:
                log.append(
                    f"The stations {up!r} and {down!r} do not show "
                    "the same changes, so the time between them is "
                    "not known. Give `hours`."
                )
                hours = np.nan
            rows.append(
                {"from": up, "to": down, "hours": hours, "link": link}
            )
        self.reaches_ = pd.DataFrame(rows)
        self.hours_ = float(self.reaches_["hours"].sum(skipna=False))
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``reaches_``.

        Returns
        -------
        DataFrame
            One row for each reach.
        """
        self._check_fitted()
        return self.reaches_.copy()

    def locate(
        self,
        watches: Mapping[str, WaterWatch] | None = None,
        *,
        within: str = "3h",
        visits: pd.DataFrame | None = None,
        **options: Any,
    ) -> pd.DataFrame:
        """Say in which reach each pollution came in.

        Parameters
        ----------
        watches : dict, optional
            A fitted :class:`WaterWatch` for each station. By
            default, WATex makes them.
        within : str, default="3h"
            Two alerts are the same pollution if, without the time of
            the water, they start closer than this.
        visits : DataFrame, optional
            Dates of the cleanings, with ``date`` and ``site``, for
            the watches that WATex makes.
        **options
            Options of the :class:`WaterWatch` that WATex makes.

        Returns
        -------
        DataFrame
            One row for each pollution: ``start`` at the first
            station that saw it, ``reach``, the ``seen_by`` stations,
            the ``state``, the ``quantity`` and its ``value``.

        Notes
        -----
        A station without a good value at that time cannot say that
        the water was clean. It is then named in ``silent``.
        """
        self._check_fitted()
        order = [str(s) for s in self.order]
        if np.isnan(self.hours_):
            raise ValidationError(
                "The time between two stations is not known. Give "
                "`hours`."
            )
        if watches is None:
            watches = {
                s: WaterWatch(**options).fit(
                    self.data_[s], visits=_of_site(visits, s)
                )
                for s in order
            }
        absent = [s for s in order if s not in watches]
        if absent:
            raise SurveyError(
                f"No watch was given for {', '.join(absent)}."
            )
        late = np.r_[0.0, np.cumsum(self.reaches_["hours"])]
        late = dict(zip(order, late, strict=True))
        parts = []
        for name in order:
            table = watches[name].alerts_
            table = table[table["state"] != "grey"].copy()
            table["site"] = name
            table["source"] = table["start"] - pd.to_timedelta(
                late[name], unit="h"
            )
            parts.append(table)
        table = pd.concat(parts, ignore_index=True)
        table = table.sort_values("source").reset_index(drop=True)
        group = (
            table["source"].diff() > pd.Timedelta(within)
        ).cumsum()
        rows = [
            self._place(part, order, late, watches)
            for _, part in table.groupby(group)
        ]
        names = ["start", "reach", "seen_by", "silent"]
        return pd.DataFrame(
            rows, columns=[*names, "state", "quantity", "value"]
        )

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the stations, each one moved by the time of the water.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_network

        self._check_fitted()
        return plot_network(self, ax)

    def _read_hours(self, number: int) -> NDArray | None:
        if self.hours is None:
            return None
        hours = np.asarray(self.hours, dtype=float)
        good = hours.shape == (number,) and (hours >= 0).all()
        if not good:
            raise ValidationError(
                f"`hours` needs {number} time(s), 0 or more, one for "
                "each reach."
            )
        return hours

    def _compare(
        self, up: str, down: str, step: pd.Timedelta
    ) -> tuple[int, float]:
        both = pd.merge_asof(
            self.data_[down][["date", self.quantity]],
            self.data_[up][["date", self.quantity]],
            on="date",
            direction="nearest",
            tolerance=step / 2,
        )
        day = max(3, int(pd.Timedelta("1D") / step))
        kind = KINDS.get(self.quantity)
        series = []
        for name in list(both)[1:]:
            values = both[name].astype(float)
            if kind is None or kind.relative:
                values = np.log(values.clip(lower=1e-6))
            slow = values.rolling(
                day, center=True, min_periods=day // 3
            ).median()
            series.append((values - slow).to_numpy())
        most = int(pd.Timedelta(self.most) / step)
        return travel_time(series[0], series[1], most, 1)

    def _place(
        self,
        part: pd.DataFrame,
        order: list[str],
        late: Mapping[str, float],
        watches: Mapping[str, WaterWatch],
    ) -> dict[str, Any]:
        """Find the first station that saw it, and who could not."""
        seen = [s for s in order if (part["site"] == s).any()]
        first = order.index(seen[0])
        source = part["source"].iloc[0]
        silent = []
        for name in order:
            if name in seen:
                continue
            when = source + pd.to_timedelta(late[name], unit="h")
            states = watches[name].states_
            near = (states["date"] - when).abs() <= pd.Timedelta("1h")
            if (
                states["state"][near] == "grey"
            ).any() or not near.any():
                silent.append(name)
        above = [s for s in order[:first] if s not in silent]
        reach = (
            f"{above[-1]} to {seen[0]}"
            if above
            else f"above {seen[0]}"
        )
        mine = part[part["site"] == seen[0]].iloc[0]
        worst = (part["state"] == "red").any()
        return {
            "start": mine["start"],
            "reach": reach,
            "seen_by": ", ".join(seen),
            "silent": ", ".join(silent),
            "state": "red" if worst else "orange",
            "quantity": mine["quantity"],
            "value": mine["value"],
        }


def _of_site(
    visits: pd.DataFrame | None, site: str
) -> pd.DataFrame | None:
    if visits is None or "site" not in visits:
        return visits
    return visits[visits["site"].astype(str) == site]
