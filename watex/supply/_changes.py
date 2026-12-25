from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import Interval, StrOptions, whole_from
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..hydrology._trend import quarter_of, seasonal_trend
from ..io._table import read_table
from ..utils.validation import check_option, find_columns
from ._table import join_names

if TYPE_CHECKING:
    from matplotlib.axes import Axes

UNITS = {"flow": "% each year", "static_level": "m each year"}
UNKNOWN = "not enough data"
HIRSCH = Reference(
    authors=("Hirsch, R. M.", "Slack, J. R.", "Smith, R. A."),
    year=1982,
    title=(
        "Techniques of trend analysis for monthly water quality data"
    ),
    journal="Water Resources Research",
    volume="18",
    pages="107-121",
    doi="10.1029/WR018i001p00107",
)
_NORMAL = 1.6448536  # 95 percent of the normal law


@register(
    "supply.trend",
    summary="Change of the flow or of the water level with the years",
    reference=HIRSCH,
    status="experimental",
    assumptions=(
        "The change of the past goes on. The measurements were made "
        "in the same way each time."
    ),
)
@with_docs(SHARED_DOCS)
class WaterTrend(BaseSurveyModel):
    """Find if the flow or the water level of boreholes changes.

    :class:`~watex.SupplyForecast` asks for the loss of flow each
    year. WATex measures it from repeated visits, and says when the
    data can not tell.

    Parameters
    ----------
    value : {"flow", "static_level"}, default="flow"
        What was measured again: the flow (m3/h), or the depth of the
        water at rest (m).
    min_visits : int, default=4
        Fewer visits than this give no change.
    min_years : float, default=2
        Shorter times than this give no change, because a season looks
        like one.
    %(verbose)s

    Attributes
    ----------
    site_ : ndarray of str
        Name of each borehole.
    change_ : ndarray
        Change each year: percent for a flow, metres for a level. A
        level that grows is a water that goes down.
    trend_ : ndarray of str
        ``"falls"``, ``"rises"``, ``"no clear change"`` or ``"not
        enough data"``. For a level, it is the water that falls.
    changes_ : DataFrame
        For each borehole: number of visits, years, the change with
        its 90 percent interval and the way it was found.
    sites_ : DataFrame
        ``site``, and ``decline`` with ``decline_error`` for
        :class:`~watex.SupplyForecast`, from a flow.
    data_ : DataFrame
        The measurements, in the order of the dates.
    fit_log_ : list of str
        What WATex decided, and what is missing.

    Notes
    -----
    With enough visits, only values of the same season are compared
    (Hirsch et al., 1982). With fewer, WATex takes the middle of all
    the slopes between two visits (Theil and Sen), and one wrong
    value changes little. Then the visits must be in the same season
    each year: the log says when they are not.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> visits = pd.DataFrame(
    ...     {
    ...         "site": ["F1"] * 5,
    ...         "date": [f"{y}-02-10" for y in range(2021, 2026)],
    ...         "flow": [6.0, 5.8, 5.5, 5.4, 5.1],
    ...     }
    ... )
    >>> trend = wx.WaterTrend().fit(visits)
    >>> trend.trend_.tolist()
    ['falls']
    >>> round(float(trend.change_[0]), 1)
    -3.8
    """

    _kind = "Change with the years"
    _results = {"site": "", "trend": "", "change": "each year"}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "value": [StrOptions(list(UNITS))],
        "min_visits": [whole_from(4)],
        "min_years": [Interval(Real, 1, None, closed="left")],
    }

    def __init__(
        self,
        *,
        value: str = "flow",
        min_visits: int = 4,
        min_years: float = 2.0,
        verbose: int | bool | None = None,
    ) -> None:
        self.value = value
        self.min_visits = min_visits
        self.min_years = min_years
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> WaterTrend:
        """Find the change of each borehole.

        Parameters
        ----------
        %(data_survey)s
            One row for each visit: ``site``, ``date``, with the year
            first, and ``flow`` or ``static_level``.
        %(columns)s
        %(sheet)s

        Returns
        -------
        WaterTrend
            The fitted object.
        """
        frame, log = self._read(data, columns, sheet)
        self.data_ = frame
        self._lines: dict[str, tuple[float, ...]] = {}
        rows, mixed = [], []
        for site, part in frame.groupby("site", sort=False):
            found = self._find(part)
            if found.pop("mixed"):
                mixed.append(site)
            rows.append({"site": site, **found})
        table = pd.DataFrame(rows)
        self.changes_ = table
        self.site_ = table["site"].to_numpy(dtype=object)
        self.change_ = table["change"].to_numpy(dtype=float)
        self.trend_ = table["trend"].to_numpy(dtype=object)
        self.sites_ = table[["site"]].copy()
        if self.value == "flow":
            # A loss is positive, and a borehole does not improve.
            self.sites_["decline"] = np.maximum(-self.change_, 0.0)
            self.sites_["decline_error"] = (
                (table["high"] - table["low"]) / (2 * _NORMAL)
            ).to_numpy()
        short = table["trend"] == UNKNOWN
        if short.any():
            log.append(
                f"{int(short.sum())} borehole(s) have fewer than "
                f"{self.min_visits} visits or less than "
                f"{self.min_years:g} years: "
                f"{join_names(list(self.site_[short]))}. This does "
                "not mean that nothing changes."
            )
        if mixed:
            log.append(
                "The visits are in different seasons for "
                f"{join_names(mixed)}, and too few to separate the "
                "seasons. The change can come from them."
            )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return the change of each borehole."""
        self._check_fitted()
        return self.changes_.copy()

    @with_docs(SHARED_DOCS)
    def years_to_depth(
        self, depths: Mapping[str, float]
    ) -> pd.DataFrame:
        """Return when the water at rest reaches a depth.

        Parameters
        ----------
        depths : dict
            For each borehole, the depth (m), such as that of the pump
            less the drawdown when it works.

        Returns
        -------
        DataFrame
            ``level`` now, ``years`` from the last visit, with
            ``soonest`` and ``latest`` for the 90 percent interval.
            Infinite if the water does not go down.
        """
        self._check_fitted()
        if self.value != "static_level":
            raise SurveyError(
                "This needs the water levels: "
                "WaterTrend(value='static_level')."
            )
        table = self.changes_.set_index("site")
        rows = []
        for site, depth in depths.items():
            check_option(site, list(self.site_), "depths")
            row = table.loc[site]
            left = depth - row["last"]
            years = [
                np.nan
                if np.isnan(slope)
                else 0.0
                if left <= 0
                else left / slope
                if slope > 0
                else np.inf
                for slope in (row["change"], row["high"], row["low"])
            ]
            rows.append([site, depth, row["last"], *years])
        names = ["depth", "level", "years", "soonest", "latest"]
        return pd.DataFrame(rows, columns=["site", *names])

    def plot(
        self, site: str | None = None, *, ax: Axes | None = None
    ) -> Axes:
        """Draw the visits of one borehole with its change.

        Parameters
        ----------
        site : str, optional
            Name of the borehole. The first one by default.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_change

        self._check_fitted()
        name = self.site_[0] if site is None else site
        check_option(name, list(self.site_), "site")
        return plot_change(self, name, ax)

    def _read(
        self,
        data: SurveyLike,
        columns: Mapping[str, str] | None,
        sheet: str | int | None,
    ) -> tuple[pd.DataFrame, list[str]]:
        table, log = read_table(data, sheet=sheet)
        found, said = find_columns(
            table, ["date", self.value], ["site"], columns=columns
        )
        log += said
        out = pd.DataFrame(
            {
                "site": table[found["site"]].astype(str)
                if "site" in found
                else "borehole",
                "date": pd.to_datetime(
                    table[found["date"]].astype("string"),
                    utc=True,
                    format="ISO8601",
                    errors="coerce",
                ),
                "value": pd.to_numeric(
                    table[found[self.value]], errors="coerce"
                ),
            }
        )
        unclear = out["date"].isna() & table[found["date"]].notna()
        if unclear.any():
            raise SurveyError(
                "The dates must have the year first, such as "
                "2026-12-22. The first other one is "
                f"{table[found['date']][unclear].iloc[0]!r}."
            )
        # A dry borehole has no logarithm: it is a failure.
        bad = (
            out["value"] <= 0
            if self.value == "flow"
            else out["value"] < -20
        )
        if bad.any():
            log.append(
                f"{int(bad.sum())} visit(s) with a flow of zero were "
                "left out: a failure is not a slow change."
                if self.value == "flow"
                else f"{int(bad.sum())} impossible level(s) were left "
                "out."
            )
        keep = ~bad & out.notna().all(axis=1)
        lost = int((~keep & ~bad).sum())
        if lost:
            log.append(
                f"{lost} visit(s) without a date or a value were left "
                "out."
            )
        out = out[keep]
        if out.empty:
            raise SurveyError("No visit has a date and a value.")
        out = out.sort_values("date", kind="stable")
        first = {s: i for i, s in enumerate(out["site"].unique())}
        order = np.argsort(out["site"].map(first), kind="stable")
        return out.iloc[order].reset_index(drop=True), log

    def _find(self, part: pd.DataFrame) -> dict[str, Any]:
        time = _to_years(part["date"])
        values = part["value"].to_numpy(dtype=float)
        length = float(np.ptp(time))
        out = {
            "visits": len(part),
            "years": length,
            "change": np.nan,
            "low": np.nan,
            "high": np.nan,
            "last": np.nan,
            "trend": UNKNOWN,
            "method": "",
            "mixed": False,
        }
        if (
            len(np.unique(time)) < self.min_visits
            or length < self.min_years - 0.05
        ):
            return out
        flow = self.value == "flow"
        y = np.log(values) if flow else values
        found = seasonal_trend(time, y, quarter_of(part["date"]))
        if found is not None:
            slopes = np.array([found.slope, found.low, found.high])
            out["method"] = "same seasons"
        else:
            slopes = _all_slopes(time, y)
            out["method"] = "all the visits"
            dates = part["date"].dt
            day = 2 * np.pi * (dates.month + dates.day / 31) / 12
            together = np.hypot(np.cos(day).mean(), np.sin(day).mean())
            out["mixed"] = bool(together < 0.85)
        middle = float(np.median(y - slopes[0] * time))
        last = middle + slopes[0] * time.max()
        out["last"] = float(np.exp(last)) if flow else last
        self._lines[part["site"].iloc[0]] = (middle, *slopes)
        if flow:
            slopes = 100 * np.expm1(slopes)
        out["change"], out["low"], out["high"] = map(float, slopes)
        down, up = ("falls", "rises") if flow else ("rises", "falls")
        out["trend"] = (
            up
            if out["low"] > 0
            else down
            if out["high"] < 0
            else "no clear change"
        )
        return out


def _to_years(dates: pd.Series) -> NDArray:
    start = pd.Timestamp("2000-01-01", tz="UTC")
    days = (dates - start).dt.total_seconds() / 86400
    return (days / 365.25).to_numpy(dtype=float)


def _all_slopes(time: NDArray, y: NDArray) -> NDArray:
    """Return the middle slope with its 90 percent interval."""
    from scipy.stats import theilslopes

    slope, _, low, high = theilslopes(y, time, alpha=0.9)
    return np.array([slope, low, high])
