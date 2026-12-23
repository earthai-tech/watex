from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import NUMBER, SEED, whole_from
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import check_option
from ._table import join_names, read_villages

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Usual error of each value: a part of it, or points of percent for
# the two trends. They are starting values, to replace by yours.
ERRORS = {
    "population": 0.10,
    "litres": 0.15,
    "flow": 0.20,
    "growth": 0.5,
    "decline": 1.0,
}
_TRENDS = ("growth", "decline")
# Chance of a deficit where a site is watched, then where a deficit is
# expected.
_WATCH, _LIKELY = 0.2, 0.5
UNKNOWN = "not enough data"
RISKS = (
    "deficit now",
    "deficit expected",
    "watch",
    "enough",
    UNKNOWN,
)
_LIMITS = {
    "population": (0, np.inf),
    "flow": (0, np.inf),
    "litres": (0, np.inf),
    "growth": (-20, 20),
    "decline": (0, 50),
    "hours": (0, 24),
    "dry_season": (0, 1),
    "outage_days": (0, 365),
}
# Zero makes no sense for these.
_ABOVE_ZERO = ("population", "litres", "hours")


@register(
    "supply.forecast",
    summary="Water needs against capacity for the next years",
    status="experimental",
    assumptions=(
        "Steady growth of the population and steady loss of flow. "
        "One group of water points for each village."
    ),
)
@with_docs(SHARED_DOCS)
class SupplyForecast(BaseSurveyModel):
    """Compare the water that villages need with what they can pump.

    A borehole that is enough today can be too small in five years.
    WATex follows the needs and the capacity of each village, with
    their uncertainty, and gives the chance of a deficit each year.

    Parameters
    ----------
    horizons : sequence of float, default=(1, 3, 5)
        Years from now.
    litres : float, default=20
        Water that one person needs each day.
    growth : float, optional
        Growth of the population, in percent each year. Needed if the
        table has no such column.
    decline : float, default=0
        Loss of flow of the water points, in percent each year.
    hours : float, default=8
        Time that the pumps work each day.
    errors : dict, optional
        Usual error of ``population``, ``litres`` and ``flow``, as a
        part of the value, and of ``growth`` and ``decline``, in
        points of percent. The names that you leave out keep their
        starting value: 0.10, 0.15, 0.20, 0.5 and 1.
    n_draws : int, default=4000
        Possible futures that are calculated.
    random_state : int, default=0
        The same number gives the same futures.
    %(verbose)s

    Attributes
    ----------
    site_ : ndarray of str
        Name of each village.
    risk_ : ndarray of str
        ``"deficit now"``, ``"deficit expected"`` when its chance
        reaches 50 percent before the last horizon, ``"watch"`` from
        20 percent, ``"enough"``, or ``"not enough data"``.
    deficit_chance_ : ndarray
        Chance of a deficit at the last horizon, from 0 to 1.
    years_left_ : ndarray
        Years before the needs pass the capacity: 0 if they already
        do, infinite if they never do with these trends.
    extra_flow_ : ndarray
        Flow to add at the last horizon to have a deficit in only 20
        percent of the futures (m3/h).
    forecast_ : DataFrame
        For each village and year, now included: need and capacity
        (m3/day), their ratio ``coverage`` with its 90 percent
        interval, and the chance of a deficit.
    data_ : DataFrame
        The table, with the values that WATex used.
    fit_log_ : list of str
        What WATex decided, and what is missing.

    Notes
    -----
    20 litres a day is the basic access of the World Health
    Organization (2020). Your country can have another value. The flow
    to give is the one that the borehole keeps for years, such as the
    result of :meth:`watex.PumpingTest.long_term_yield`, not the one
    of a short test.

    The result is a scenario, not a date: recharge, new water points
    and failures are not simulated.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> villages = pd.DataFrame(
    ...     {
    ...         "site": ["A", "B", "C"],
    ...         "population": [800, 2000, 2600],
    ...         "flow": [6.0, 5.8, 4.0],
    ...     }
    ... )
    >>> supply = wx.SupplyForecast(growth=3).fit(villages)
    >>> supply.risk_.tolist()
    ['enough', 'deficit expected', 'deficit now']
    """

    _kind = "Water supply"
    _results = {
        "site": "",
        "risk": "",
        "deficit_chance": "",
        "years_left": "years",
        "extra_flow": "m3/h",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "horizons": "no_validation",
        "litres": NUMBER,
        "growth": [*NUMBER, None],
        "decline": NUMBER,
        "hours": NUMBER,
        "errors": [Mapping, None],
        "n_draws": [whole_from(100)],
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        horizons: Sequence[float] = (1, 3, 5),
        litres: float = 20.0,
        growth: float | None = None,
        decline: float = 0.0,
        hours: float = 8.0,
        errors: Mapping[str, float] | None = None,
        n_draws: int = 4000,
        random_state: Any = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.horizons = horizons
        self.litres = litres
        self.growth = growth
        self.decline = decline
        self.hours = hours
        self.errors = errors
        self.n_draws = n_draws
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SupplyForecast:
        """Calculate the needs, the capacity and the risk.

        Parameters
        ----------
        %(data_survey)s
            One row for each village: ``population`` and ``flow``, the
            total of its water points that work (m3/h). It can also
            have ``growth``, ``decline``, ``litres`` and ``hours``,
            which replace the options of the same name;
            ``dry_season``, the part of the flow that stays in the dry
            season (0 to 1); and ``outage_days``, days without water
            each year.
        %(columns)s
        %(sheet)s

        Returns
        -------
        SupplyForecast
            The fitted object.
        """
        years = _check_years(self.horizons)
        errors = self._check_errors()
        frame, log = read_villages(
            data, tuple(_LIMITS), columns=columns, sheet=sheet
        )
        for name in ("population", "flow"):
            if name not in frame:
                raise SurveyError(
                    f"The table needs the column {name!r}. Name it "
                    f"with columns={{'your column': {name!r}}}."
                )
        self._complete(frame, log)
        known = frame[["population", "flow"]].notna().all(axis=1)
        if not known.any():
            raise SurveyError(
                "No village has both its population and its flow."
            )

        self.data_ = frame
        self.site_ = frame["site"].to_numpy(dtype=object)
        self._known = known.to_numpy()
        self._draw(frame, errors)
        self.forecast_ = self.predict(years)
        last = float(max(years))
        table = self.forecast_.pivot(
            index="site", columns="year", values="deficit_chance"
        ).loc[self.site_]
        self.deficit_chance_ = table[last].to_numpy()
        self.risk_ = self._classes(
            table[0.0].to_numpy(), table.max(axis=1).to_numpy()
        )
        self._find_crossing()
        self.extra_flow_ = self._missing_flow(last)
        if (~self._known).any():
            log.append(
                f"{int((~self._known).sum())} village(s) have no "
                "population or no flow, so their risk is not known: "
                f"{join_names(list(self.site_[~self._known]))}. This "
                "does not mean that they have enough water."
            )
        log.append(
            "Recharge, new water points and long failures are not "
            "simulated. Read the result as a scenario."
        )
        return self._finish(log)

    def predict(self, years: Sequence[float]) -> pd.DataFrame:
        """Return the needs and the capacity for other years.

        Parameters
        ----------
        years : sequence of float
            Years from now. Year 0 is always added.

        Returns
        -------
        DataFrame
            In the form of ``forecast_``.
        """
        if not hasattr(self, "_draws"):
            self._check_fitted()
        rows = []
        for year in sorted({0.0, *_check_years(years)}):
            need, capacity = self._at(year)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = capacity / need
            low, middle, high = np.quantile(
                ratio, [0.05, 0.5, 0.95], axis=0
            )
            chance = np.where(
                self._known, (ratio < 1).mean(axis=0), np.nan
            )
            rows.append(
                pd.DataFrame(
                    {
                        "site": self.site_,
                        "year": year,
                        "need": np.median(need, axis=0),
                        "capacity": np.median(capacity, axis=0),
                        "coverage": middle,
                        "low": low,
                        "high": high,
                        "deficit_chance": chance,
                    }
                )
            )
        table = pd.concat(rows, ignore_index=True)
        place = {site: i for i, site in enumerate(self.site_)}
        order = np.lexsort((table["year"], table["site"].map(place)))
        return table.iloc[order].reset_index(drop=True)

    def to_frame(self) -> pd.DataFrame:
        """Return one row for each village, to join with other data."""
        self._check_fitted()
        return pd.DataFrame(
            {n: getattr(self, f"{n}_") for n in self._results}
            | {
                "years_low": self._years[0],
                "years_high": self._years[1],
            }
        )

    def plot(
        self,
        view: str = "risk",
        *,
        site: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the chance of a deficit, or the future of one village.

        Parameters
        ----------
        view : {"risk", "site"}, default="risk"
            ``"risk"`` shows all the villages, year after year.
            ``"site"`` shows the needs and the capacity of one.
        site : str, optional
            Village of the second view. The first one by default.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_risk, plot_site

        self._check_fitted()
        check_option(view, ("risk", "site"), "view")
        if view == "risk":
            return plot_risk(self, ax)
        name = self.site_[self._known][0] if site is None else site
        check_option(name, list(self.site_), "site")
        if not self._known[list(self.site_).index(name)]:
            raise ValidationError(
                f"{name!r} has no population or no flow, so there is "
                "nothing to draw."
            )
        return plot_site(self, name, ax)

    def _check_errors(self) -> dict[str, float]:
        given = dict(self.errors or {})
        for name, value in given.items():
            check_option(name, ERRORS, "errors")
            if not 0 <= value < np.inf:
                raise ValidationError(
                    f"The error of {name!r} must be zero or more, "
                    f"got {value!r}."
                )
        return {**ERRORS, **given}

    def _complete(self, frame: pd.DataFrame, log: list[str]) -> None:
        """Fill what the table does not say with the options."""
        given = {
            "growth": self.growth,
            "decline": self.decline,
            "litres": self.litres,
            "hours": self.hours,
            "dry_season": 1.0,
            "outage_days": 0.0,
        }
        for name, value in given.items():
            absent = (
                frame[name].isna()
                if name in frame
                else pd.Series(True, index=frame.index)
            )
            if not absent.any():
                continue
            if value is None:
                raise SurveyError(
                    "The growth of the population is not known for "
                    f"{int(absent.sum())} village(s). Add a column "
                    "`growth`, or give the option, such as growth=2.5 "
                    "for 2.5 percent each year."
                )
            if name in frame:
                log.append(
                    f"`{name}` is {value:g} for the {absent.sum()} "
                    "village(s) where it was empty."
                )
                frame[name] = frame[name].fillna(value)
            else:
                frame[name] = float(value)
        for name, (low, high) in _LIMITS.items():
            values = frame[name]
            bad = (values < low) | (values > high)
            if name in _ABOVE_ZERO:
                bad |= values == 0
            if bad.any():
                raise SurveyError(
                    f"`{name}` is {values[bad].iloc[0]:g} for "
                    f"{frame['site'][bad].iloc[0]!r}. It must be "
                    + (
                        "more than 0."
                        if high == np.inf and name in _ABOVE_ZERO
                        else "0 or more."
                        if high == np.inf
                        else f"between {low:g} and {high:g}."
                    )
                )

    def _draw(
        self, frame: pd.DataFrame, errors: dict[str, float]
    ) -> None:
        """Draw the values of each possible future."""
        random = check_random_state(self.random_state)
        shape = (self.n_draws, len(frame))
        draws = {}
        for name in ERRORS:
            values = frame[name].to_numpy()
            noise = errors[name] * random.normal(size=shape)
            if name in _TRENDS:
                draws[name] = values + noise
            else:
                draws[name] = values * np.exp(noise)
        # The flow of an old borehole does not grow by itself.
        draws["decline"] = np.clip(draws["decline"], 0, 95)
        # Part of the hourly flow that people get in a day.
        self._use = (
            frame["hours"]
            * frame["dry_season"]
            * (1 - frame["outage_days"] / 365)
        ).to_numpy()
        self._draws = draws

    def _at(self, year: float) -> tuple[NDArray, NDArray]:
        """Need and capacity in each future (m3/day)."""
        d = self._draws
        need = d["population"] * d["litres"] / 1000
        need = need * (1 + d["growth"] / 100) ** year
        capacity = d["flow"] * self._use
        return need, capacity * (1 - d["decline"] / 100) ** year

    def _classes(self, now: NDArray, worst: NDArray) -> NDArray:
        return np.select(
            [
                ~self._known,
                now >= _LIKELY,
                worst >= _LIKELY,
                worst >= _WATCH,
            ],
            [RISKS[4], RISKS[0], RISKS[1], RISKS[2]],
            default=RISKS[3],
        ).astype(object)

    def _find_crossing(self) -> None:
        """Find when the needs pass the capacity in each future."""
        need, capacity = self._at(0)
        change = np.log1p(self._draws["growth"] / 100) - np.log1p(
            -self._draws["decline"] / 100
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            years = np.log(capacity / need) / change
        years = np.where(change > 0, years, np.inf)
        years = np.where(capacity < need, 0.0, years)
        years[:, ~self._known] = np.nan
        # No mean between two futures: one of them can be infinite.
        low, middle, high = np.quantile(
            years, [0.05, 0.5, 0.95], axis=0, method="lower"
        )
        self.years_left_ = middle
        self._years = low, high

    def _missing_flow(self, year: float) -> NDArray:
        need, capacity = self._at(year)
        with np.errstate(divide="ignore", invalid="ignore"):
            extra = (need - capacity) / self._use
        found = np.quantile(extra, 1 - _WATCH, axis=0)
        return np.maximum(found, 0)


def _check_years(years: Sequence[float]) -> list[float]:
    out = np.atleast_1d(np.asarray(years, dtype=float))
    if (
        out.ndim != 1
        or not out.size
        or not ((out >= 0) & (out <= 50)).all()
        or out.max() == 0
    ):
        raise ValidationError(
            "The years must be between 0 and 50, with at least one "
            f"above 0, got {years!r}."
        )
    return [float(y) for y in out]
