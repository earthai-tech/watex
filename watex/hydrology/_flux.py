from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.progress import current_tracker
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import DURATION, SEED, SHARE, whole_from
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_river
from ..utils.validation import check_option
from ._gaps import MEASURED, SOURCES, GapFiller, to_time
from ._power import TAILS
from ._series import as_river, usual_step

if TYPE_CHECKING:
    pass

PERIODS = ("year", "month", "day", "month of the year")
_DAY = 86400.0


@register(
    "river.flux",
    summary="Flux of suspended matter of a river, and its totals",
    status="experimental",
    assumptions=(
        "The suspended matter is the same in the whole section of "
        "the river, as for fine particles."
    ),
    reference=Reference(
        authors=(
            "Phillips, J. M.",
            "Webb, B. W.",
            "Walling, D. E.",
            "Leeks, G. J. L.",
        ),
        year=1999,
        title=(
            "Estimating the suspended sediment loads of rivers in the "
            "LOIS study area using infrequent samples"
        ),
        journal="Hydrological Processes",
        volume="13",
        pages="1035-1050",
        doi=(
            "10.1002/(SICI)1099-1085(199905)13:7<1035::AID-HYP788>"
            "3.0.CO;2-K"
        ),
    ),
)
@with_docs(SHARED_DOCS)
class SedimentFlux(BaseSurveyModel):
    """Calculate the suspended matter that a river carries.

    The flux is the flow times the concentration. WATex adds it over
    each year and month, and says which part was measured and how
    sure the total is.

    Parameters
    ----------
    year_start : int, default=1
        Month when the year starts: 1 for January, 9 for September,
        10 for October.
    flow_error : float, default=0.05
        Usual error of the flow, as a part of it.
    concentration_error : float, default=0.10
        Usual error of the measured concentration, as a part of it.
    max_step : str, optional
        Two values with more time between them are not joined, such
        as ``"6h"``. By default, 3 times the usual step.
    n_draws : int, default=200
        Possible series that give the intervals.
    random_state : int, default=0
        The same number gives the same intervals.
    %(verbose)s

    Attributes
    ----------
    total_ : float
        Suspended matter carried in the periods with data (t).
    total_interval_ : ndarray
        90 percent interval of the total (t).
    daily_ : float
        Mean flux in the periods with data (t/day).
    water_ : float
        Volume of water in the same periods (m3).
    concentration_ : float
        Suspended matter divided by water (mg/L).
    covered_ : float
        Part of the time with a flow and a concentration (percent).
    estimated_ : float
        Part of the total that comes from estimated values (percent).
    half_time_ : float
        Shortest part of the time that carries half of the total
        (percent). A low value means that a few floods do the work.
    series_ : DataFrame
        ``date``, ``flow`` (m3/s), ``concentration`` (mg/L), ``flux``
        (t/day), ``total``, what was carried since the start (t), and
        ``source``.
    yearly_ : DataFrame
        The result of ``by("year")``.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    The errors of the flow and of the concentration are taken as the
    same for the whole series, as those of a rating curve or of a
    sensor. They do not become smaller when the series is longer.

    A period without data is not in the total. The total of a year
    that is half covered is therefore too low: read ``covered``, and
    complete the series with :class:`~watex.GapFiller`.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> river = pd.DataFrame(
    ...     {
    ...         "date": pd.date_range("2024-01-01", periods=11),
    ...         "flow": 100.0,
    ...         "concentration": 50.0,
    ...     }
    ... )
    >>> flux = wx.SedimentFlux().fit(river)
    >>> flux.daily_, round(flux.total_)
    (432.0, 4320)
    """

    _kind = "Flux of suspended matter"
    _reader = staticmethod(read_river)
    _results = {
        "total": "t",
        "total_interval": "t",
        "daily": "t/day",
        "water": "m3",
        "concentration": "mg/L",
        "covered": "%",
        "estimated": "%",
        "half_time": "%",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "year_start": [whole_from(1, 12)],
        "flow_error": SHARE,
        "concentration_error": SHARE,
        "max_step": [*DURATION, None],
        "n_draws": [whole_from(50)],
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        year_start: int = 1,
        flow_error: float = 0.05,
        concentration_error: float = 0.10,
        max_step: str | None = None,
        n_draws: int = 200,
        random_state: Any = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.year_start = year_start
        self.flow_error = flow_error
        self.concentration_error = concentration_error
        self.max_step = max_step
        self.n_draws = n_draws
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike | GapFiller,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SedimentFlux:
        """Calculate the flux and its totals.

        Parameters
        ----------
        data : str, path-like, DataFrame or GapFiller
            Table with ``date``, ``flow`` (m3/s) and
            ``concentration`` (mg/L), as for
            :func:`~watex.read_river`. Give the fitted
            :class:`~watex.GapFiller` itself, so that the error of
            the estimated values goes into the totals.
        %(columns)s
        %(sheet)s

        Returns
        -------
        SedimentFlux
            The fitted object.
        """
        filler = data if isinstance(data, GapFiller) else None
        if filler is not None:
            filler._check_fitted()
            check_option(
                filler.target, ("flow", "concentration"), "target"
            )
            frame, log = filler.data_, []
        else:
            frame = (
                as_river(data)
                if columns is None and sheet is None
                else read_river(data, columns=columns, sheet=sheet)
            )
            log = list(frame.attrs["log"])
        for name in ("flow", "concentration"):
            if name not in frame:
                raise SurveyError(
                    f"The flux needs the column {name!r}."
                    + (
                        " TurbidityCurve gives it from the turbidity."
                        if name == "concentration"
                        and "turbidity" in frame
                        else ""
                    )
                )
        flow = frame["flow"].to_numpy()
        matter = frame["concentration"].to_numpy()
        good = np.isfinite(flow) & np.isfinite(matter)
        if good.sum() < 2:
            raise SurveyError(
                "Fewer than 2 dates have a flow and a concentration."
            )
        self._filler, self._good = filler, good
        self._flow, self._matter = flow[good], matter[good]
        source = np.full(len(frame), MEASURED, dtype=object)
        if "source" in frame and frame["source"].isin(SOURCES).all():
            source = frame["source"].to_numpy(dtype=object)
        source = source[good]
        dates = frame["date"][good].reset_index(drop=True)
        self._dates = dates
        most = to_time(self.max_step)
        if most is None:
            most = 3 * usual_step(frame["date"])
        seconds = dates.diff().dt.total_seconds().to_numpy()[1:]
        joined = seconds <= most.total_seconds()
        if not joined.any():
            raise SurveyError(
                "No two values are close enough to calculate a flux. "
                "Give a longer `max_step`, such as '2D'."
            )
        # Time that each pair of values stands for.
        self._seconds = np.where(joined, seconds, 0.0)
        tons = self._tons(self._flow, self._matter)
        guess = source != MEASURED
        self._guess = guess[1:] | guess[:-1]
        water = self._pairs(self._flow)
        whole = frame["date"].iloc[-1] - frame["date"].iloc[0]

        self.total_ = float(tons.sum())
        time = self._seconds.sum()
        self.daily_ = float(self.total_ / (time / _DAY))
        self.water_ = float(water.sum())
        self.concentration_ = (
            1e6 * self.total_ / self.water_ if self.water_ else np.nan
        )
        self.covered_ = float(100 * time / whole.total_seconds())
        self.estimated_ = (
            float(100 * tons[self._guess].sum() / self.total_)
            if self.total_
            else 0.0
        )
        self.half_time_ = self._half_time(tons)
        self.series_ = pd.DataFrame(
            {
                "date": dates,
                "flow": self._flow,
                "concentration": self._matter,
                "flux": self._flow * self._matter * _DAY / 1e6,
                "total": np.r_[0.0, np.cumsum(tons)],
                "source": source,
            }
        )
        with current_tracker().stage("intervals"):
            self._sums = {}
            self.yearly_ = self.by("year")
            self.total_interval_ = np.quantile(
                self._draw_sums(np.zeros(len(tons), dtype=int), 1)[
                    :, 0
                ],
                TAILS,
            )
        if self.covered_ < 95:
            log.append(
                f"{100 - self.covered_:.0f} percent of the time has "
                "no flow or no concentration. It is not in the total."
            )
        if self.estimated_ > 20:
            log.append(
                f"{self.estimated_:.0f} percent of the total comes "
                "from estimated values."
            )
        return self._finish(log)

    def by(self, period: str = "year") -> pd.DataFrame:
        """Return the flux of each period, with its interval.

        Parameters
        ----------
        period : {"year", "month", "day", "month of the year"}
            ``"month of the year"`` joins the same month of all the
            years, to see the seasons.

        Returns
        -------
        DataFrame
            For each period: ``load`` (t) with its 90 percent interval
            ``low`` and ``high``, ``daily``, the mean flux (t/day),
            ``water`` (m3), ``concentration``, the matter divided by
            the water (mg/L), ``covered``, the part of the time with
            data (percent), and ``estimated``, the part of the load
            that was estimated (percent).
        """
        if not hasattr(self, "_seconds"):
            self._check_fitted()
        check_option(period, PERIODS, "period")
        names, place, length = self._place(period)
        tons = self._tons(self._flow, self._matter)
        number = len(names)

        def add(values: NDArray) -> NDArray:
            return np.bincount(place, values, minlength=number)

        load, time = add(tons), add(self._seconds)
        water = add(self._pairs(self._flow))
        draws = self._draw_sums(place, number)
        low, high = np.quantile(draws, TAILS, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = pd.DataFrame(
                {
                    "load": load,
                    "low": low,
                    "high": high,
                    "daily": load / (time / _DAY),
                    "water": water,
                    "concentration": 1e6 * load / water,
                    "covered": 100 * time / length,
                    "estimated": 100 * add(tons * self._guess) / load,
                },
                index=pd.Index(names, name=period),
            )
        return out[time > 0]

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "series",
        *,
        start: str | None = None,
        end: str | None = None,
        ax: Any = None,
        **style: Any,
    ) -> Any:
        """Draw the flux, its totals, or how it is spread in time.

        Parameters
        ----------
        kind : {"series", "years", "months", "regime", "total", \
"double", "time"}
            ``"series"`` draws the flow, the concentration and the
            flux under each other. ``"years"`` and ``"months"`` draw
            the load of each period, under its water. ``"regime"``
            compares the water and the matter of each month, in
            percent of a year. ``"total"`` draws what was carried
            since the start, and ``"double"`` draws it against the
            water. ``"time"`` shows the part of the time that carries
            the matter.
        start, end : str, optional
            Dates to show, for ``"series"`` and ``"total"``.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default. For
            ``"series"``, a sequence of three.
        **style : optional
            Look of the figure, such as ``title="Jons"``,
            ``language="fr"``, ``size=(12, 6)``,
            ``colors={"matter": "navy"}``, ``legend="right"`` or
            ``frame="box"``. :func:`watex.set_plot_style` lists all of
            them, and can choose them once for all the figures.

        Returns
        -------
        matplotlib Axes, or an array of three for ``"series"``
        """
        from ..plotting._look import read_look
        from . import _plot

        self._check_fitted()
        kinds = (
            "series",
            "years",
            "months",
            "regime",
            "total",
            "double",
            "time",
        )
        check_option(kind, kinds, "kind")
        with read_look(style).drawing() as look:
            if kind == "series":
                return _plot.plot_flux(self, start, end, ax, look)
            if kind == "total":
                return _plot.plot_total(self, start, end, ax, look)
            if kind == "double":
                return _plot.plot_double(self, ax, look)
            if kind == "time":
                return _plot.plot_half_time(self, ax, look)
            if kind == "regime":
                parts = _plot.regime_of(self)
                months = self._place("month of the year")[0]
                return _plot.plot_regime(parts, months, [], ax, look)
            period = "year" if kind == "years" else "month of the year"
            return _plot.plot_loads(self, period, ax, look)

    def _pairs(self, values: NDArray) -> NDArray:
        """Add a value over the time between two dates."""
        return 0.5 * (values[1:] + values[:-1]) * self._seconds

    def _tons(self, flow: NDArray, matter: NDArray) -> NDArray:
        # m3/s times mg/L is g/s.
        return self._pairs(flow * matter) / 1e6

    def _place(
        self, period: str
    ) -> tuple[list[Any], NDArray, NDArray]:
        """Return the periods, that of each pair, and their length."""
        dates = self._dates.iloc[:-1]
        if period == "month of the year":
            place = dates.dt.month.to_numpy() - self.year_start
            place = place % 12
            order = (np.arange(12) + self.year_start - 1) % 12 + 1
            names = [
                pd.Timestamp(2024, int(m), 1).strftime("%b")
                for m in order
            ]
            months = pd.date_range(
                dates.iloc[0].to_period("M").start_time,
                self._dates.iloc[-1],
                freq="MS",
            )
            length = np.bincount(
                (months.month - self.year_start) % 12,
                months.days_in_month * _DAY,
                minlength=12,
            )
            return names, place, np.maximum(length, 1.0)
        if period == "year":
            month = (self.year_start - 2) % 12
            ends = pd.Timestamp(2024, month + 1, 1).strftime("%b")
            kind = f"Y-{ends.upper()}"
        else:
            kind = {"month": "M", "day": "D"}[period]
        periods = dates.dt.to_period(kind)
        every = pd.period_range(
            periods.iloc[0], periods.iloc[-1], freq=kind
        )
        place = every.get_indexer(periods)
        length = (every.end_time - every.start_time).total_seconds()
        names = [str(p) for p in every]
        if period == "year" and self.year_start > 1:
            names = [f"{p.year - 1}-{p.year}" for p in every]
        return names, place, np.asarray(length)

    def _draws(self) -> Iterator[tuple[NDArray, NDArray]]:
        """Give possible flows and concentrations."""
        random = check_random_state(self.random_state)
        flow_error, matter_error = (
            np.exp(error * random.standard_normal(self.n_draws))
            for error in (self.flow_error, self.concentration_error)
        )
        series = (
            self._filler.simulate(
                self.n_draws, random_state=self.random_state
            )
            if self._filler is not None
            else None
        )
        for a, b in zip(flow_error, matter_error, strict=True):
            flow, matter = self._flow, self._matter
            if series is not None:
                drawn = next(series)[self._good]
                if self._filler.target == "flow":
                    flow = drawn
                else:
                    matter = drawn
            yield a * flow, b * matter

    def _draw_sums(self, place: NDArray, number: int) -> NDArray:
        """Return the load of each period, for each draw."""
        if self._filler is None:
            # The errors only multiply the load.
            tons = self._tons(self._flow, self._matter)
            load = np.bincount(place, tons, minlength=number)
            random = check_random_state(self.random_state)
            factor = np.exp(
                self.flow_error * random.standard_normal(4000)
                + self.concentration_error
                * random.standard_normal(4000)
            )
            return factor[:, None] * load
        return np.array(
            [
                np.bincount(
                    place, self._tons(flow, matter), minlength=number
                )
                for flow, matter in self._draws()
            ]
        )

    def _half_time(self, tons: NDArray) -> float:
        share, load = self._spread(tons)
        return float(np.interp(50, load, share))

    def _spread(self, tons: NDArray) -> tuple[NDArray, NDArray]:
        """Return percent of time and of load, highest flux first."""
        used = self._seconds > 0
        time, tons = self._seconds[used], tons[used]
        order = np.argsort(-tons / time, kind="stable")
        time, tons = time[order].cumsum(), tons[order].cumsum()
        load = tons / tons[-1] if tons[-1] else time / time[-1]
        return (
            np.r_[0, 100 * time / time[-1]],
            np.r_[0, 100 * load],
        )
