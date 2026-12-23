from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import SEED, whole_from
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..io import read_river
from ..utils.validation import check_option
from ._contaminants import ContaminantFlux
from ._flux import SedimentFlux
from ._gaps import GapFiller
from ._power import TAILS

BALANCED, GAIN, STORED = "balanced", "other inputs", "storage"
PERIODS = ("year", "month", "month of the year")
_DAY = 86400.0
#: Part of a day that must have data at every station.
_FULL = 0.9
_DRAWS = 1000

Flux = SedimentFlux | ContaminantFlux


@register(
    "river.flux_budget",
    summary="Budget between stations, and part of each tributary",
    status="experimental",
    assumptions=(
        "The errors of two stations are independent. The time that "
        "the water needs between the stations is short next to a "
        "month."
    ),
    reference=Reference(
        authors=(
            "Delile, H.",
            "Masson, M.",
            "Miège, C.",
            "Le Coz, J.",
            "Poulier, G.",
            "Le Bescond, C.",
            "Radakovitch, O.",
            "Coquery, M.",
        ),
        year=2020,
        title=(
            "Hydro-climatic drivers of land-based organic and "
            "inorganic particulate micropollutant fluxes: The regime "
            "of the largest river water inflow of the Mediterranean "
            "Sea"
        ),
        journal="Water Research",
        volume="185",
        pages="116067",
        doi="10.1016/j.watres.2020.116067",
    ),
)
@with_docs(SHARED_DOCS)
class FluxBudget(BaseSurveyModel):
    """Compare what enters a part of a river with what leaves it.

    The balance is the load of the outlet minus that of all the
    inputs. If it is negative, matter stayed in between, on the bed or
    behind a dam. If it is positive, something else brought matter: a
    river without a station, a town, or the bed itself.

    Parameters
    ----------
    year_start : int, default=1
        First month of the year, such as 9 for a hydrological year.
    random_state : int, default=0
        The same number gives the same intervals.
    %(verbose)s

    Attributes
    ----------
    outlet_ : float
        Load of the outlet, in the days that all the stations have.
        In tonnes for the suspended matter, in kg for a contaminant.
    inputs_ : float
        Sum of the loads of the inputs, in the same days and unit.
    balance_ : float
        ``outlet_`` minus ``inputs_``.
    balance_interval_ : ndarray
        Its 90 percent interval.
    status_ : str
        ``"balanced"`` if the interval holds zero, ``"other inputs"``
        above it, ``"storage"`` below it.
    days_ : int
        Days with data at all the stations. Only they are compared.
    unit_ : str
        ``"t"`` or ``"kg"``.
    table_ : DataFrame
        One row for each station: ``role``, ``load`` with its 90
        percent interval ``low`` and ``high``, and ``share`` of the
        load of the outlet (percent) with ``share_low`` and
        ``share_high``.
    series_ : DataFrame
        For each common day: ``inputs`` and ``outlet``, the loads
        since the start, and ``stored``, their difference.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> def station(flow, matter):
    ...     dates = pd.date_range("2024-01-01", periods=101)
    ...     return pd.DataFrame(
    ...         {"date": dates, "flow": flow, "concentration": matter}
    ...     )
    >>> budget = wx.FluxBudget().fit(
    ...     outlet=station(300, 50),
    ...     inputs={"N": station(100, 90), "S": station(200, 60)},
    ... )
    >>> round(budget.balance_), budget.status_
    (-51840, 'storage')
    >>> budget.table_["share"].round().tolist()
    [60.0, 80.0, 100.0]
    """

    _kind = "Budget of a river"
    _reader = staticmethod(read_river)
    _results = {
        "outlet": "unit",
        "inputs": "unit",
        "balance": "unit",
        "balance_interval": "unit",
        "status": "",
        "days": "days",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "year_start": [whole_from(1, 12)],
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        year_start: int = 1,
        random_state: Any = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.year_start = year_start
        self.random_state = random_state
        self.verbose = verbose

    def fit(
        self,
        outlet: SurveyLike | GapFiller | Flux,
        inputs: Mapping[str, SurveyLike | GapFiller | Flux],
        *,
        substance: str | None = None,
        name: str = "Outlet",
    ) -> FluxBudget:
        """Compare the stations.

        Parameters
        ----------
        outlet : SedimentFlux, ContaminantFlux, GapFiller or table
            The station downstream. A table or a file is read as for
            :class:`~watex.SedimentFlux`.
        inputs : dict
            The stations upstream and the tributaries, with their
            names: ``{"Arve": flux_of_arve, "Fier": flux_of_fier}``.
        substance : str, optional
            Contaminant to compare, such as ``"lead"``. All the
            stations are then a :class:`~watex.ContaminantFlux`.
        name : str, default="Outlet"
            Name of the station downstream.

        Returns
        -------
        FluxBudget
            The fitted object.
        """
        if not isinstance(inputs, Mapping) or not inputs:
            raise ValidationError(
                "`inputs` must be a dictionary with one station or "
                "more, such as {'Arve': flux}."
            )
        if name in inputs:
            raise ValidationError(
                f"{name!r} is the name of an input and of the outlet. "
                "Change the second one with `name`."
            )
        stations = {**inputs, name: outlet}
        fluxes = {
            key: _as_flux(value, key, substance)
            for key, value in stations.items()
        }
        self.name_ = name
        self.unit_ = "t" if substance is None else "kg"
        self.substance_ = substance
        self._results = {
            key: self.unit_ if unit == "unit" else unit
            for key, unit in type(self)._results.items()
        }
        loads = {
            key: _Loads(flux, substance)
            for key, flux in fluxes.items()
        }
        days, log = _common_days(loads)
        self._months = days.to_period("M").unique()
        place = pd.Series(
            self._months.get_indexer(days.to_period("M")), index=days
        )
        random = check_random_state(self.random_state)
        self._load, self._draws, daily = {}, {}, {}
        for key, station in loads.items():
            daily[key] = station.sum_days(days)
            self._load[key] = np.bincount(
                place, daily[key], minlength=len(self._months)
            )
            draws = station.draw(place, len(self._months))
            # Two stations with the same seed would share their errors.
            order = random.randint(0, len(draws), _DRAWS)
            self._draws[key] = draws[order]
        self._days = np.bincount(place, minlength=len(self._months))
        self.days_ = len(days)
        self.series_ = self._accumulate(days, daily)
        everything = np.zeros(len(self._months), dtype=int)
        row = self._compare(everything, [0]).iloc[0]
        self.outlet_ = float(row[name])
        self.inputs_ = float(row["inputs"])
        self.balance_ = float(row["balance"])
        self.balance_interval_ = np.array([row["low"], row["high"]])
        self.status_ = str(row["status"])
        self.table_ = self._describe()
        if self.outlet_ <= 0:
            raise SurveyError(
                f"Nothing passed at {name!r} in the {self.days_} "
                "common days, so the shares have no meaning."
            )
        if self.status_ == BALANCED:
            log.append(
                "The difference is smaller than the errors of the "
                "stations, so no storage or other input is proved."
            )
        return self._finish(log)

    def by(self, period: str = "year") -> pd.DataFrame:
        """Return the budget of each period.

        Parameters
        ----------
        period : {"year", "month", "month of the year"}
            ``"month of the year"`` joins the same month of all the
            years, to see which tributary matters in each season.

        Returns
        -------
        DataFrame
            For each period: the load of each station, ``inputs``,
            their sum, ``balance`` with its 90 percent interval
            ``low`` and ``high``, ``status``, and ``days``, the days
            that were compared.
        """
        self._check_fitted()
        check_option(period, PERIODS, "period")
        months = self._months
        if period == "month":
            names = [str(m) for m in months]
            place = np.arange(len(months))
        elif period == "month of the year":
            order = (np.arange(12) + self.year_start - 1) % 12 + 1
            names = [
                pd.Timestamp(2024, int(m), 1).strftime("%b")
                for m in order
            ]
            place = (months.month.to_numpy() - self.year_start) % 12
        else:
            late = months.month.to_numpy() >= self.year_start
            first = months.year.to_numpy() - 1 + late
            place = first - first.min()
            names = [
                str(y) if self.year_start == 1 else f"{y}-{y + 1}"
                for y in range(first.min(), first.max() + 1)
            ]
        table = self._compare(place, names)
        table.index.name = period
        return table[table["days"] > 0]

    def plot(
        self, kind: str = "years", *, ax: Any = None, **style: Any
    ) -> Any:
        """Draw the budget.

        Parameters
        ----------
        kind : {"years", "months", "share", "ring", "river", \
"total", "stored"}
            ``"years"`` draws the inputs one above the other, next to
            the outlet. ``"months"`` draws the part of each input in
            each month of the year. ``"share"`` compares each input
            with the outlet, and ``"ring"`` the inputs with each
            other. ``"river"`` draws them as branches that join, as
            wide as their loads. ``"total"`` draws the loads since the
            start, and ``"stored"`` their difference: it rises when
            matter settles between the stations, and falls when the
            river takes it again.
        ax : matplotlib Axes, optional
            Axes to draw on.
        **style : optional
            Look of the figure, such as ``title="Jons"``,
            ``language="fr"``, ``size=(12, 6)``,
            ``colors={"matter": "navy"}``, ``legend="right"`` or
            ``frame="box"``. :func:`watex.set_plot_style` lists all of
            them, and can choose them once for all the figures.

        Returns
        -------
        matplotlib Axes
        """
        from ..plotting._look import read_look
        from . import _plot_budget as figures

        self._check_fitted()
        draw = {
            "years": figures.plot_years,
            "months": figures.plot_months,
            "share": figures.plot_share,
            "ring": figures.plot_ring,
            "river": figures.plot_river,
            "total": figures.plot_total,
            "stored": figures.plot_stored,
        }
        check_option(kind, tuple(draw), "kind")
        with read_look(style).drawing() as look:
            return draw[kind](self, ax, look)

    @property
    def _inputs(self) -> list[str]:
        return [key for key in self._load if key != self.name_]

    def _compare(
        self, place: NDArray, names: list[Any]
    ) -> pd.DataFrame:
        """Return the loads and the balance of groups of months."""
        group = np.zeros((len(place), len(names)))
        group[np.arange(len(place)), place] = 1
        out = pd.DataFrame(
            {key: load @ group for key, load in self._load.items()},
            index=pd.Index(names),
        )
        out["inputs"] = out[self._inputs].sum(axis=1)
        out["balance"] = out[self.name_] - out["inputs"]
        draws = self._draws[self.name_] @ group
        for key in self._inputs:
            draws = draws - self._draws[key] @ group
        out["low"], out["high"] = np.quantile(draws, TAILS, axis=0)
        out["status"] = np.select(
            [out["low"] > 0, out["high"] < 0], [GAIN, STORED], BALANCED
        )
        out["days"] = self._days @ group.astype(int)
        return out

    def _describe(self) -> pd.DataFrame:
        outlet = self._draws[self.name_].sum(axis=1)
        rows = {}
        for key, load in self._load.items():
            draws = self._draws[key].sum(axis=1)
            low, high = np.quantile(draws, TAILS)
            row = {
                "role": "outlet" if key == self.name_ else "input",
                "load": load.sum(),
                "low": low,
                "high": high,
                "share": np.nan,
                "share_low": np.nan,
                "share_high": np.nan,
            }
            if self.outlet_ > 0:
                share = 100 * draws / outlet
                row["share"] = 100 * load.sum() / self.outlet_
                row["share_low"], row["share_high"] = np.quantile(
                    share, TAILS
                )
            rows[key] = row
        return pd.DataFrame.from_dict(
            rows, orient="index"
        ).rename_axis("station")

    def _accumulate(
        self, days: pd.DatetimeIndex, daily: dict[str, NDArray]
    ) -> pd.DataFrame:
        inputs = sum(daily[key] for key in self._inputs).cumsum()
        outlet = daily[self.name_].cumsum()
        return pd.DataFrame(
            {
                "date": days,
                "inputs": inputs,
                "outlet": outlet,
                "stored": inputs - outlet,
            }
        )


def _as_flux(value: Any, name: str, substance: str | None) -> Flux:
    """Return a fitted flux of the right kind."""
    if substance is not None:
        if not isinstance(value, ContaminantFlux):
            raise ValidationError(
                f"With `substance`, the station {name!r} must be a "
                "fitted ContaminantFlux. Got "
                f"{type(value).__name__}."
            )
        value._check_fitted()
        check_option(substance, list(value.substances_), "substance")
        return value
    if isinstance(value, ContaminantFlux):
        value._check_fitted()
        return value.flux_
    if isinstance(value, SedimentFlux):
        value._check_fitted()
        return value
    return clone(SedimentFlux()).fit(value)


class _Loads:
    """Loads of one station, day after day."""

    def __init__(self, flux: Flux, substance: str | None) -> None:
        self.lab = flux if isinstance(flux, ContaminantFlux) else None
        self.river = self.lab.flux_ if self.lab else flux
        self.k = (
            list(self.lab.substances_).index(substance)
            if self.lab
            else 0
        )
        seconds = self.river._seconds
        # A pair of values far apart stands for several days.
        parts = np.maximum(np.rint(seconds / _DAY), 1).astype(int)
        self.pair = np.repeat(np.arange(len(seconds)), parts)
        self.part = 1 / np.repeat(parts, parts)
        rank = np.arange(len(self.pair)) - np.repeat(
            np.r_[0, parts.cumsum()[:-1]], parts
        )
        first = self.river._dates.iloc[:-1].to_numpy()[self.pair]
        days = pd.DatetimeIndex(first) + pd.to_timedelta(rank, "D")
        self.day = days.normalize()
        time = pd.Series(seconds[self.pair] * self.part)
        time = time.groupby(self.day).sum()
        self.known = time.index[time >= _FULL * _DAY]

    def _load(self, flow: NDArray, matter: NDArray) -> NDArray:
        return self.river._tons(flow, matter)[self.pair] * self.part

    def sum_days(self, days: pd.DatetimeIndex) -> NDArray:
        """Return the load of each day of ``days``."""
        load = self._load(self.river._flow, self.river._matter)
        if self.lab:
            load *= self.lab._content[self.k][self.pair] / 1e3
        return pd.Series(load).groupby(self.day).sum()[days].to_numpy()

    def draw(self, place: pd.Series, number: int) -> NDArray:
        """Return the load of each month, for each possible series."""
        where = place.reindex(self.day).to_numpy()
        used = np.isfinite(where)
        where = where[used].astype(int)

        def add(load: NDArray) -> NDArray:
            return np.bincount(where, load[used], minlength=number)

        if self.lab is None and self.river._filler is None:
            load = self._load(self.river._flow, self.river._matter)
            ones = np.zeros(len(self.river._seconds), dtype=int)
            total = self.river._draw_sums(ones, 1)[:, 0]
            return (total / self.river.total_)[:, None] * add(load)
        if self.lab is None:
            return np.array(
                [add(self._load(*p)) for p in self.river._draws()]
            )
        contents = self.lab._draws[self.k][:, self.lab._piece]
        return np.array(
            [
                add(self._load(*pair) * content[self.pair]) / 1e3
                for pair, content in zip(
                    self._repeat(), contents, strict=False
                )
            ]
        )

    def _repeat(self) -> Iterator[tuple[NDArray, NDArray]]:
        while True:
            yield from self.river._draws()


def _common_days(
    loads: dict[str, _Loads],
) -> tuple[pd.DatetimeIndex, list[str]]:
    """Return the days that all the stations have."""
    days = None
    for station in loads.values():
        days = (
            station.known
            if days is None
            else days.intersection(station.known)
        )
    if not len(days):
        spans = "; ".join(
            f"{key}: {s.known[0]:%Y-%m-%d} to {s.known[-1]:%Y-%m-%d}"
            if len(s.known)
            else f"{key}: no complete day"
            for key, s in loads.items()
        )
        raise SurveyError(
            f"The stations have no day in common ({spans})."
        )
    log = []
    longest = max(len(s.known) for s in loads.values())
    if len(days) < 0.9 * longest:
        worst = min(loads, key=lambda key: len(loads[key].known))
        log.append(
            f"Only {len(days)} days have data at all the stations. "
            f"{worst!r} has the fewest. GapFiller can complete it."
        )
    return days, log
