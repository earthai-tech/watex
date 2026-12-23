from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    FRACTION,
    POSITIVE,
    SEED,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_river
from ..utils.validation import check_option
from ._flux import PERIODS, SedimentFlux
from ._power import TAILS
from ._quality import (
    as_contaminants,
    choose,
    middle_of,
    substances_of,
)

LOW_WATER, FLOOD = "low water", "flood"


@register(
    "river.contaminant_flux",
    summary="Flux of metals, PAHs or PCBs carried by suspended matter",
    status="experimental",
    assumptions=(
        "The substance is on the particles. The dissolved part is not "
        "counted."
    ),
    reference=Reference(
        authors=(
            "Lepage, H.",
            "Gruat, A.",
            "Thollet, F.",
            "Le Coz, J.",
            "Coquery, M.",
            "Masson, M.",
            "et al.",
        ),
        year=2022,
        title=(
            "Concentrations and fluxes of suspended particulate "
            "matters and associated contaminants in the Rhone River "
            "from Lake Geneva to the Mediterranean Sea"
        ),
        journal="Earth System Science Data",
        volume="14",
        pages="2369-2384",
        doi="10.5194/essd-14-2369-2022",
    ),
)
@with_docs(SHARED_DOCS)
class ContaminantFlux(BaseSurveyModel):
    """Calculate the contaminants that the suspended matter carries.

    The flux of suspended matter times the content of a substance is
    the flux of this substance. A sample stands for the time when it
    was taken. Elsewhere, WATex takes the median of the samples of the
    same state of the river: low water or flood.

    Parameters
    ----------
    flood_flow : float, optional
        Flow above which the river is in flood (m3/s). By default,
        half of the median of the highest flows of each year.
    analysis_error : float, default=0.15
        Usual error of the laboratory, as a part of the value.
    flux : SedimentFlux, optional
        Settings for the flux of suspended matter, such as
        ``SedimentFlux(year_start=9)``.
    n_draws : int, default=200
        Possible series that give the intervals.
    random_state : int, default=0
        The same number gives the same intervals.
    %(verbose)s

    Attributes
    ----------
    substances_ : ndarray of str
        The substances of the samples.
    total_ : ndarray
        What was carried of each one, in the periods with data (kg).
    table_ : DataFrame
        One row for each substance: ``load`` (kg) with its 90 percent
        interval ``low`` and ``high``, ``yearly``, the mean of a year
        (kg/year), ``content``, the load divided by the suspended
        matter (mg/kg), and ``sampled``, the part of the load that
        passed during a sample (percent).
    states_ : DataFrame
        Median of the samples in each state of the river (mg/kg), and
        their number.
    flood_flow_ : float
        Limit between low water and flood (m3/s).
    sampled_ : float
        Part of the suspended matter that passed during a sample
        (percent).
    flux_ : SedimentFlux
        The flux of suspended matter.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    The rule for the times without a sample, and the limit of the
    floods, are those of the Rhone Sediment Observatory (Lepage et
    al., 2022). For the interval, WATex draws other samples of the
    same state for these times.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> dates = pd.date_range("2024-01-01", periods=101)
    >>> river = pd.DataFrame(
    ...     {"date": dates, "flow": 100.0, "concentration": 50.0}
    ... )
    >>> lab = pd.DataFrame({"date": dates[::25], "Pb": 30.0})
    >>> flux = wx.ContaminantFlux().fit(river, lab)
    >>> round(flux.table_.loc["lead", "load"])
    1296
    """

    _kind = "Flux of contaminants"
    _reader = staticmethod(read_river)
    _results = {
        "substances": "",
        "total": "kg",
        "flood_flow": "m3/s",
        "sampled": "%",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "flood_flow": [*POSITIVE, None],
        "analysis_error": FRACTION,
        "flux": [SedimentFlux, None],
        "n_draws": [whole_from(50)],
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        flood_flow: float | None = None,
        analysis_error: float = 0.15,
        flux: SedimentFlux | None = None,
        n_draws: int = 200,
        random_state: Any = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.flood_flow = flood_flow
        self.analysis_error = analysis_error
        self.flux = flux
        self.n_draws = n_draws
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        samples: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> ContaminantFlux:
        """Join the river and its samples.

        Parameters
        ----------
        %(data_survey)s
            The river, with its flow and its suspended matter. A
            fitted :class:`~watex.GapFiller` or
            :class:`~watex.SedimentFlux` also works.
        samples : str, path-like or DataFrame
            Content of the suspended matter, as for
            :func:`~watex.read_contaminants`.
        %(columns)s
            For the river.
        %(sheet)s
            For the river.

        Returns
        -------
        ContaminantFlux
            The fitted object.
        """
        if isinstance(data, SedimentFlux):
            data._check_fitted()
            flux = data
        else:
            flux = clone(self.flux) if self.flux else SedimentFlux()
            flux.set_params(
                n_draws=self.n_draws, random_state=self.random_state
            )
            flux.fit(data, columns=columns, sheet=sheet)
        lab = as_contaminants(samples)
        log = [*flux.fit_log_, *lab.attrs["log"]]
        self.flux_ = flux
        self.data_ = lab
        names = substances_of(lab)
        self._middle = (
            flux._dates.iloc[:-1]
            + flux._dates.diff().iloc[1:].to_numpy() / 2
        )
        self._tons = flux._tons(flux._flow, flux._matter)
        self.flood_flow_ = self._find_flood(flux, log)
        flow = 0.5 * (flux._flow[1:] + flux._flow[:-1])
        self._wet = flow > self.flood_flow_
        owner, step = self._owners(lab)
        if not (owner >= 0).any():
            raise SurveyError(
                "No sample was taken in the period of the river, from "
                f"{flux._dates.iloc[0]:%Y-%m-%d} to "
                f"{flux._dates.iloc[-1]:%Y-%m-%d}."
            )
        self._owner = owner
        self._sample_wet = self._state(lab, owner)
        self._block(step)
        self._content, self._known = self._contents(lab, names)
        self.substances_ = np.array(names, dtype=object)
        self.states_ = self._describe(lab, names, log)
        self.sampled_ = float(
            100 * self._tons[owner >= 0].sum() / self._tons.sum()
        )
        # Every period uses the same draws, so the parts agree.
        self._draws = self._draw(lab, names)
        self.table_ = self._totals(names)
        self.total_ = self.table_["load"].to_numpy()
        if self.sampled_ < 50:
            log.append(
                f"Only {self.sampled_:.0f} percent of the suspended "
                "matter passed during a sample. The rest takes the "
                "median of low water or of flood."
            )
        return self._finish(log)

    def by(
        self, period: str = "year", substance: str | None = None
    ) -> pd.DataFrame:
        """Return the load of each period.

        Parameters
        ----------
        period : {"year", "month", "day", "month of the year"}
            ``"month of the year"`` joins the same month of all the
            years.
        substance : str, optional
            Show the interval of this substance. By default, the
            table has the load of all of them.

        Returns
        -------
        DataFrame
            One row for each period, with a column for each substance
            (kg). With ``substance``: ``load``, ``low`` and ``high``
            (kg), ``sampled`` (percent of the load) and ``covered``
            (percent of the time).
        """
        self._check_fitted()
        check_option(period, PERIODS, "period")
        names, place, length = self.flux_._place(period)
        time = np.bincount(
            place, self.flux_._seconds, minlength=len(names)
        )
        index = pd.Index(names, name=period)

        def add(values: NDArray) -> NDArray:
            return np.bincount(place, values, minlength=len(names))

        if substance is None:
            out = pd.DataFrame(
                {
                    name: add(self._tons * self._content[k]) / 1e3
                    for k, name in enumerate(self.substances_)
                },
                index=index,
            )
            return out[time > 0]
        check_option(substance, list(self.substances_), "substance")
        k = list(self.substances_).index(substance)
        load = add(self._tons * self._content[k]) / 1e3
        known = add(self._tons * self._content[k] * self._known[k])
        draws = self._loads(k, place, len(names))
        low, high = np.quantile(draws, TAILS, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = pd.DataFrame(
                {
                    "load": load,
                    "low": low,
                    "high": high,
                    "sampled": 100 * known / 1e3 / load,
                    "covered": 100 * time / length,
                },
                index=index,
            )
        return out[time > 0]

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "years",
        *,
        substances: Sequence[str] | None = None,
        ax: Any = None,
        **style: Any,
    ) -> Any:
        """Draw the load of the contaminants.

        Parameters
        ----------
        kind : {"years", "months", "regime", "series"}
            ``"years"`` and ``"months"`` draw the load of each year,
            or of each month of the year. ``"regime"`` compares the
            months of the water, the matter and the contaminants, in
            percent of a year. ``"series"`` draws the content used at
            each time, with the samples and the floods.
        substances : list of str, optional
            Substances to draw, one panel each, or one line each for
            ``"regime"``. By default, the first six, or three.
        ax : matplotlib Axes, optional
            Axes to draw on, one for each substance except for
            ``"regime"``.
        **style : optional
            Look of the figure, such as ``title="Jons"``,
            ``language="fr"``, ``size=(12, 6)``,
            ``colors={"matter": "navy"}``, ``legend="right"`` or
            ``frame="box"``. :func:`watex.set_plot_style` lists all of
            them, and can choose them once for all the figures.

        Returns
        -------
        matplotlib Axes, or an array of them
        """
        from ..plotting._look import read_look
        from . import _plot_quality as figures

        self._check_fitted()
        kinds = ("years", "months", "regime", "series")
        check_option(kind, kinds, "kind")
        names = choose(self.substances_, substances)
        if substances is None:
            names = names[: 3 if kind == "regime" else 6]
        with read_look(style).drawing() as look:
            if kind == "series":
                return figures.plot_contents(self, names, ax, look)
            if kind == "regime":
                return figures.plot_contaminant_regime(
                    self, names, ax, look
                )
            period = "year" if kind == "years" else "month of the year"
            return figures.plot_contaminants(
                self, names, period, ax, look
            )

    def _find_flood(self, flux: SedimentFlux, log: list[str]) -> float:
        if self.flood_flow is not None:
            return float(self.flood_flow)
        flow = pd.Series(flux._flow, index=flux._dates)
        highest = flow.groupby(flux._dates.dt.year.to_numpy()).max()
        limit = float(highest.median() / 2)
        log.append(
            f"The river is in flood above {limit:.3g} m3/s, half of "
            "the median of the highest flows of each year. Change it "
            "with `flood_flow`."
        )
        return limit

    def _owners(
        self, lab: pd.DataFrame
    ) -> tuple[NDArray, pd.Timedelta]:
        """Return the sample of each moment, or -1.

        A trap stands for its own period. A sample with one date only
        stands for the time around it, up to half of the usual time
        between two samples.
        """
        start = lab["date"]
        middle = middle_of(lab)
        usual = middle.diff().median() if len(lab) > 1 else None
        if usual is None or not usual > pd.Timedelta(0):
            usual = pd.Timedelta("1D")
        end = (
            lab["end"].fillna(start) if "end" in lab else start.copy()
        )
        point = (end <= start).to_numpy()
        first = start.where(~point, start - usual / 2)
        last = end.where(~point, start + usual / 2)
        time = self._middle.to_numpy()
        owner = np.full(len(time), -1)
        near = np.full(len(time), np.inf)
        for i in range(len(lab)):
            a, b = np.searchsorted(
                time,
                [t.iloc[i].to_datetime64() for t in (first, last)],
            )
            away = np.abs(
                (time[a:b] - middle.iloc[i].to_datetime64())
                / np.timedelta64(1, "s")
            )
            better = away < near[a:b]
            owner[a:b][better] = i
            near[a:b][better] = away[better]
        long = (last - first).median()
        return owner, long

    def _state(self, lab: pd.DataFrame, owner: NDArray) -> NDArray:
        """Say which samples hold more flood than low water."""
        flow = pd.Series(self.flux_._flow, index=self.flux_._dates)
        at = np.interp(
            middle_of(lab).astype("int64"),
            flow.index.astype("int64"),
            flow.to_numpy(),
        )
        wet = at > self.flood_flow_
        for i in range(len(lab)):
            mine = owner == i
            total = self._tons[mine].sum()
            if total > 0:
                part = self._tons[mine & self._wet].sum() / total
                wet[i] = part > 0.5
        return wet

    def _block(self, step: pd.Timedelta) -> None:
        """Cut the time in pieces that have one content.

        A piece is a sample, or a time without any, no longer than a
        sample and with one state of the river.
        """
        seconds = max(step.total_seconds(), 3600.0)
        time = self._middle.astype("int64").to_numpy() / 1e9
        number = np.floor((time - time[0]) / seconds).astype(int)
        free = -(2 * number + self._wet + 1)
        key = np.where(self._owner >= 0, self._owner, free)
        _, first, piece = np.unique(
            key, return_index=True, return_inverse=True
        )
        self._piece = piece.reshape(-1)
        self._piece_owner = self._owner[first]
        self._piece_wet = self._wet[first]

    def _groups(self, values: NDArray) -> tuple[NDArray, NDArray]:
        """Return the samples of low water and of flood."""
        known = values[np.isfinite(values)]
        dry = values[np.isfinite(values) & ~self._sample_wet]
        wet = values[np.isfinite(values) & self._sample_wet]
        return tuple(g if len(g) >= 3 else known for g in (dry, wet))

    def _contents(
        self, lab: pd.DataFrame, names: list[str]
    ) -> tuple[NDArray, NDArray]:
        """Return the content at each time, and if it was measured."""
        content = np.empty((len(names), len(self._owner)))
        known = np.zeros(content.shape, dtype=bool)
        for k, name in enumerate(names):
            values = lab[name].to_numpy()
            dry, wet = (np.median(g) for g in self._groups(values))
            own = np.where(
                self._owner >= 0, values[self._owner], np.nan
            )
            known[k] = np.isfinite(own)
            content[k] = np.where(
                known[k], own, np.where(self._wet, wet, dry)
            )
        return content, known

    def _describe(
        self, lab: pd.DataFrame, names: list[str], log: list[str]
    ) -> pd.DataFrame:
        rows = {}
        for name in names:
            values = lab[name].to_numpy()
            dry = values[np.isfinite(values) & ~self._sample_wet]
            wet = values[np.isfinite(values) & self._sample_wet]
            rows[name] = {
                LOW_WATER: np.median(dry) if len(dry) else np.nan,
                FLOOD: np.median(wet) if len(wet) else np.nan,
                f"samples in {LOW_WATER}": len(dry),
                f"samples in {FLOOD}": len(wet),
            }
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index.name = "substance"
        few = out.index[out[f"samples in {FLOOD}"] < 3]
        if len(few):
            log.append(
                "Fewer than 3 samples were taken in a flood for "
                f"{', '.join(few)}. All the samples were used for the "
                "floods."
            )
        return out

    def _draw(self, lab: pd.DataFrame, names: list[str]) -> NDArray:
        """Return possible contents of each piece, for each draw."""
        random = check_random_state(self.random_state)
        pieces = len(self._piece_owner)
        out = np.empty((len(names), self.n_draws, pieces))
        lab_error = np.exp(
            self.analysis_error
            * random.standard_normal((len(names), self.n_draws, 1))
        )
        for k, name in enumerate(names):
            values = lab[name].to_numpy()
            own = np.where(
                self._piece_owner >= 0,
                values[self._piece_owner],
                np.nan,
            )
            dry, wet = self._groups(values)
            # The medians that fill the gaps are not certain either.
            for group, here in (
                (dry, ~self._piece_wet),
                (wet, self._piece_wet),
            ):
                empty = here & ~np.isfinite(own)
                size = (self.n_draws, int(empty.sum()))
                middle = np.median(group)
                again = random.choice(
                    group, (self.n_draws, len(group))
                )
                shift = np.median(again, axis=1) / middle
                out[k][:, empty] = (
                    random.choice(group, size) * shift[:, None]
                )
            measured = np.isfinite(own)
            out[k][:, measured] = own[measured]
        return out * lab_error

    def _loads(self, k: int, place: NDArray, number: int) -> NDArray:
        """Return the load of each period in kg, for each draw."""
        pieces = len(self._piece_owner)
        cell = place * pieces + self._piece
        used, cell = np.unique(cell, return_inverse=True)
        period, piece = used // pieces, used % pieces
        cell = cell.reshape(-1)
        out = np.empty((self.n_draws, number))
        draws = self.flux_._draws()
        for i in range(self.n_draws):
            pair = next(draws, None)
            if pair is None:
                draws = self.flux_._draws()
                pair = next(draws)
            tons = np.bincount(
                cell, self.flux_._tons(*pair), minlength=len(used)
            )
            out[i] = np.bincount(
                period,
                tons * self._draws[k, i, piece],
                minlength=number,
            )
        return out / 1e3

    def _totals(self, names: list[str]) -> pd.DataFrame:
        whole = np.zeros(len(self._tons), dtype=int)
        years = self.flux_._seconds.sum() / (365.25 * 86400)
        rows = {}
        for k, name in enumerate(names):
            grams = self._tons * self._content[k]
            load = grams.sum() / 1e3
            low, high = np.quantile(self._loads(k, whole, 1), TAILS)
            rows[name] = {
                "load": load,
                "low": low,
                "high": high,
                "yearly": load / years,
                "content": 1e3 * load / self._tons.sum(),
                "sampled": 100
                * grams[self._known[k]].sum()
                / grams.sum(),
            }
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index.name = "substance"
        return out
