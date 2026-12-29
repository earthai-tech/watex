from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from sklearn.base import clone

from ...api.docs import SHARED_DOCS
from ...api.registry import Reference, register
from ...api.typing import (
    ArrayLike,
    NDArray,
    PathLike,
    Stations,
    SurveyLike,
)
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    COUNT,
    FRACTION,
    POSITIVE,
    StrOptions,
)
from ...decorators import with_docs
from ...exceptions import (
    ConvergenceWarning,
    SurveyError,
    ValidationError,
)
from ...inversion import (
    SmoothInversion,
    Tuning,
    from_size,
    invert_smooth,
    to_size,
)
from ...io import read_ert, read_ert_dates
from ...processing._temperature import read_dates_of
from ...survey import ElectricalSurvey
from ...survey._survey import ASIDE, DEPTHS, FAR, POLES
from ...utils.validation import check_option
from ._section import ERT

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_STYLES = ("smooth", "blocky")
# Fewer measurements in common than this can not show a change.
_FEW = 10
# A change is clear above this many times the effect of the errors.
_CLEAR = 2.0
# Smaller changes than this part are not shown as clear: the smoothing
# also spreads a real change around it.
_SMALL = 0.05
# The calculation stops below this change of the model. A change
# between two dates is much smaller than a whole section.
_STILL = 0.002
# The same as the two above, for the polarization, which is noisier:
# usual error as a part of the middle value, and smallest change.
_IP_ERROR, _IP_SMALL = 0.05, 0.1
_KINDS = ("change", "clear", "section")
_IP_KINDS = ("ip_change", "ip_clear", "ip_section")


@register(
    "ert.timelapse",
    summary="Changes of a section between dates",
    status="experimental",
    assumptions=(
        "The electrodes did not move. The errors that come back at "
        "each date cancel, such as those of a badly known position. "
        "A change of temperature also changes the resistivity, by "
        "about 2 percent for each degree. Give the temperatures to "
        "take it away. The polarization is not corrected."
    ),
    reference=Reference(
        authors=(
            "Lesparre, N.",
            "Nguyen, F.",
            "Kemna, A.",
            "Robert, T.",
            "Hermans, T.",
            "Daoudi, M.",
            "Flores-Orozco, A.",
        ),
        year=2017,
        title=(
            "A new approach for time-lapse data weighting in "
            "electrical resistivity tomography"
        ),
        journal="Geophysics",
        volume="82",
        pages="E325-E333",
        doi="10.1190/geo2017-0024.1",
    ),
)
@with_docs(SHARED_DOCS)
class TimeLapse(BaseSurveyModel):
    """Follow a line of electrodes from one date to the next.

    The first survey gives a section, as :class:`~watex.ERT` does. For
    each later date, only the change of the data is explained, by a
    change of the section. So the errors that are the same at each
    date do not look like a change of the ground.

    Parameters
    ----------
    ert : ERT or IP, optional
        How to find the first section. By default, ``ERT()``. With
        :class:`~watex.IP`, the change of the polarization is found
        too.
    change_error : float, default=0.01
        Usual error of the change between two dates, as a part of the
        value. It is smaller than that of one survey.
    ip_change_error : float, optional
        The same for the chargeability (mV/V) or the phase (mrad). By
        default, 5%% of its middle value.
    style : {"blocky", "smooth"}, default="blocky"
        ``"blocky"`` for changes with clear limits, ``"smooth"`` for
        gradual ones.
    max_iter : int, default=10
        Largest number of iterations for each date.
    %(verbose)s

    Attributes
    ----------
    ert_ : ERT
        The first section.
    dates_ : list of str
        Names of the surveys. The first one is the reference.
    sections_ : DataFrame
        One row for each block: ``x``, ``depth`` and ``elevation``
        (m), then its resistivity at each date (ohm.m).
    changes_ : DataFrame
        The same, with the change since the first date (%%).
    clear_ : DataFrame
        The same, True where the change is more than 5%% and more than
        twice what the errors alone can give.
    ip_sections_, ip_changes_, ip_clear_ : DataFrame or None
        With :class:`~watex.IP`, the same three tables for the
        polarization. A change is clear above 10%%.
    temperature_effect_ : DataFrame or None
        With temperatures, the change of the resistivity that comes
        from them alone (%%). It is not in the other tables, which
        are for the temperature of the first date.
    quality_ : DataFrame
        One row for each later date: the measurements used, those
        that do not fit the others, the usual change of the data, and
        the misfit of that change (%%).
    n_dates_ : int
        Number of surveys.
    n_data_ : int
        Fewest measurements used for a date.
    misfit_ : float
        Largest misfit of the changes (%%).
    fit_log_ : list of str
        What WATex decided, and what to check.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=16)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> dry = mesh.fill(300)
    >>> wet = dry.copy()
    >>> wet[mesh.box(x=(30, 45), depth=(0, 8))] = 150
    >>> lines = {
    ...     name: wx.Ground2D(mesh, rho).simulate(
    ...         plan, noise=0.005, random_state=i
    ...     )
    ...     for i, (name, rho) in enumerate(
    ...         {"March": dry, "June": wet}.items()
    ...     )
    ... }
    >>> lapse = wx.TimeLapse().fit(lines)
    >>> zone = lapse.zone(x=(30, 45), depth=(0, 8))
    >>> bool(-60 < zone.loc["June", "change"] < -30)
    True
    """

    _kind = "Time-lapse resistivity"
    _results = {"n_dates": "", "n_data": "", "misfit": "%"}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "ert": [ERT, None],
        "change_error": FRACTION,
        "ip_change_error": [*POSITIVE, None],
        "style": [StrOptions(_STYLES)],
        "max_iter": COUNT,
    }

    def __init__(
        self,
        ert: ERT | None = None,
        *,
        change_error: float = 0.01,
        ip_change_error: float | None = None,
        style: str = "blocky",
        max_iter: int = 10,
        verbose: int | bool | None = None,
    ) -> None:
        self.ert = ert
        self.change_error = change_error
        self.ip_change_error = ip_change_error
        self.style = style
        self.max_iter = max_iter
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        surveys: Mapping[str, SurveyLike | ElectricalSurvey]
        | Sequence[SurveyLike | ElectricalSurvey]
        | PathLike,
        *,
        temperatures: SurveyLike | Mapping[str, Any] | None = None,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> TimeLapse:
        """Find the first section, then its changes.

        Parameters
        ----------
        surveys : mapping, sequence, str or path-like
            The surveys in the order of time, at least two: files that
            :func:`~watex.read_ert` reads, or ElectricalSurvey. The
            keys of a mapping are the dates. Without them, the names
            of the files are used. One Res2dinv file with several
            dates is read with :func:`~watex.read_ert_dates`.
        temperatures : str, path-like, DataFrame or mapping, optional
            Temperature of the ground at each date (°C). Either a
            table with ``date``, ``depth`` (m) and ``temperature``, as
            :func:`~watex.season_temperature` makes, or a dict: for
            each date, one number or a table with ``depth`` and
            ``temperature``.
        topography : str, path-like or DataFrame, optional
            A table with ``x`` and ``elevation`` (m).
        %(columns)s
        %(sheet)s

        Returns
        -------
        TimeLapse
            The fitted object.
        """
        if (
            isinstance(surveys, (str, Path))
            and Path(surveys).is_file()
        ):
            surveys = read_ert_dates(surveys, topography=topography)
            topography = None
        names, surveys = _named(surveys)
        lines = [
            _read(survey, topography, columns, sheet)
            for survey in surveys
        ]
        first = clone(self.ert) if self.ert is not None else ERT()
        self.ert_ = first.fit(lines[0])
        self.ert_._name = ""
        log = [f"{names[0]}: {text}" for text in first.fit_log_]

        self._heat = None
        if temperatures is not None:
            self._heat = read_dates_of(temperatures, names)
        place = first.section_[["x", "depth", "elevation"]]
        before = first.section_["resistivity"].to_numpy()
        self.dates_ = names
        self.sections_ = place.assign(**{names[0]: before})
        self.changes_, self.clear_ = place.copy(), place.copy()
        self.temperature_effect_ = (
            None if self._heat is None else place.copy()
        )
        self.ip_ = getattr(first, "ip_", None)
        self.ip_sections_ = self.ip_changes_ = self.ip_clear_ = None
        if self.ip_ is not None:
            value = first.section_[self.ip_].to_numpy()
            self.ip_sections_ = place.assign(**{names[0]: value})
            self.ip_changes_ = place.copy()
            self.ip_clear_ = place.copy()
        elif {"chargeability", "phase"} & set(lines[0].data):
            log.append(
                "The surveys have a polarization, which is not used. "
                "Give ert=IP() to follow it."
            )
        self.quality_ = pd.DataFrame()
        late = [
            name
            for name, line in zip(names[1:], lines[1:], strict=True)
            if not self._add(name, line, log)
        ]
        self._count(late)
        return self._finish(log)

    @with_docs(SHARED_DOCS)
    def add(
        self,
        name: str,
        survey: SurveyLike | ElectricalSurvey,
        *,
        temperature: float | pd.DataFrame | None = None,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> TimeLapse:
        """Add one later date. The others are not calculated again.

        Parameters
        ----------
        name : str
            The date, such as ``"2026-12-27"``.
        survey : str, path-like, DataFrame or ElectricalSurvey
            Its measurements.
        temperature : float or DataFrame, optional
            Temperature of the ground (°C), if the first dates have
            one: a number, or a table with ``depth`` and
            ``temperature``.
        topography : str, path-like or DataFrame, optional
            A table with ``x`` and ``elevation`` (m).
        %(columns)s
        %(sheet)s

        Returns
        -------
        TimeLapse
            The same object, with one more date.
        """
        self._check_fitted()
        name = str(name)
        if name in {*self.dates_, "x", "depth", "elevation"}:
            raise ValidationError(f"{name!r} is already a date.")
        if (temperature is None) != (self._heat is None):
            raise ValidationError(
                "Give a temperature for all the dates, or for none."
            )
        if self._heat is not None:
            self._heat |= read_dates_of({name: temperature}, [name])
        line = _read(survey, topography, columns, sheet)
        log = list(self.fit_log_)
        done = self._add(name, line, log)
        self.dates_ = [*self.dates_, name]
        self._count([] if done else [name])
        return self._finish(log)

    def _add(
        self, name: str, line: ElectricalSurvey, log: list[str]
    ) -> bool:
        """Add one date to the tables. Return if it converged."""
        before = self.ert_.section_["resistivity"].to_numpy()
        warm = np.zeros(len(before))
        if self._heat is not None:
            depth = self.sections_["depth"].to_numpy()
            warm = self._heat[name](depth)
            warm = np.log(warm / self._heat[self.dates_[0]](depth))
            self.temperature_effect_[name] = 100 * np.expm1(warm)
        found, effect, table = self._compare(name, line, warm, log)
        moved = found.model
        self.sections_[name] = before * np.exp(moved)
        self.changes_[name] = 100 * np.expm1(moved)
        self.clear_[name] = np.abs(moved) > np.maximum(
            _CLEAR * effect, _SMALL
        )
        if self.ip_ is not None:
            table |= self._compare_ip(name, line, warm + moved, log)
        self.quality_ = pd.concat(
            [self.quality_, pd.DataFrame(table, index=[name])]
        )
        return bool(found.converged)

    def _count(self, late: list[str]) -> None:
        """Update the numbers of the summary, and warn."""
        self.n_dates_ = len(self.dates_)
        self.n_data_ = int(self.quality_["n_data"].min())
        self.misfit_ = float(self.quality_["misfit"].max())
        if late:
            warnings.warn(
                f"The change still moved after {self.max_iter} "
                f"iterations for {', '.join(late)}. Increase "
                "`max_iter`.",
                ConvergenceWarning,
                stacklevel=4,
            )

    def _compare(
        self,
        name: str,
        line: ElectricalSurvey,
        warm: NDArray,
        log: list[str],
    ) -> tuple[SmoothInversion, NDArray, dict[str, float]]:
        """Find the change of each block, as a logarithm.

        ``warm`` is the change that the temperature explains. It is in
        the calculation from the start, because a section is too
        blurred to take it away afterwards.
        """
        first = self.ert_
        if line.water != first.survey_.water:
            raise SurveyError(
                f"{name!r} and {self.dates_[0]!r} do not have the "
                "same water over the electrodes. A change of the "
                "water would look like a change of the ground. "
                "Invert each date alone with ERT."
            )
        rows, there = _same(first.survey_, line)
        if len(rows) < _FEW:
            raise SurveyError(
                f"{name!r} has only {len(rows)} usable measurements "
                f"in common with {self.dates_[0]!r}. At least {_FEW} "
                "are needed, with the electrodes at the same places."
            )
        if len(rows) < 0.8 * first.n_data_:
            log.append(
                f"{name}: {len(rows)} of the {first.n_data_} "
                "measurements of the first date are there too. Only "
                "these can show a change."
            )
        moved = np.log(
            line.data["resistivity"].to_numpy()[there]
            / first.survey_.data["resistivity"].to_numpy()[rows]
        )
        cell, solver = first.blocks_.cell, first._solver
        base = np.log(first.section_["resistivity"].to_numpy())
        before = np.log(solver.response(np.exp(base)[cell]))[rows]
        base = base + warm

        def predict(change: NDArray) -> NDArray:
            rho = np.exp(base + change)[cell]
            return np.log(solver.response(rho))[rows]

        def derive(change: NDArray) -> tuple[NDArray, NDArray]:
            response, slope = solver.sensitivity(
                np.exp(base + change)[cell], cell
            )
            return np.log(response)[rows], slope[rows]

        nothing = np.zeros(len(base))
        found = invert_smooth(
            predict,
            derive,
            before + moved,
            error=np.full(len(rows), float(self.change_error)),
            links=first.blocks_.links,
            start=nothing,
            blocky=self.style == "blocky",
            max_iter=self.max_iter,
            stage=f"change in {name}",
            tuning=Tuning(still=_STILL),
        )
        left = moved - (found.predicted - before)
        misfit = np.sqrt(np.average(left**2, weights=found.weight))
        table = {
            "n_data": len(rows),
            "n_doubtful": (found.weight < 0.5).sum(),
            "data_change": 100 * np.sqrt(np.mean(moved**2)),
            "misfit": 100 * misfit,
        }
        if misfit > 2 * self.change_error:
            log.append(
                f"{name}: the change of the data is explained only "
                f"within {misfit:.1%}. Increase `change_error`, or "
                "check the contacts of the electrodes."
            )
        size = max(misfit, self.change_error)
        effect = _effect(found, size, first.blocks_.links)
        return found, effect, table

    def _compare_ip(
        self,
        name: str,
        line: ElectricalSurvey,
        change: NDArray,
        log: list[str],
    ) -> dict[str, float]:
        """Find the change of the polarization of each block."""
        first, kind = self.ert_, self.ip_
        if kind not in line.data:
            raise SurveyError(
                f"{name!r} has no {kind}, and {self.dates_[0]!r} has "
                "one. Give ert=ERT() to follow the resistivity only."
            )
        rows, there = _same(first.survey_, line)
        old = to_size(first.survey_.data[kind].to_numpy()[rows], kind)
        new = to_size(line.data[kind].to_numpy()[there], kind)
        good = np.isfinite(old) & np.isfinite(new)
        rows, old, new = rows[good], old[good], new[good]
        if len(rows) < _FEW:
            raise SurveyError(
                f"{name!r} has only {len(rows)} values of the {kind} "
                f"in common with {self.dates_[0]!r}. At least {_FEW} "
                "are needed."
            )
        cell = first.blocks_.cell
        base = first.section_["resistivity"].to_numpy()
        value = first.section_[kind].to_numpy()
        size = np.maximum(to_size(value, kind), 1e-9)
        _, slope = first._solver.sensitivity(
            (base * np.exp(change))[cell], cell
        )
        slope = slope[rows] * size

        def derive(model: NDArray) -> tuple[NDArray, NDArray]:
            part = slope * np.exp(model)
            return part.sum(axis=1), part

        # The errors that come back at each date are in both surveys,
        # so only their difference counts.
        observed = first._change[rows] @ size + new - old
        error = (
            _IP_ERROR * float(np.median(old))
            if self.ip_change_error is None
            else self.ip_change_error / 1000
        )
        found = invert_smooth(
            lambda model: slope @ np.exp(model),
            derive,
            observed,
            error=np.full(len(rows), error),
            links=first.blocks_.links,
            start=np.zeros(len(size)),
            blocky=self.style == "blocky",
            max_iter=self.max_iter,
            stage=f"polarization in {name}",
            tuning=Tuning(still=_STILL),
        )
        left = found.predicted - observed
        misfit = np.sqrt(np.average(left**2, weights=found.weight))
        if misfit > 2 * error:
            log.append(
                f"{name}: the change of the {kind} is explained only "
                f"within {1000 * misfit:.2g}. Increase "
                "`ip_change_error`, or check the contacts."
            )
        effect = _effect(
            found, max(misfit, error), first.blocks_.links
        )
        later = from_size(size * np.exp(found.model), kind)
        self.ip_sections_[name] = later
        self.ip_changes_[name] = 100 * (
            later / from_size(size, kind) - 1
        )
        self.ip_clear_[name] = np.abs(found.model) > np.maximum(
            _CLEAR * effect, _IP_SMALL
        )
        return {"ip_misfit": 1000 * float(misfit)}

    def section(self, date: str) -> pd.DataFrame:
        """Return the section of one date, for another method.

        Parameters
        ----------
        date : str
            One of ``dates_``.

        Returns
        -------
        DataFrame
            One row for each block that the measurements describe:
            ``x``, ``depth``, ``elevation`` (m), ``resistivity``
            (ohm.m), and the polarization if there is one.
            :class:`~watex.TargetSection` and
            :class:`~watex.WaterContent` read it.
        """
        self._check_fitted()
        date = check_option(date, self.dates_, "date")
        out = self.sections_[["x", "depth", "elevation"]].copy()
        out["resistivity"] = self.sections_[date]
        if self.ip_sections_ is not None:
            out[self.ip_] = self.ip_sections_[date]
        place = self.ert_.survey_.pseudo_position()
        x, depth = place["x"].to_numpy(), place["depth"].to_numpy()
        top = [[x.min(), 0.0], [x.max(), 0.0]]
        known = Delaunay(np.vstack([top, np.column_stack([x, depth])]))
        seen = known.find_simplex(out[["x", "depth"]].to_numpy()) >= 0
        return out[seen].reset_index(drop=True)

    def zone(
        self, x: tuple[float, float], depth: tuple[float, float]
    ) -> pd.DataFrame:
        """Return the history of a zone.

        Parameters
        ----------
        x, depth : (float, float)
            Limits of the zone (m).

        Returns
        -------
        DataFrame
            One row for each date: the mean ``resistivity`` of the
            zone (ohm.m), its ``change`` since the first date (%), and
            ``clear``: the part of the zone where the change is more
            than the errors can give. With a polarization, its mean
            value, ``ip_change`` and ``ip_clear`` too.
        """
        self._check_fitted()
        inside, area = self.ert_._inside(x, depth)
        logs = np.log(self.sections_.loc[inside, self.dates_])
        mean = np.average(logs, axis=0, weights=area)
        later = self.dates_[1:]
        clear = np.average(
            self.clear_.loc[inside, later].to_numpy(dtype=float),
            axis=0,
            weights=area,
        )
        out = pd.DataFrame(
            {
                "resistivity": np.exp(mean),
                "change": 100 * np.expm1(mean - mean[0]),
                "clear": [0.0, *clear],
            },
            index=pd.Index(self.dates_, name="date"),
        )
        if self.ip_sections_ is not None:
            values = self.ip_sections_.loc[inside, self.dates_]
            mean = np.average(values, axis=0, weights=area)
            clear = np.average(
                self.ip_clear_.loc[inside, later].to_numpy(float),
                axis=0,
                weights=area,
            )
            out[self.ip_] = mean
            out["ip_change"] = 100 * (mean / mean[0] - 1)
            out["ip_clear"] = [0.0, *clear]
        return out

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        dates: str | Sequence[str] | None = None,
        ax: Axes | Sequence[Axes] | None = None,
        *,
        kind: str = "change",
        levels: ArrayLike | None = None,
        stations: Stations = False,
    ) -> Axes | Figure:
        """Draw the changes, or the section at each date.

        Parameters
        ----------
        dates : str or list of str, optional
            The dates to draw. By default, all of them.
        ax : matplotlib Axes or sequence of them, optional
            Axes to draw on, one for each date. New ones are created
            by default.
        kind : str, default="change"
            ``"change"`` since the first date (%%), ``"clear"`` for
            the same without what the errors can explain, or
            ``"section"`` for the resistivity. With a polarization,
            also ``"ip_change"``, ``"ip_clear"`` and
            ``"ip_section"``.
        %(levels)s
        %(stations)s

        Returns
        -------
        matplotlib Axes for one date, Figure for several
        """
        from . import _plot

        self._check_fitted()
        kinds = _KINDS if self.ip_ is None else _KINDS + _IP_KINDS
        check_option(kind, kinds, "kind")
        whole = kind.endswith("section")
        known = self.dates_ if whole else self.dates_[1:]
        views = {
            name: _plot.date_view(self, name, kind) for name in known
        }
        if dates is None:
            dates = known[0] if len(known) == 1 else known
        return _plot.draw_views(
            self.ert_,
            views,
            tuple(known),
            dates,
            ax,
            levels,
            None,
            stations,
        )


def _named(surveys: Any) -> tuple[list[str], list[Any]]:
    """Return a different name for each survey."""
    if isinstance(surveys, Mapping):
        names = [str(name) for name in surveys]
        surveys = list(surveys.values())
    elif isinstance(surveys, Sequence) and not isinstance(
        surveys, str
    ):
        surveys = list(surveys)
        names = [
            Path(survey).stem
            if isinstance(survey, (str, Path))
            else f"survey {i}"
            for i, survey in enumerate(surveys, 1)
        ]
    else:
        raise ValidationError(
            "Give the surveys as a list, or as a dict with the dates."
        )
    if len(surveys) < 2:
        raise ValidationError(
            "At least 2 surveys are needed to see a change, got "
            f"{len(surveys)}."
        )
    taken = {"x", "depth", "elevation"}
    if len(set(names)) < len(names) or taken & set(names):
        raise ValidationError(
            f"Each date needs its own name, got {names}. Give a dict "
            "such as {'March': file_1, 'June': file_2}."
        )
    return names, surveys


def _read(
    survey: SurveyLike | ElectricalSurvey,
    topography: SurveyLike | None,
    columns: Mapping[str, str] | None,
    sheet: str | int | None,
) -> ElectricalSurvey:
    if not isinstance(survey, ElectricalSurvey):
        return read_ert(
            survey,
            topography=topography,
            columns=columns,
            sheet=sheet,
        )
    if topography is not None:
        raise ValidationError(
            "This survey has its own topography. Give it to read_ert "
            "instead."
        )
    return survey


def _same(
    first: ElectricalSurvey, other: ElectricalSurvey
) -> tuple[NDArray, NDArray]:
    """Return the rows of the measurements that both surveys have."""
    if "resistivity" not in other.data:
        raise SurveyError("One of the surveys has no measurements.")
    tables = []
    for survey in (first, other):
        place = survey.electrodes["x"].to_numpy().round(2)
        rows = survey.data[list(POLES)].to_numpy()
        table = pd.DataFrame(
            np.where(rows == FAR, np.inf, place[rows]),
            columns=list(POLES),
        )
        names = list(POLES)
        if first.buried or other.buried:
            under = np.append(survey.depth, 0.0).round(2)
            table[list(DEPTHS)] = under[rows]
            names += DEPTHS
        if first.beside or other.beside:
            aside = np.append(survey.aside, 0.0).round(2)
            table[list(ASIDE)] = aside[rows]
            names += ASIDE
        table["row"] = np.arange(len(table))
        good = (survey.data["resistivity"] > 0).to_numpy()
        tables.append(table[good].drop_duplicates(names))
    both = tables[0].merge(tables[1], on=names)
    return both["row_x"].to_numpy(), both["row_y"].to_numpy()


def _effect(
    found: SmoothInversion, error: float, links: NDArray
) -> NDArray:
    """Return the change that the errors alone give to each block."""
    slope = found.change * np.sqrt(found.weight)[:, None] / error
    rough = links.T @ links
    rough /= np.trace(rough) / len(rough)
    known = slope.T @ slope + found.amount * rough
    known[np.diag_indices_from(known)] += 1e-4 * found.amount
    spread = np.linalg.solve(known, slope.T)
    return np.sqrt((spread**2).sum(axis=1))
