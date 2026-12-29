from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.registry import Reference, register
from ...api.typing import ArrayLike, NDArray, Stations, SurveyLike
from ...compat.sklearn import POSITIVE
from ...decorators import with_docs
from ...exceptions import SurveyError
from ...inversion import (
    Physics,
    SmoothInversion,
    Tuning,
    from_size,
    invert_smooth,
    to_size,
)
from ...survey import ElectricalSurvey
from ..ert import ERT
from ..ert._blocks import true_places
from ._ore import OreIndicators

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..ert._settings import SettingsLike

_UNITS = {"chargeability": "mV/V", "phase": "mrad"}
# Usual error when none is given, as a part of the middle value.
_ERROR = 0.1
# A measurement with less weight than this does not fit the others.
_DOUBT = 0.5
#: A body is this much stronger than the middle of the section, and a
#: conductor this much less resistive.
_STRONG, _CONDUCTOR = 4, 8
#: Nothing measured supports a block this many times stronger than
#: the strongest good measurement.
_EXTREME = 5
_ENDS = "ip_low", "ip_median", "ip_high"


@register(
    "ip.inversion",
    summary="Chargeability or phase section",
    status="experimental",
    assumptions=(
        "The polarization is weak, so it does not change the paths "
        "of the current. The ground never has a polarization of the "
        "wrong sign."
    ),
    reference=Reference(
        authors=("Oldenburg, D. W.", "Li, Y."),
        year=1994,
        title="Inversion of induced polarization data",
        journal="Geophysics",
        volume="59",
        pages="1327-1341",
        doi="10.1190/1.1443692",
    ),
)
@with_docs(SHARED_DOCS)
class IP(OreIndicators, ERT):
    """Find the resistivity and the polarization of a section.

    It first finds the resistivity as :class:`~watex.ERT` does, then
    the polarization that explains the chargeability (time domain) or
    the phase (frequency domain) of the survey.

    Clay and salt water both have a low resistivity, but only clay
    is clearly polarized: ``normalized`` separates them. In a
    landfill, leachate is often polarized too: see
    :class:`~watex.TargetSection`.

    Parameters
    ----------
    style : {"smooth", "blocky"}, default="smooth"
        ``"smooth"`` for gradual changes. ``"blocky"`` for sharp
        limits.
    robust : bool, default=True
        Give less weight to measurements that do not fit the others.
    error : float, default=0.03
        Usual error of the resistivity, as a part of its value. The
        errors of the file are used where they are larger.
    ip_error : float, optional
        Usual error of the chargeability (mV/V) or of the phase
        (mrad). By default, a tenth of its middle value. The errors of
        the survey (``chargeability_error``) are used where they are
        larger.
    flatness : float, default=1.0
        More than 1 for horizontal layers, less than 1 for vertical
        structures.
    depth : float, optional
        Depth of the section (m). By default, 1.5 times the deepest
        measurement.
    max_iter : int, default=10
        Largest number of iterations.
    settings : SectionSettings, dict or path-like, optional
        Finer settings: the blocks, the hills, known zones, a fast
        inversion. See :class:`~watex.SectionSettings`.
    %(solver)s
    %(verbose)s

    Attributes
    ----------
    section_ : DataFrame
        As in :class:`~watex.ERT`, with two more columns:
        ``chargeability`` (mV/V) or ``phase`` (mrad, negative), and
        ``normalized``: the polarization divided by the resistivity
        (mS/m).
    ip_ : {"chargeability", "phase"}
        What was measured.
    ip_misfit_ : float
        Usual difference between the data and the section, in the
        unit of the data. Doubtful measurements count less.
    n_ip_doubtful_ : int
        Polarizations that do not fit the others and count less.
    ip_predicted_ : ndarray
        Chargeability or phase that the section gives.
    ip_sections_ : ndarray of shape (n_sections, n_blocks)
        After :meth:`~watex.ERT.explore`: many polarizations that
        explain the data. Each row was found with the resistivity of
        the same row of ``sections_``, so the intervals hold the
        error of the resistivity too, and the two rows together are
        one possible ground.
        ``section_`` then has ``ip_low``, ``ip_median`` and
        ``ip_high`` too, from the least to the most polarized.
    misfit_, abs_error_, n_data_, n_doubtful_, n_iter_
        For the resistivity, as in :class:`~watex.ERT`.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=16)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> part = mesh.fill(5)
    >>> part[mesh.box(x=(30, 50), depth=(3, 12))] = 80
    >>> ground = wx.Ground2D(mesh, 100, chargeability=part)
    >>> line = ground.simulate(plan, random_state=0)
    >>> ip = wx.IP().fit(line)
    >>> best = ip.section_["chargeability"].idxmax()
    >>> bool(30 < ip.section_["x"][best] < 50)
    True
    """

    _kind = "Induced polarization"
    _results = {
        "misfit": "%",
        "abs_error": "%",
        "ip_misfit": "",
        "n_data": "",
        "n_doubtful": "",
        "n_ip_doubtful": "",
        "n_iter": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **ERT._parameter_constraints,
        "ip_error": [*POSITIVE, None],
    }

    def __init__(
        self,
        *,
        style: str = "smooth",
        robust: bool = True,
        error: float = 0.03,
        ip_error: float | None = None,
        flatness: float = 1.0,
        depth: float | None = None,
        max_iter: int = 10,
        settings: SettingsLike = None,
        solver: str = "watex",
        verbose: int | bool | None = None,
    ) -> None:
        super().__init__(
            style=style,
            robust=robust,
            error=error,
            flatness=flatness,
            depth=depth,
            max_iter=max_iter,
            settings=settings,
            solver=solver,
            verbose=verbose,
        )
        self.ip_error = ip_error

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike | ElectricalSurvey,
        *,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> IP:
        """Find the section.

        Parameters
        ----------
        data : ElectricalSurvey, str, path-like or DataFrame
            The survey, or a file that :func:`~watex.read_ert` reads.
            It needs a ``chargeability`` or a ``phase``.
        topography : str, path-like or DataFrame, optional
            A table with ``x`` and ``elevation`` (m).
        %(columns)s
        %(sheet)s

        Returns
        -------
        IP
            The fitted object.
        """
        log, converged, change = self._find(
            data, topography, columns, sheet
        )
        self._polarize(change, log)
        self._warn(converged)
        return self._finish(log)

    def _check_survey(self, survey: ElectricalSurvey) -> None:
        super()._check_survey(survey)
        kinds = [name for name in _UNITS if name in survey.data]
        if not kinds:
            raise SurveyError(
                "This survey has no chargeability and no phase. Use "
                "ERT for the resistivity only, or name the column "
                "with columns={'your column': 'chargeability'}."
            )
        self.ip_ = kinds[0]

    def _polarize(self, change: NDArray, log: list[str]) -> None:
        """Find the polarization of each block."""
        measured = self.survey_.data[self.ip_].to_numpy()
        observed = to_size(measured, self.ip_)
        known = np.zeros(len(observed))
        if f"{self.ip_}_error" in self.survey_.data:
            known = self.survey_.data[f"{self.ip_}_error"].to_numpy()
            known = np.nan_to_num(known) / 1000
        wrong = (observed < -2 * known).mean()
        if wrong > 0.05:
            log.append(
                f"{wrong:.0%} of the {self.ip_} values have the sign "
                "of a ground without polarization. A few can be real "
                "near the surface. Many are noise or coupling "
                "between the cables."
            )
        # The poor values say little about the usual one.
        middle = np.median(observed[known <= np.median(known)])
        if middle <= 0:
            raise SurveyError(
                f"Most {self.ip_} values have the wrong sign for a "
                "polarized ground. Check the sign in the file."
            )
        if self.ip_error is None:
            size = _ERROR * middle
        else:
            size = self.ip_error / 1000

        error = np.maximum(size, known)
        self._change, self._ip_error = change, error
        convert = (
            _chargeability_size
            if self.ip_ == "chargeability"
            else _phase_size
        )
        rules = find_rules(self, convert, log)
        self._known_ip = rules.get("known")
        found = invert_polarization(
            change,
            observed,
            error=error,
            links=self.blocks_.links,
            start=np.full(change.shape[1], np.log(middle)),
            robust=self.robust,
            max_iter=2 * self.max_iter,
            **rules,
        )
        value = from_size(np.exp(found.model), self.ip_)
        self.section_[self.ip_] = value
        strength = (
            value
            if self.ip_ == "chargeability"
            else 1000 * np.sin(-value / 1000)
        )
        self.section_["normalized"] = (
            strength / self.section_["resistivity"]
        )
        # Limits that are given already answer the question.
        if not any(z.sharp for z in self.settings_.zones):
            columns = len(self.blocks_.x) - 1
            _warn_under_conductor(self.section_, value, columns, log)
        fair = (found.weight >= _DOUBT) & (observed > 3 * error)
        _warn_extreme(value, observed[fair], self.ip_, log)
        self.ip_predicted_ = from_size(found.predicted, self.ip_)
        self.ip_weight_ = found.weight
        self.ip_misfit_ = float(
            np.sqrt(
                np.average(
                    (self.ip_predicted_ - measured) ** 2,
                    weights=found.weight * (size / error) ** 2,
                )
            )
        )
        self.n_ip_doubtful_ = int((found.weight < _DOUBT).sum())
        if self.n_ip_doubtful_ > 0.1 * len(measured):
            part = self.n_ip_doubtful_ / len(measured)
            log.append(
                f"{part:.0%} of the {self.ip_} values do not fit the "
                "others. Look at them with plot('ip_misfit')."
            )

    def _explore(
        self, count: int, random: np.random.Generator
    ) -> None:
        super()._explore(count, random)
        change = self._change
        observed = to_size(
            self.survey_.data[self.ip_].to_numpy(), self.ip_
        )
        best = to_size(self.section_[self.ip_].to_numpy(), self.ip_)
        nothing = (np.array([], dtype=int), np.array([]), np.array([]))
        held, value, doubt = self._known_ip or nothing
        rows = np.eye(change.shape[1])[held]

        def explain(change: NDArray) -> Physics:
            def predict(model: NDArray) -> NDArray:
                return np.append(change @ np.exp(model), model[held])

            def derive(model: NDArray) -> tuple[NDArray, NDArray]:
                seen, part = _along(change, model)
                return (
                    np.append(seen, model[held]),
                    np.vstack([part, rows]),
                )

            return predict, derive

        # Where the current goes depends on the resistivity, which is
        # not sure. So each polarization has its own resistivity, in
        # any order: a smooth one does not go with a smooth one.
        order = random.permutation(count)
        cell = self.blocks_.cell

        def vary(number: int) -> Physics:
            rho = self.sections_[order[number]]
            return explain(
                self._solver.sensitivity(rho[cell], cell)[1]
            )

        found = self._sample(
            *explain(change),
            np.append(observed, value),
            model=np.log(np.maximum(best, 1e-9)),
            usual=float(np.log(np.median(observed))),
            error=np.append(self._ip_error, doubt),
            weight=np.append(self.ip_weight_, np.ones(len(held))),
            count=count,
            random=random,
            vary=vary,
        )
        # Each row goes with the same row of `sections_`.
        size = np.exp(found.models)[np.argsort(order)]
        self.ip_sections_ = from_size(size, self.ip_)
        self._spans[self.ip_] = found.span
        for name, level in zip(_ENDS, found.span, strict=True):
            self.section_[name] = from_size(
                np.percentile(size, level, axis=0), self.ip_
            )

    def _explored(self) -> dict[str, NDArray]:
        known = super()._explored()
        return {**known, self.ip_: self.ip_sections_}

    def _views(self, frequency: float | None = None) -> dict:
        """Return what can be drawn, by name."""
        from ._plot import views

        return views(self)

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str | Sequence[str] = "ip",
        ax: Axes | Sequence[Axes] | None = None,
        *,
        levels: ArrayLike | None = None,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes | Figure:
        """Draw the section and the measurements.

        Parameters
        ----------
        kind : str or list of str, default="ip"
            ``"ip"`` for the chargeability or the phase of the ground;
            ``"measured"`` or ``"calculated"`` for its apparent
            value; ``"normalized"``; or ``"ip_misfit"``. ``"ore"``
            and ``"metal_factor"``: see :meth:`ore_indicators`. For the
            resistivity: ``"section"``, ``"measured_resistivity"``,
            ``"calculated_resistivity"``, ``"misfit"`` and
            ``"coverage"``. After :meth:`~watex.ERT.explore`:
            ``"ip_low"``, ``"ip_median"`` and ``"ip_high"``, and those
            of :class:`~watex.ERT`. Give a list to draw several of
            them in one figure, such as ``["section", "ip"]``.
            ``"all"`` draws the measured, the calculated and the
            ground.
        ax : matplotlib Axes or sequence of them, optional
            Axes to draw on, one for each view. New ones are created
            by default.
        %(levels)s
        title : str, optional
            Name of the line. By default, that of the file.
        %(stations)s

        Returns
        -------
        matplotlib Axes for one view, Figure for several
        """
        from ..ert._plot import draw_views
        from . import _plot

        self._check_fitted()
        return draw_views(
            self,
            self._views(),
            _plot.ALL,
            kind,
            ax,
            levels,
            title,
            stations,
        )


def invert_polarization(
    change: NDArray,
    observed: NDArray,
    *,
    error: NDArray,
    links: NDArray,
    start: NDArray,
    robust: bool,
    blocky: bool,
    max_iter: int,
    amount: float | None = None,
    stage: str = "polarization",
    scale: float = 1.0,
    bounds: tuple[float, float] | None = None,
    known: tuple[NDArray, NDArray, NDArray] | None = None,
) -> SmoothInversion:
    """Find the polarization of the blocks, which is never negative.

    ``change`` has the derivatives of the resistivity: they say how
    much each block counts in each measurement. The model and
    ``start`` are logarithms, which keeps the right sign.
    ``scale``, ``bounds`` and ``known`` come from :func:`find_rules`.
    """
    count = len(observed)
    held, value, doubt = known or (np.array([], dtype=int),) * 3
    rows = np.eye(len(start))[held]
    if bounds is not None:
        start = np.clip(start, *bounds)

    def predict(model: NDArray) -> NDArray:
        return np.append(change @ np.exp(model), model[held])

    def derive(model: NDArray) -> tuple[NDArray, NDArray]:
        seen, part = _along(change, model)
        return np.append(seen, model[held]), np.vstack([part, rows])

    found = invert_smooth(
        predict,
        derive,
        np.append(observed, value),
        error=np.append(error, doubt),
        links=links,
        start=start,
        robust=robust,
        blocky=blocky,
        max_iter=max_iter,
        amount=amount,
        stage=stage,
        tuning=Tuning(n_known=len(held), scale=scale, bounds=bounds),
    )
    # The known values are not measurements.
    return replace(
        found,
        predicted=found.predicted[:count],
        weight=found.weight[:count],
        change=found.change[:count],
    )


def find_rules(
    ert: ERT, to_size: Callable[[Any], NDArray], log: list[str]
) -> dict[str, Any]:
    """Return what the settings say about the polarization.

    ``to_size`` turns a chargeability or the size of a phase into the
    unit of the inversion.
    """
    settings = ert.settings_
    style = settings.ip_style or ert.style
    out: dict[str, Any] = {
        "blocky": style != "smooth",
        "scale": settings.ip_smoothing,
    }
    if settings.ip_bounds is not None:
        low, high = settings.ip_bounds
        # A logarithm can not be that of 0.
        low = max(low, 1e-6 * high)
        out["bounds"] = tuple(np.log(to_size(np.array([low, high]))))
    place = true_places(ert.blocks_, ert.mesh_)
    value = np.full(len(place[0]), np.nan)
    error = value.copy()
    for zone in settings.zones:
        if zone.polarization is None:
            continue
        inside = zone.contains(*place)
        value[inside] = np.log(to_size(np.array(zone.polarization)))
        error[inside] = np.log1p(zone.error)
    held = np.flatnonzero(np.isfinite(value))
    if held.size:
        out["known"] = held, value[held], error[held]
        log.append(
            f"The polarization of {held.size} blocks is known, and "
            "stays near its value."
        )
    return out


def _along(change: NDArray, model: NDArray) -> tuple[NDArray, NDArray]:
    """Return the polarizations measured, and their derivatives."""
    part = change * np.exp(model)
    return part.sum(axis=1), part


def _warn_extreme(
    value: NDArray, good: NDArray, kind: str, log: list[str]
) -> None:
    """Say it when a block is far stronger than all the good data."""
    if not good.size:
        return
    most = abs(float(from_size(good.max(), kind)))
    top = float(np.abs(value).max())
    if top > _EXTREME * most:
        log.append(
            f"The section reaches {top:.3g} {_UNITS[kind]}, and the "
            f"strongest good measurement has {most:.3g}. Such values "
            "often come from noise. Give the highest one that you "
            f"expect, such as settings={{'ip_bounds': (0, "
            f"{2 * most:.2g})}}, and see if the misfit changes."
        )


def _warn_under_conductor(
    section: pd.DataFrame,
    value: NDArray,
    columns: int,
    log: list[str],
) -> None:
    """Say it when the strongest polarization is under a conductor.

    The current stays in a conductor, so the data hardly see what is
    in it or under it. A massive ore then seems to be too deep.
    """
    size = np.abs(np.asarray(value))
    top = int(np.argmax(size))
    # A place that is hardly stronger than the rest is no body.
    if size[top] < _STRONG * np.median(size):
        return
    x, depth = section["x"].to_numpy(), section["depth"].to_numpy()
    rho = section["resistivity"].to_numpy()
    # A cover or a wet layer is on the whole line: only a body that is
    # more conductive than the rest of its depth counts.
    rows = rho.reshape(-1, columns)
    usual = np.median(rows, axis=1, keepdims=True)
    local = (rows * _CONDUCTOR < usual).ravel()
    above = np.isclose(x, x[top]) & (depth < depth[top]) & local
    if above.any():
        least = rho[above].min()
        log.append(
            "The strongest polarization is under a conductor of "
            f"{least:.3g} ohm.m, near x = {x[top]:.4g} m. Its depth "
            "is not sure: the conductor itself can be the polarized "
            "body. "
            "If a borehole shows its limits, give them with a sharp "
            "KnownZone."
        )


def _chargeability_size(value: NDArray) -> NDArray:
    return to_size(value, "chargeability")


def _phase_size(value: NDArray) -> NDArray:
    return np.asarray(value) / 1000
