from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ...api.docs import SHARED_DOCS
from ...api.registry import Reference, register
from ...api.typing import ArrayLike, NDArray, Stations, SurveyLike
from ...compat.sklearn import POSITIVE
from ...decorators import with_docs
from ...exceptions import SurveyError
from ...inversion import SmoothInversion, invert_smooth
from ...survey import ElectricalSurvey
from ..ert import ERT

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..ert._settings import SettingsLike

_UNITS = {"chargeability": "mV/V", "phase": "mrad"}
# Usual error when none is given, as a part of the middle value.
_ERROR = 0.1
# A measurement with less weight than this does not fit the others.
_DOUBT = 0.5
_ENDS = {"ip_low": 5, "ip_median": 50, "ip_high": 95}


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
class IP(ERT):
    """Find the resistivity and the polarization of a section.

    It first finds the resistivity as :class:`~watex.ERT` does, then
    the polarization that explains the chargeability (time domain) or
    the phase (frequency domain) of the survey.

    Clay and salt water both have a low resistivity, but only clay
    is clearly polarized: ``normalized`` separates them.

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
        (mrad). By default, a tenth of its middle value.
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
        explain the data, for the resistivity of ``section_``. So
        their intervals leave out the error of the resistivity.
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
        observed = _to_size(measured, self.ip_)
        wrong = (observed < 0).mean()
        if wrong > 0.05:
            log.append(
                f"{wrong:.0%} of the {self.ip_} values have the sign "
                "of a ground without polarization. A few can be real "
                "near the surface. Many are noise or coupling "
                "between the cables."
            )
        middle = np.median(observed)
        if middle <= 0:
            raise SurveyError(
                f"Most {self.ip_} values have the wrong sign for a "
                "polarized ground. Check the sign in the file."
            )
        if self.ip_error is None:
            size = _ERROR * middle
        else:
            size = self.ip_error / 1000

        self._change, self._ip_error = change, size
        found = invert_polarization(
            change,
            observed,
            error=np.full(len(observed), size),
            links=self.blocks_.links,
            start=np.full(change.shape[1], np.log(middle)),
            robust=self.robust,
            blocky=self.style == "blocky",
            max_iter=2 * self.max_iter,
        )
        value = _from_size(np.exp(found.model), self.ip_)
        self.section_[self.ip_] = value
        strength = (
            value
            if self.ip_ == "chargeability"
            else 1000 * np.sin(-value / 1000)
        )
        self.section_["normalized"] = (
            strength / self.section_["resistivity"]
        )
        self.ip_predicted_ = _from_size(found.predicted, self.ip_)
        self.ip_weight_ = found.weight
        self.ip_misfit_ = float(
            np.sqrt(
                np.average(
                    (self.ip_predicted_ - measured) ** 2,
                    weights=found.weight,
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
        observed = _to_size(
            self.survey_.data[self.ip_].to_numpy(), self.ip_
        )
        best = _to_size(self.section_[self.ip_].to_numpy(), self.ip_)
        found = self._sample(
            lambda model: change @ np.exp(model),
            lambda model: _along(change, model),
            observed,
            model=np.log(np.maximum(best, 1e-9)),
            usual=float(np.log(np.median(observed))),
            error=np.full(len(observed), self._ip_error),
            weight=self.ip_weight_,
            count=count,
            random=random,
        )
        # From the least to the most polarized.
        size = np.exp(found.models)
        self.ip_sections_ = _from_size(size, self.ip_)
        for name, level in _ENDS.items():
            self.section_[name] = _from_size(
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
            value; ``"normalized"``; or ``"ip_misfit"``. For the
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
) -> SmoothInversion:
    """Find the polarization of the blocks, which is never negative.

    ``change`` has the derivatives of the resistivity: they say how
    much each block counts in each measurement. The model and
    ``start`` are logarithms, which keeps the right sign.
    """

    def predict(model: NDArray) -> NDArray:
        return change @ np.exp(model)

    return invert_smooth(
        predict,
        lambda model: _along(change, model),
        observed,
        error=error,
        links=links,
        start=start,
        robust=robust,
        blocky=blocky,
        max_iter=max_iter,
        amount=amount,
        stage=stage,
    )


def _along(change: NDArray, model: NDArray) -> tuple[NDArray, NDArray]:
    """Return the polarizations measured, and their derivatives."""
    part = change * np.exp(model)
    return part.sum(axis=1), part


def _to_size(values: NDArray | float, kind: str) -> NDArray:
    """Return a positive size that adds up along the current.

    It is the change of the logarithm of the resistivity: its
    imaginary part for a phase, and that between a steady current and
    its first instant for a chargeability.
    """
    if kind == "phase":
        return -np.asarray(values) / 1000
    return -np.log1p(-np.minimum(values, 999) / 1000)


def _from_size(size: NDArray, kind: str) -> NDArray:
    if kind == "phase":
        return -1000 * size
    return -1000 * np.expm1(-size)
