from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.registry import Reference, register
from ...api.typing import ArrayLike, NDArray, Stations, SurveyLike
from ...compat.sklearn import POSITIVE
from ...decorators import with_docs
from ...exceptions import SurveyError, ValidationError
from ...io import read_sip
from ...survey import SpectralSurvey
from ..ert import ERT
from ..ert._plot import _visible
from ..ip._ore import OreIndicators
from ..ip._section import find_rules, invert_polarization
from ._cells import fit_cells

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..ert._settings import SettingsLike

# More measurements than this repeat each other, and are slow.
_MANY = 5000
# A Cole-Cole model has three unknowns in the phase.
_ENOUGH = 4
# Phases of a section are not known better than this part of them.
_PART = 0.05


@register(
    "sip.inversion",
    summary="Resistivity, phase spectrum and Cole-Cole sections",
    status="experimental",
    assumptions=(
        "The polarization is weak, so it does not change the paths "
        "of the current. Each block has one relaxation."
    ),
    reference=Reference(
        authors=("Kemna, Andreas", "Binley, Andrew", "others"),
        year=2012,
        title=(
            "An overview of the spectral induced polarization method "
            "for near-surface applications"
        ),
        journal="Near Surface Geophysics",
        volume="10",
        pages="453-468",
        doi="10.3997/1873-0604.2012027",
    ),
)
@with_docs(SHARED_DOCS)
class SIP(OreIndicators, ERT):
    """Find the polarization spectrum of each block of a section.

    It finds the resistivity as :class:`~watex.ERT` does, then the
    phase at each frequency, then the Cole-Cole parameters of each
    block. The frequencies share one reference section, so that a
    difference between them comes from the data.

    A relaxation time needs a wide band, usually more than two
    decades. ``known`` tells where the data really give it.

    Parameters
    ----------
    style : {"smooth", "blocky"}, default="smooth"
        ``"smooth"`` for gradual changes. ``"blocky"`` for sharp
        limits.
    robust : bool, default=True
        Give less weight to measurements that do not fit the others.
    error : float, default=0.03
        Usual error of the resistivity, as a part of its value.
    phase_error : float, default=1.0
        Smallest error of a phase (mrad). Measurements that jump from
        one frequency to the next get a larger one.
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
        As in :class:`~watex.ERT`, with ``phase``, the middle one of
        all the frequencies (mrad); ``normalized``, its quadrature
        conductivity (mS/m); and with 4 frequencies or more, the
        Cole-Cole ``chargeability`` (0 to 1), ``relaxation_time``
        (s), ``frequency_exponent``, ``known`` and ``relaxation``.
        The last one is ``"short"`` or ``"long"`` when all the good
        times are on one side of ``relaxation_middle_``,
        ``"middle"`` when the time is known and close to it, and
        ``"unknown"`` otherwise.
    phases_ : DataFrame
        Phase of each block (rows) at each frequency (columns), in
        mrad.
    frequency_ : ndarray
        The frequencies (Hz).
    spectral_survey_ : SpectralSurvey
        The measurements used.
    phase_predicted_ : ndarray of shape (n_data, n_frequencies)
        Apparent phases that the section gives (mrad).
    phase_misfit_ : float
        Usual difference between measured and calculated phases
        (mrad). Doubtful measurements count less.
    relaxation_ : DataFrame
        One row for each block: the Cole-Cole parameters, and
        ``low`` and ``high``, the shortest and the longest relaxation
        time that explain its phases (s).
    relaxation_middle_ : float
        Relaxation time whose peak is in the middle of the
        frequencies (s).
    known_ : float
        Part of the blocks that are drawn whose relaxation time is
        known.
    misfit_, abs_error_, n_data_, n_doubtful_, n_iter_
        For the resistivity, as in :class:`~watex.ERT`.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=16)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> m = mesh.fill(0.02)
    >>> m[mesh.box(x=(30, 50), depth=(3, 12))] = 0.2
    >>> ground = wx.SpectralGround2D(mesh, 100, m, 0.1)
    >>> line = ground.simulate(
    ...     plan, [0.1, 0.3, 1, 3, 10, 30], random_state=0
    ... )
    >>> sip = wx.SIP().fit(line)
    >>> best = sip.section_["phase"].idxmin()
    >>> bool(30 < sip.section_["x"][best] < 50)
    True
    """

    _kind = "Spectral induced polarization"
    _reader = staticmethod(read_sip)
    _results = {
        "misfit": "%",
        "abs_error": "%",
        "phase_misfit": "mrad",
        "known": "",
        "n_data": "",
        "n_doubtful": "",
        "n_iter": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **ERT._parameter_constraints,
        "phase_error": POSITIVE,
    }

    def __init__(
        self,
        *,
        style: str = "smooth",
        robust: bool = True,
        error: float = 0.03,
        phase_error: float = 1.0,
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
        self.phase_error = phase_error

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike | Sequence | Mapping | SpectralSurvey,
        *,
        topography: SurveyLike | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SIP:
        """Find the sections.

        Parameters
        ----------
        data : SpectralSurvey, str, list, mapping or DataFrame
            The survey, or what :func:`~watex.read_sip` reads, such as
            ``"L22_F*.dat"``.
        topography : str, path-like or DataFrame, optional
            A table with ``x`` and ``elevation`` (m).
        %(columns)s
        %(sheet)s

        Returns
        -------
        SIP
            The fitted object.
        """
        if not isinstance(data, SpectralSurvey):
            data = read_sip(
                data,
                topography=topography,
                columns=columns,
                sheet=sheet,
            )
        elif topography is not None:
            raise ValidationError(
                "This survey has its own topography. Give it to "
                "read_sip instead."
            )
        survey, notes = _usable(data)
        first = survey.surveys[0]
        first.log = [*survey.log, *notes]
        log, converged, change = self._find(first, None, None, None)
        self.spectral_survey_ = survey
        self.frequency_ = survey.frequency
        self._find_phases(change, log)
        self._find_relaxation(log)
        self._warn(converged)
        return self._finish(log)

    def _find_phases(self, change: NDArray, log: list[str]) -> None:
        survey = self.spectral_survey_
        size = -survey.phase
        known = survey.phase_error
        if known is None:
            error = np.hypot(self.phase_error, _scatter(survey))
            middle, best = np.median(size, axis=1), error
            error = np.broadcast_to(error[:, None], size.shape)
        else:
            error = np.hypot(self.phase_error, known)
            middle = np.average(size, axis=1, weights=error**-2)
            best = error.min(axis=1)
        usual = float(np.median(middle))
        if usual <= 0:
            raise SurveyError(
                "Most phases have the wrong sign for a polarized "
                "ground. Check the sign in the files."
            )
        self._compare_with_amplitude(middle, log)
        options = {
            "links": self.blocks_.links,
            "robust": self.robust,
            "max_iter": 2 * self.max_iter,
            # The phases are already in mrad.
            **find_rules(self, np.asarray, log),
        }
        # The middle phase is not changed by one bad frequency.
        shared = invert_polarization(
            change,
            middle,
            error=best,
            start=np.full(change.shape[1], np.log(usual)),
            stage="shared phase",
            **options,
        )
        phases, predicted, weights = [], [], []
        for f, seen, spread in zip(
            self.frequency_, size.T, error.T, strict=True
        ):
            found = invert_polarization(
                change,
                seen,
                error=spread,
                start=shared.model,
                amount=shared.amount,
                stage=f"phase at {f:.3g} Hz",
                **options,
            )
            phases.append(-np.exp(found.model))
            predicted.append(-found.predicted)
            weights.append(found.weight / spread**2)
        self.phases_ = pd.DataFrame(
            np.column_stack(phases), columns=self.frequency_
        )
        self.phase_predicted_ = np.column_stack(predicted)
        self.phase_misfit_ = float(
            np.sqrt(
                np.average(
                    (self.phase_predicted_ - survey.phase) ** 2,
                    weights=np.column_stack(weights),
                )
            )
        )
        phase = -np.exp(shared.model)
        self.section_["phase"] = phase
        self.section_["normalized"] = (
            1000 * np.sin(-phase / 1000) / self.section_["resistivity"]
        )

    def _compare_with_amplitude(
        self, middle: NDArray, log: list[str]
    ) -> None:
        """Say if the phases come from the ground."""
        survey = self.spectral_survey_
        away = np.abs(-survey.expected_phase() - middle)
        usual, typical = np.median(away), np.median(middle)
        if usual > max(0.5 * typical, 2 * self.phase_error):
            log.append(
                "The phases do not agree with the change of the "
                f"amplitude between frequencies (usual difference "
                f"{usual:.1f} mrad). Either the amplitudes are not "
                "precise enough to tell, or the phases come from the "
                "coupling between the cables."
            )
        else:
            log.append(
                "The phases agree with the change of the amplitude "
                f"between frequencies, within {usual:.1f} mrad for "
                "half of the measurements. So most of the phase "
                "comes from the ground."
            )

    def _find_relaxation(self, log: list[str]) -> None:
        self.known_ = 0.0
        if len(self.frequency_) < _ENOUGH:
            log.append(
                f"{len(self.frequency_)} frequencies are not enough "
                f"for a relaxation time. At least {_ENOUGH} are "
                "needed."
            )
            return
        phase = self.phases_.to_numpy()
        # A strong zone leaves small errors around it, so a weak phase
        # is not known better than the misfit.
        least = max(self.phase_error, self.phase_misfit_)
        error = np.hypot(least, _PART * phase)
        found = fit_cells(self.frequency_, phase, error)
        # Deeper blocks only repeat what is above them.
        shown = _visible(self)
        found["known"] &= shown
        for name in (
            "chargeability",
            "relaxation_time",
            "frequency_exponent",
            "known",
        ):
            self.section_[name] = found[name].to_numpy()
        self.relaxation_ = found
        # A band too narrow for the time itself can still show on
        # which side of it the peak is.
        ends = self.frequency_[[0, -1]]
        middle = float(1 / (2 * np.pi * np.sqrt(ends.prod())))
        self.relaxation_middle_ = middle
        self.section_["relaxation"] = np.select(
            [
                shown & (found["high"] < middle),
                shown & (found["low"] > middle),
                found["known"],
            ],
            ["short", "long", "middle"],
            "unknown",
        )
        self.known_ = float(found["known"][shown].mean())
        if self.known_ < 0.05:
            band = np.log10(self.frequency_[-1] / self.frequency_[0])
            log.append(
                "The relaxation time is not known in "
                f"{1 - self.known_:.0%} of the blocks. The "
                f"frequencies cover {band:.1f} decade(s). Use the "
                "phase, and not the Cole-Cole parameters."
            )

    def _source(self) -> Any:
        return self.spectral_survey_

    def _views(self, frequency: float | None = None) -> dict:
        """Return what can be drawn, by name."""
        from ._plot import views

        return views(self, frequency)

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str | Sequence[str] = "phase",
        ax: Axes | Sequence[Axes] | None = None,
        *,
        frequency: float | None = None,
        levels: ArrayLike | None = None,
        title: str | None = None,
        stations: Stations = False,
    ) -> Axes | Figure:
        """Draw the sections and the measurements.

        Parameters
        ----------
        kind : str or list of str, default="phase"
            ``"phase"`` for the ground; ``"measured"`` or
            ``"calculated"`` for the apparent phase; ``"normalized"``
            for the quadrature conductivity; ``"ore"`` and
            ``"metal_factor"``, see :meth:`ore_indicators`;
            ``"relaxation"``, where the time is short or long for
            the frequencies; ``"relaxation_time"``,
            ``"chargeability"`` or ``"frequency_exponent"``, only
            where the relaxation time is known. For the resistivity:
            ``"section"``, ``"measured_resistivity"``,
            ``"calculated_resistivity"``, ``"misfit"`` and
            ``"coverage"``. Give a list to draw several of them in
            one figure. ``"all"`` draws the measured, the calculated
            and the ground.
        ax : matplotlib Axes or sequence of them, optional
            Axes to draw on, one for each view. New ones are created
            by default.
        frequency : float, optional
            Draw the phases at the nearest frequency (Hz). By default,
            their middle value over all the frequencies.
        %(levels)s
        title : str, optional
            Name of the line.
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
            self._views(frequency),
            _plot.ALL,
            kind,
            ax,
            levels,
            title,
            stations,
        )

    def spectrum(self, x: float, depth: float) -> pd.DataFrame:
        """Return the spectrum of the block at one place.

        Parameters
        ----------
        x, depth : float
            Position on the line and depth (m).

        Returns
        -------
        DataFrame
            ``frequency``, ``resistivity`` (ohm.m) and ``phase``
            (mrad), as :class:`~watex.petrophysics.ColeCole` needs.
        """
        self._check_fitted()
        table = self.section_
        away = np.hypot(table["x"] - x, table["depth"] - depth)
        row = away.idxmin()
        return pd.DataFrame(
            {
                "frequency": self.frequency_,
                "resistivity": table["resistivity"][row],
                "phase": self.phases_.loc[row].to_numpy(),
            }
        )

    @with_docs(SHARED_DOCS)
    def plot_spectrum(
        self, x: float, depth: float, ax: Axes | None = None
    ) -> Axes:
        """Draw the phase against the frequency at one place.

        Parameters
        ----------
        x, depth : float
            Position on the line and depth (m).
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_spectrum

        return plot_spectrum(self, x, depth, ax)


def _usable(
    survey: SpectralSurvey,
) -> tuple[SpectralSurvey, list[str]]:
    """Remove what an inversion can not use, at all frequencies."""
    log = []
    good = np.all(
        [s.data["resistivity"] > 0 for s in survey.surveys], axis=0
    )
    if not good.all():
        log.append(
            f"{(~good).sum()} measurement(s) with a negative or zero "
            "resistivity were left out."
        )
        survey = survey.select(good)
    if len(survey) > _MANY:
        every = len(survey)
        survey = survey.independent()
        log.append(
            f"{len(survey)} of the {every} measurements were used. "
            "The others are sums of these."
        )
    return survey, log


def _scatter(survey: SpectralSurvey) -> NDArray:
    """Return how much each phase jumps between frequencies (mrad).

    A spectrum is smooth, so a parabola explains a few frequencies,
    and a curve of degree 4 a wide band. The rest is noise.
    """
    band = np.log(survey.frequency)
    count = min(4, len(band) // 2)
    if len(band) < 3:
        return np.zeros(len(survey))
    base = np.linalg.qr(np.vander(band - band.mean(), count + 1))[0]
    phase = survey.phase
    left = phase - phase @ base @ base.T
    free = len(band) - count - 1
    return np.sqrt((left**2).sum(axis=1) / free)
