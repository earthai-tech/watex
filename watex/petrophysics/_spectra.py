from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import check_series
from ._curve import _WIDE, CurveModel, Parameter

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_PELTON = Reference(
    authors=(
        "Pelton, W. H.",
        "Ward, S. H.",
        "Hallof, P. G.",
        "Sill, W. R.",
        "Nelson, P. H.",
    ),
    year=1978,
    title=(
        "Mineral discrimination and removal of inductive coupling "
        "with multifrequency IP"
    ),
    journal="Geophysics",
    volume="43",
    pages="588-609",
    doi="10.1190/1.1440839",
)
_FIANDACA = Reference(
    authors=(
        "Fiandaca, Gianluca",
        "Madsen, Line Meldgaard",
        "Maurya, Pradip Kumar",
    ),
    year=2018,
    title=(
        "Re-parameterisations of the Cole-Cole model for improved "
        "spectral inversion of induced polarization data"
    ),
    journal="Near Surface Geophysics",
    doi="10.3997/1873-0604.2017065",
)
_NORDSIEK = Reference(
    authors=("Nordsiek, Sven", "Weller, Andreas"),
    year=2008,
    title="A new approach to fitting induced-polarization spectra",
    journal="Geophysics",
    volume="73",
    doi="10.1190/1.2987412",
)

_DOCS = SHARED_DOCS | {
    "errors": """
        amplitude_error : float, default=0.01
            Relative error of the amplitude.
        phase_error : float, default=1.0
            Error of the phase (mrad).
        """,
    "spectrum": """
        frequency : array-like
            Frequencies (Hz).
        resistivity : array-like
            Complex resistivity (ohm.m), or its amplitude when
            ``phase`` is given.
        phase : array-like, optional
            Phase of the resistivity (mrad). A rock gives negative
            values. Some instruments change the sign, which is
            corrected here.
        """,
    "attributes": """
        misfit_ : float
            Usual difference between the data and the model, in units
            of the error. About 1 or less is a good fit.
        intervals_ : DataFrame
            ``value`` of each parameter, with the ``low`` and ``high``
            ends of its 95% interval.
        data_ : DataFrame
            The spectrum: frequency, amplitude and phase.
        fit_log_ : list of str
            What WATex decided, and what to check.
        """,
    "predict": """
        Return the complex resistivity of the model (ohm.m).

        Parameters
        ----------
        frequency : array-like
            Frequencies (Hz).
        """,
    "plot": """
        kind : {"phase", "amplitude"}, default="phase"
            What to draw against the frequency.
        """,
}


class _Spectrum(BaseSurveyModel):
    """What the models of a complex resistivity spectrum share."""

    amplitude_error: float
    phase_error: float

    def _read(
        self,
        frequency: ArrayLike,
        resistivity: Any,
        phase: ArrayLike | None,
        log: list[str],
    ) -> None:
        for name in ("amplitude_error", "phase_error"):
            if not getattr(self, name) > 0:
                raise ValidationError(f"`{name}` must be positive.")
        frequency = check_series(frequency, "frequency", positive=True)
        values = np.asarray(resistivity)
        if phase is None:
            if not np.iscomplexobj(values):
                raise ValidationError(
                    "`resistivity` must be complex. Or give its "
                    "amplitude, and its phase in mrad as `phase`."
                )
            amplitude, angle = np.abs(values), np.angle(values) * 1e3
        else:
            amplitude, angle = values, phase
        amplitude = check_series(
            amplitude, "resistivity", positive=True
        )
        angle = check_series(angle, "phase")
        if not len(frequency) == len(amplitude) == len(angle):
            raise SurveyError(
                "Frequency, resistivity and phase must have the same "
                "number of values."
            )
        if len(np.unique(frequency)) < 4:
            raise SurveyError(
                "A spectrum needs at least 4 frequencies."
            )
        if np.median(angle) > 0:
            angle = -angle
            log.append(
                "The sign of the phase was changed: the phase of the "
                "resistivity of a rock is negative."
            )
        frame = pd.DataFrame(
            {
                "frequency": frequency,
                "amplitude": amplitude,
                "phase": angle,
            }
        )
        self.data_ = frame.sort_values("frequency", ignore_index=True)

    def _shape(self, omega: NDArray) -> NDArray:
        """Return the complex resistivity at angular frequencies."""
        raise NotImplementedError

    @with_docs(_DOCS)
    def predict(self, frequency: ArrayLike) -> NDArray:
        """%(predict)s"""
        self._check_fitted()
        frequency = check_series(frequency, "frequency", positive=True)
        return self._shape(2 * np.pi * frequency)

    @with_docs(_DOCS)
    def plot(self, ax: Axes | None = None, *, kind: str = "phase"):
        """Draw the spectrum and the model.

        Parameters
        ----------
        %(ax)s
        %(plot)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_spectrum

        self._check_fitted()
        return plot_spectrum(self, ax, kind)


class _Relaxation(CurveModel, _Spectrum):
    """What the models of the Cole-Cole family share."""

    #: Number of relaxations.
    _terms: ClassVar[int] = 1
    #: Whether the relaxation has the exponent of Havriliak-Negami.
    _skewed: ClassVar[bool] = False

    def __init__(
        self,
        *,
        amplitude_error: float = 0.01,
        phase_error: float = 1.0,
        verbose: int | bool | None = None,
    ) -> None:
        self.amplitude_error = amplitude_error
        self.phase_error = phase_error
        self.verbose = verbose

    def _parameters(self) -> list[Parameter]:
        data = self.data_
        band = np.log(data["frequency"].iloc[[0, -1]].to_numpy())
        middle = float(np.exp(-band.mean()) / (2 * np.pi))
        out = [
            Parameter(
                "resistivity", float(data["amplitude"].iloc[0]), 1.0
            )
        ]
        for i in range(self._terms):
            end = f"_{i + 1}" if self._terms > 1 else ""
            out += [
                Parameter(f"chargeability{end}", 0.1, 2.0, True),
                Parameter(
                    f"relaxation_time{end}",
                    middle,
                    float(np.ptp(band)) / 2 + 2,
                ),
                Parameter(f"frequency_exponent{end}", 0.5, 1.5, True),
            ]
        if self._skewed:
            out.append(Parameter("asymmetry", 0.7, 1.5, True))
        return out

    def _starts(self) -> list[list[float]]:
        """Try relaxation times over the whole band."""
        data = self.data_
        first, last = data["frequency"].iloc[[0, -1]]
        count = 4 if self._terms > 1 else 3
        times = 1 / (2 * np.pi * np.geomspace(last, first, count))
        level = float(data["amplitude"].iloc[0])
        tail = [0.7] * self._skewed
        if self._terms == 1:
            return [
                [level, 0.1, t, c, *tail]
                for t in times
                for c in (0.3, 0.7)
            ]
        return [
            [level, 0.1, slow, 0.5, 0.1, fast, 0.5]
            for i, slow in enumerate(times)
            for fast in times[:i]
        ]

    def _response(self, omega: NDArray, values: NDArray) -> NDArray:
        total = np.ones(len(omega), dtype=complex)
        power = values[-1] if self._skewed else 1.0
        for i in range(self._terms):
            m, time, c = values[1 + 3 * i : 4 + 3 * i]
            term = (1 + (1j * omega * time) ** c) ** power
            total -= m * (1 - 1 / term)
        return values[0] * total

    def _shape(self, omega: NDArray) -> NDArray:
        return self._response(omega, self._values)

    @with_docs(_DOCS)
    def fit(
        self,
        frequency: ArrayLike,
        resistivity: ArrayLike,
        phase: ArrayLike | None = None,
    ):
        """Find the parameters from a spectrum.

        Parameters
        ----------
        %(spectrum)s

        Returns
        -------
        self
            The fitted object.
        """
        log: list[str] = []
        self._read(frequency, resistivity, phase, log)
        data = self.data_
        size = len(data)
        omega = 2 * np.pi * data["frequency"].to_numpy()
        parameters = self._parameters()
        if 2 * size <= len(parameters):
            raise SurveyError(
                f"{type(self).__name__} has {len(parameters)} "
                f"unknowns. {size} frequencies are not enough."
            )

        def predict(values: NDArray) -> NDArray:
            out = self._response(omega, values)
            return np.concatenate([np.log(np.abs(out)), np.angle(out)])

        values = self._solve(
            predict,
            np.concatenate(
                [
                    np.log(data["amplitude"]),
                    data["phase"].to_numpy() / 1e3,
                ]
            ),
            np.repeat(
                [self.amplitude_error, self.phase_error / 1e3], size
            ),
            parameters,
            self._starts(),
            log,
        )
        self._publish(values, log)
        return self._finish(log)

    def _publish(self, values: NDArray, log: list[str]) -> None:
        m, times, c = values[1 : 1 + 3 * self._terms].reshape(-1, 3).T
        if self._terms > 1 and times[0] < times[1]:
            # The slow relaxation is always the first one.
            order = [0, 4, 5, 6, 1, 2, 3]
            values = values[order]
            names = self.intervals_.index
            self.intervals_ = self.intervals_.iloc[order].set_axis(
                names
            )
            m, times, c = m[::-1], times[::-1], c[::-1]
        self._values = values
        self.resistivity_ = float(values[0])
        single = self._terms == 1
        self.chargeability_ = float(m[0]) if single else m
        self.relaxation_time_ = float(times[0]) if single else times
        self.frequency_exponent_ = float(c[0]) if single else c
        if self._skewed:
            self.asymmetry_ = float(values[-1])
        low, high = self.data_["frequency"].iloc[[0, -1]]
        for time in times:
            peak = 1 / (2 * np.pi * time)
            if not low <= peak <= high:
                log.append(
                    f"The relaxation time {time:.2g} s belongs to "
                    f"{peak:.2g} Hz, outside the measured "
                    "frequencies. Do not trust it."
                )


@register(
    "sip.cole_cole",
    summary="Resistivity spectrum with one relaxation",
    assumptions="Pelton form of the resistivity, one relaxation.",
    reference=_PELTON,
)
@with_docs(_DOCS)
class ColeCole(_Relaxation):
    """Fit the Cole-Cole model to a complex resistivity spectrum.

    It is the form of Pelton et al. (1978):
    ``r0 * (1 - m * (1 - 1 / (1 + (i w t)**c)))``.

    Parameters
    ----------
    %(errors)s
    %(verbose)s

    Attributes
    ----------
    resistivity_ : float
        ``r0``, at zero frequency (ohm.m).
    chargeability_ : float
        ``m``, from 0 to 1.
    relaxation_time_ : float
        ``t`` (s). Other forms of the model give another time.
    frequency_exponent_ : float
        ``c``, from 0 to 1.
    %(attributes)s

    Examples
    --------
    >>> import numpy as np
    >>> from watex.petrophysics import ColeCole
    >>> f = np.logspace(-2, 3, 20)
    >>> r = 100 * (1 - 0.2 * (1 - 1 / (1 + (2j * np.pi * f) ** 0.5)))
    >>> model = ColeCole().fit(f, r)
    >>> round(model.chargeability_, 2)
    0.2
    """

    _kind = "Cole-Cole model"
    _results = {
        "resistivity": "ohm.m",
        "chargeability": "",
        "relaxation_time": "s",
        "frequency_exponent": "",
        "misfit": "",
    }


@register(
    "sip.double_cole_cole",
    summary="Resistivity spectrum with two relaxations",
    assumptions=(
        "The two relaxations add up. Pelton multiplies them, which "
        "is close when the chargeabilities are small."
    ),
    reference=_PELTON,
)
@with_docs(_DOCS)
class DoubleColeCole(_Relaxation):
    """Fit two Cole-Cole relaxations to a spectrum.

    Use it when the phase has two peaks, for example minerals at low
    frequency and electromagnetic coupling at high frequency.

    Parameters
    ----------
    %(errors)s
    %(verbose)s

    Attributes
    ----------
    resistivity_ : float
        Resistivity at zero frequency (ohm.m).
    chargeability_, relaxation_time_, frequency_exponent_ : ndarray
        One value for each relaxation, the slow one first.
    %(attributes)s

    See Also
    --------
    ColeCole : One relaxation.
    """

    _kind = "Double Cole-Cole model"
    _results = ColeCole._results
    _terms = 2


@register(
    "sip.havriliak_negami",
    summary="Resistivity spectrum with one skewed relaxation",
    assumptions=(
        "One relaxation, written for the resistivity as in Pelton."
    ),
)
@with_docs(_DOCS)
class HavriliakNegami(_Relaxation):
    """Fit a Cole-Cole relaxation whose phase peak is not symmetric.

    The term ``1 + (i w t)**c`` of :class:`ColeCole` gets one more
    exponent, ``asymmetry_``. With 1, it is Cole-Cole again.

    Parameters
    ----------
    %(errors)s
    %(verbose)s

    Attributes
    ----------
    resistivity_ : float
        Resistivity at zero frequency (ohm.m).
    chargeability_ : float
        From 0 to 1.
    relaxation_time_ : float
        In seconds.
    frequency_exponent_ : float
        From 0 to 1.
    asymmetry_ : float
        From 0 to 1.
    %(attributes)s
    """

    _kind = "Havriliak-Negami model"
    _results = {
        "resistivity": "ohm.m",
        "chargeability": "",
        "relaxation_time": "s",
        "frequency_exponent": "",
        "asymmetry": "",
        "misfit": "",
    }
    _skewed = True


@register(
    "sip.maximum_phase_angle",
    summary="Cole-Cole model described by the peak of its phase",
    assumptions="Pelton form of the resistivity, one relaxation.",
    reference=_FIANDACA,
)
@with_docs(_DOCS)
class MaximumPhaseAngle(_Relaxation):
    """Describe a spectrum by the peak of its phase.

    It is the Cole-Cole model with other parameters (Fiandaca et al.,
    2018). The chargeability and the exponent of :class:`ColeCole` can
    compensate each other. The height of the peak can not, so the data
    determine it better.

    Parameters
    ----------
    %(errors)s
    %(verbose)s

    Attributes
    ----------
    resistivity_ : float
        Resistivity at zero frequency (ohm.m).
    maximum_phase_ : float
        Height of the peak (mrad), positive.
    peak_time_ : float
        Time of the peak (s): 1 / (2 pi frequency of the peak).
    frequency_exponent_ : float
        From 0 to 1.
    %(attributes)s
    """

    _kind = "Maximum phase angle model"
    _results = {
        "resistivity": "ohm.m",
        "maximum_phase": "mrad",
        "peak_time": "s",
        "frequency_exponent": "",
        "misfit": "",
    }

    def _publish(self, values: NDArray, log: list[str]) -> None:
        super()._publish(values, log)

        def peak(model: NDArray) -> NDArray:
            """Give the logarithm of the height and the time."""
            v = [
                p.outside(x)
                for p, x in zip(self._parameters(), model, strict=True)
            ]
            time = v[2] * (1 - v[1]) ** (1 / (2 * v[3]))
            out = self._response(np.array([1 / time]), np.array(v))
            return np.log([-np.angle(out[0]) * 1e3, time])

        best, step = peak(self._model), 1e-5
        slope = np.array(
            [
                (peak(self._model + d) - peak(self._model - d))
                / (2 * step)
                for d in step * np.eye(len(self._model))
            ]
        ).T
        half = _WIDE * np.sqrt(
            np.diag(slope @ self._covariance @ slope.T)
        )
        table = self.intervals_.drop(
            index=["chargeability", "relaxation_time"]
        )
        table.loc["maximum_phase"] = np.exp(
            best[0] + half[0] * np.array([0, -1, 1])
        )
        table.loc["peak_time"] = np.exp(
            best[1] + half[1] * np.array([0, -1, 1])
        )
        self.intervals_ = table.loc[
            [n for n in self._results if n != "misfit"]
        ]
        self.maximum_phase_, self.peak_time_ = map(float, np.exp(best))
        del self.chargeability_, self.relaxation_time_


@register(
    "sip.debye",
    summary="Distribution of relaxation times of a spectrum",
    assumptions=(
        "Sum of Debye relaxations with positive chargeabilities. The "
        "smoothing is a choice of WATex."
    ),
    reference=_NORDSIEK,
)
@with_docs(_DOCS)
class DebyeDecomposition(_Spectrum):
    """Split a spectrum into many simple relaxations.

    No shape is assumed for the spectrum, unlike :class:`ColeCole`.

    Parameters
    ----------
    n_times : int, default=60
        Number of relaxation times. They cover the measured
        frequencies and half a decade on each side.
    smoothing : float, optional
        Strength of the smoothing. By default, the strongest one that
        fits the data nearly as well as the weakest one.
    %(errors)s
    %(verbose)s

    Attributes
    ----------
    resistivity_ : float
        Resistivity at zero frequency (ohm.m).
    total_chargeability_ : float
        Sum of the chargeabilities, from 0 to 1.
    mean_relaxation_time_ : float
        Logarithmic mean of the times, weighted by chargeability (s).
    distribution_ : DataFrame
        ``relaxation_time`` (s) and ``chargeability`` of each term.
    misfit_ : float
        Usual difference between the data and the model, in units of
        the error.
    data_ : DataFrame
        The spectrum: frequency, amplitude and phase.
    fit_log_ : list of str
        What WATex decided.
    """

    _kind = "Debye decomposition"
    _results = {
        "resistivity": "ohm.m",
        "total_chargeability": "",
        "mean_relaxation_time": "s",
        "misfit": "",
    }

    def __init__(
        self,
        *,
        n_times: int = 60,
        smoothing: float | None = None,
        amplitude_error: float = 0.01,
        phase_error: float = 1.0,
        verbose: int | bool | None = None,
    ) -> None:
        self.n_times = n_times
        self.smoothing = smoothing
        self.amplitude_error = amplitude_error
        self.phase_error = phase_error
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self,
        frequency: ArrayLike,
        resistivity: ArrayLike,
        phase: ArrayLike | None = None,
    ) -> DebyeDecomposition:
        """Find the distribution of relaxation times.

        Parameters
        ----------
        %(spectrum)s

        Returns
        -------
        DebyeDecomposition
            The fitted object.
        """
        if self.n_times < 5:
            raise ValidationError("`n_times` must be 5 or more.")
        if self.smoothing is not None and self.smoothing <= 0:
            raise ValidationError("`smoothing` must be positive.")
        log: list[str] = []
        self._read(frequency, resistivity, phase, log)
        data = self.data_
        omega = 2 * np.pi * data["frequency"].to_numpy()
        reach = 10**0.5
        times = np.geomspace(
            1 / omega[-1] / reach, reach / omega[0], self.n_times
        )
        # Turned by the measured phase, the real part is the error of
        # the amplitude and the imaginary part the one of the phase.
        level = data["amplitude"].to_numpy() * np.exp(
            1j * data["phase"].to_numpy() / 1e3
        )
        terms = (
            np.column_stack(
                [np.ones(len(omega)), -_debye(omega, times)]
            )
            / level[:, None]
        )
        size = len(omega)
        weight = 1 / np.repeat(
            [self.amplitude_error, self.phase_error / 1e3], size
        )
        A = np.vstack([terms.real, terms.imag]) * weight[:, None]
        b = np.r_[np.ones(size), np.zeros(size)] * weight
        scale = float(np.median(data["amplitude"]))
        # Second differences, with zero outside the range.
        rough = np.column_stack(
            [np.zeros(self.n_times), _second_differences(self.n_times)]
        )

        def solve(strength: float) -> tuple[NDArray, float]:
            left = np.vstack([A * scale, strength * rough])
            found = nnls(left, np.r_[b, np.zeros(self.n_times)])[0]
            gap = A @ (found * scale) - b
            return found * scale, float(np.sqrt(np.mean(gap**2)))

        if self.smoothing is None:
            tried = [(s, *solve(s)) for s in np.logspace(5, 0, 11)]
            limit = max(1.0, 1.1 * min(m for *_, m in tried))
            chosen = next(t for t in tried if t[2] <= limit)
            smoothing, found, self.misfit_ = chosen
            log.append(f"Smoothing {smoothing:.3g} was chosen.")
        else:
            found, self.misfit_ = solve(self.smoothing)
        self.resistivity_ = float(found[0])
        parts = found[1:] / found[0]
        total = float(parts.sum())
        if total <= 0:
            raise SurveyError(
                "The spectrum shows no polarization, so it has no "
                "relaxation time."
            )
        self.total_chargeability_ = total
        self.mean_relaxation_time_ = float(
            np.exp(parts @ np.log(times) / total)
        )
        self.distribution_ = pd.DataFrame(
            {"relaxation_time": times, "chargeability": parts}
        )
        if self.misfit_ > 2:
            log.append(
                f"The model misses the data by {self.misfit_:.1f} "
                "times their error."
            )
        return self._finish(log)

    def _shape(self, omega: NDArray) -> NDArray:
        table = self.distribution_
        parts = _debye(omega, table["relaxation_time"].to_numpy())
        lost = parts @ table["chargeability"].to_numpy()
        return self.resistivity_ * (1 - lost)

    @with_docs(_DOCS)
    def plot(
        self,
        ax: Axes | None = None,
        *,
        kind: str = "distribution",
    ) -> Axes:
        """Draw the relaxation times, or the spectrum.

        Parameters
        ----------
        %(ax)s
        kind : str, default="distribution"
            ``"distribution"``, ``"phase"`` or ``"amplitude"``.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_distribution

        self._check_fitted()
        if kind == "distribution":
            return plot_distribution(self, ax)
        return super().plot(ax, kind=kind)


def _debye(omega: NDArray, times: NDArray) -> NDArray:
    """Return what each relaxation removes, by frequency."""
    return 1 - 1 / (1 + 1j * np.outer(omega, times))


def _second_differences(size: int) -> NDArray:
    return 2 * np.eye(size) - np.eye(size, k=1) - np.eye(size, k=-1)
