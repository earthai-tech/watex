from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.progress import current_tracker
from ..api.typing import NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import YES_NO, whole_from
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..survey import (
    ElectricalSurvey,
    Shot,
    SpectralSurvey,
    SpreadSpectrumSurvey,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Part of a voltage that the model of a spectrum can not explain.
_MODEL = 0.001
# Residuals above this many errors count less.
_LIMIT = 2.5
# A shot is turned if this part of its near channels is opposite.
_OPPOSITE = 0.8
# A measurement with a larger error (part of its value) is left out.
_WORST = 0.5


@dataclass(frozen=True)
class _Fit:
    """Spectra of one shot and their model.

    ``model`` has one row for each channel: logarithm of the
    resistance, phase of the ground (rad), and the two terms of the
    coupling, in proportion to the frequency and to its power 1.5.
    """

    ratio: NDArray
    error: NDArray
    model: NDArray
    model_error: NDArray
    middle: float

    def ground(self, frequency: NDArray) -> NDArray:
        """Return the ratio without coupling."""
        return _ground(self.model, frequency, self.middle)

    def coupling(self, frequency: NDArray) -> NDArray:
        """Return what the coupling adds to the ratio."""
        size = np.exp(self.model[:, :1])
        return size * (self.model[:, 2:] @ _coupling(frequency).T)


@with_docs(SHARED_DOCS)
class SpreadSpectrumProcessor(BaseSurveyModel):
    """Find resistances and phases from spread-spectrum recordings.

    For each channel, it compares the voltage with the current at all
    the frequencies, then separates the ground from the coupling
    between the cables:

    - the coupling grows with the frequency ``f`` as ``f`` and
      ``f**1.5``, the first terms for a cable on a uniform ground;
    - the phase of the ground always comes with an amplitude that
      decreases with the frequency (Kramers-Kronig). The coupling
      changes the amplitude much less, so the amplitude tells which
      part of the phase comes from the ground.

    This works if the polarization changes slowly over the band, which
    is usual for the narrow band of a field survey.

    Parameters
    ----------
    n_bands : int, default=4
        The frequencies are averaged in this many groups.
    remove_coupling : bool, default=True
        Remove the coupling between the cables from the phases.
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each measurement: ``a``, ``b``, ``m`` and ``n``
        (m), ``resistance`` (ohm), ``error`` (part of its value),
        ``phase`` and ``phase_error`` over all the frequencies
        (mrad), and ``coupling`` (mrad for each hertz).
    spectral_survey_ : SpectralSurvey
        The same for each group of frequencies, ready for
        :class:`~watex.SIP`.
    frequency_ : ndarray
        Mean frequency of each group (Hz).
    n_data_ : int
        Number of measurements.
    n_removed_ : int
        Measurements with more noise than signal, left out.
    phase_error_ : float
        Usual error of a phase (mrad).
    coupling_ : float
        Usual size of the coupling (mrad for each hertz).

    Examples
    --------
    >>> import watex as wx
    >>> from watex.processing import SpreadSpectrumProcessor
    >>> survey = wx.read_srs("L22/*.SRS")  # doctest: +SKIP
    >>> work = SpreadSpectrumProcessor().fit(survey)  # doctest: +SKIP
    >>> wx.SIP().fit(work.spectral_survey_)  # doctest: +SKIP
    """

    _kind = "Spread-spectrum processing"
    _results = {
        "n_data": "",
        "n_removed": "",
        "phase_error": "mrad",
        "coupling": "mrad/Hz",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "n_bands": [whole_from(2)],
        "remove_coupling": YES_NO,
    }

    def __init__(
        self,
        *,
        n_bands: int = 4,
        remove_coupling: bool = True,
        verbose: int | bool | None = None,
    ) -> None:
        self.n_bands = n_bands
        self.remove_coupling = remove_coupling
        self.verbose = verbose

    def fit(
        self, survey: SpreadSpectrumSurvey
    ) -> SpreadSpectrumProcessor:
        """Process all the shots.

        Parameters
        ----------
        survey : SpreadSpectrumSurvey
            From :func:`~watex.read_srs`.

        Returns
        -------
        SpreadSpectrumProcessor
            The fitted object.
        """
        count = len(survey.frequency)
        if not 2 <= self.n_bands <= count // 2:
            raise ValidationError(
                f"`n_bands` must be from 2 to {count // 2} for "
                f"{count} frequencies, got {self.n_bands!r}."
            )
        log = list(survey.log)
        groups = np.array_split(np.arange(count), self.n_bands)
        self.frequency_ = np.array(
            [survey.frequency[g].mean() for g in groups]
        )
        parts, used, turned = [], [], []
        for shot in current_tracker().loop(survey.shots, "shots"):
            if len(shot.current) < 3:
                log.append(
                    f"{shot.name} has fewer than 3 repeats and was "
                    "left out: its errors are unknown."
                )
                continue
            shot = _complete(shot)
            if _is_reversed(shot):
                shot = replace(shot, voltage=-shot.voltage)
                turned.append(shot.name)
            fit = _fit_shot(shot)
            parts.append(self._tabulate(shot, fit, groups))
            used.append((shot, fit))
        if not parts:
            raise SurveyError("No shot has 3 repeats or more.")
        if turned:
            log.append(
                f"The current was recorded with the opposite sign in "
                f"{len(turned)} of the {len(used)} shots, and was "
                f"turned: {', '.join(turned)}."
            )
        table = pd.concat(parts, ignore_index=True)
        bad = ~(table["error"] < _WORST) | table["reversed"]
        self.n_removed_ = int(bad.sum())
        if self.n_removed_:
            log.append(
                f"{self.n_removed_} of the {len(table)} measurements "
                "have more noise than signal, or a voltage of the "
                "wrong sign, and were left out."
            )
        table = table[~bad].drop(columns="reversed")
        if table.empty:
            raise SurveyError("All the measurements are noise.")
        table, repeated = _merge(table)
        if repeated:
            log.append(
                f"{repeated} measurement(s) were made several times. "
                "Their weighted mean was used."
            )
        self._shots = used
        self._publish(table, survey, log)
        return self._finish(log)

    def _tabulate(
        self, shot: Shot, fit: _Fit, groups: list[NDArray]
    ) -> pd.DataFrame:
        """Return the measurements of a shot, for each group."""
        f = shot.frequency
        full = fit.ground(f) + fit.coupling(f)
        reference, value = full, fit.ratio
        flat = fit.ground(self.frequency_)
        if self.remove_coupling:
            reference = fit.ground(f)
            value = value - fit.coupling(f)
        else:
            flat = flat + fit.coupling(self.frequency_)
        # Small, so its imaginary part never jumps by a turn.
        left = np.log(value / reference)
        weight = (np.abs(fit.ratio) / fit.error) ** 2
        spread = fit.model_error
        error = 1000 * spread[:, 1]
        expected = _expected_sign(shot)
        out = {
            "a": shot.a,
            "b": shot.b,
            "m": shot.m,
            "n": shot.n,
            "resistance": expected * np.exp(fit.model[:, 0]),
            "error": spread[:, 0],
            "phase": 1000 * fit.model[:, 1],
            "phase_error": error,
            "coupling": 1000 * fit.model[:, 2],
            "reversed": np.abs(fit.model[:, 1]) >= np.pi / 2,
        }
        for i, g in enumerate(groups):
            total = weight[:, g].sum(axis=1)
            mean = (left[:, g] * weight[:, g]).sum(axis=1) / total
            value = flat[:, i] * np.exp(mean)
            out[f"resistance_{i}"] = expected * np.abs(value)
            out[f"phase_{i}"] = 1000 * np.angle(value)
            noise = 1000 * np.sqrt(1 / total)
            out[f"phase_error_{i}"] = np.maximum(noise, error)
        return pd.DataFrame(out)

    def _publish(
        self,
        table: pd.DataFrame,
        survey: SpreadSpectrumSurvey,
        log: list[str],
    ) -> None:
        names = ["a", "b", "m", "n"]
        shared = table[names].replace([np.inf, -np.inf], np.nan)
        surveys = {}
        for i, frequency in enumerate(self.frequency_):
            surveys[frequency] = ElectricalSurvey(
                shared.assign(
                    resistance=table[f"resistance_{i}"],
                    error=table["error"],
                    phase=table[f"phase_{i}"],
                    phase_error=table[f"phase_error_{i}"],
                ),
                survey.topography,
            )
        self.spectral_survey_ = SpectralSurvey(surveys)
        self.spectral_survey_.log[:0] = log
        self.table_ = table[
            [
                *names,
                "resistance",
                "error",
                "phase",
                "phase_error",
                "coupling",
            ]
        ]
        self.n_data_ = len(table)
        self.phase_error_ = float(table["phase_error"].median())
        self.coupling_ = float(table["coupling"].abs().median())

    @with_docs(SHARED_DOCS)
    def plot(self, a: float, m: float, ax: Axes | None = None) -> Axes:
        """Draw the phase of one measurement at every frequency.

        Parameters
        ----------
        a, m : float
            Positions of the current electrode and of the first
            potential electrode (m). The nearest ones are drawn.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_phase

        self._check_fitted()
        away = [abs(shot.a - a) for shot, _ in self._shots]
        shot, fit = self._shots[int(np.argmin(away))]
        channel = int(np.abs(shot.m - m).argmin())
        return plot_phase(shot, fit, channel, ax)


def _ground(
    model: NDArray, frequency: NDArray, middle: float
) -> NDArray:
    """Return the ratio for a phase that changes slowly.

    Such a phase comes with an amplitude that is a power of the
    frequency.
    """
    shape = _slope(frequency, middle)
    return np.exp(model[:, :1] + model[:, 1:2] * shape)


def _slope(frequency: NDArray, middle: float) -> NDArray:
    return 2 / np.pi * np.log(frequency / middle) + 1j


def _coupling(frequency: NDArray) -> NDArray:
    """Return how the two terms of the coupling grow."""
    return np.column_stack([1j * frequency, (1j * frequency) ** 1.5])


def _expected_sign(shot: Shot) -> NDArray:
    """Return the sign of each voltage on a uniform ground."""
    with np.errstate(divide="ignore"):
        total = (
            1 / np.abs(shot.a - shot.m)
            - 1 / np.abs(shot.a - shot.n)
            - 1 / np.abs(shot.b - shot.m)
            + 1 / np.abs(shot.b - shot.n)
        )
    return np.where(total < 0, -1.0, 1.0)


def _is_reversed(shot: Shot) -> bool:
    """Tell if the current was recorded with the opposite sign.

    Close to the current electrode, the ground can not change the
    sign of a voltage. If most of these channels are opposite, the
    clamp or the cable of the current was reversed.
    """
    away = np.minimum(np.abs(shot.a - shot.m), np.abs(shot.a - shot.n))
    near = np.argsort(away)[: max(3, len(away) // 4)]
    if len(near) < 3:
        return False
    current = shot.current
    ratio = (shot.voltage[near] * current.conj()).sum(axis=(1, 2))
    ratio = ratio.real * _expected_sign(shot)[near]
    return bool((ratio < 0).mean() >= _OPPOSITE)


def _complete(shot: Shot) -> Shot:
    """Keep the channels that have a signal and a position."""
    values = shot.voltage
    good = np.isfinite(values).all(axis=(1, 2))
    good &= (np.abs(values) > 0).any(axis=(1, 2))
    near = np.minimum(np.abs(shot.a - shot.m), np.abs(shot.a - shot.n))
    even = np.isclose(np.abs(shot.a - shot.m), np.abs(shot.a - shot.n))
    good &= (near > 0) & ~even
    if not good.any() or not np.isfinite(shot.current).all():
        raise SurveyError(f"{shot.name!r} has no complete channel.")
    return Shot(
        name=shot.name,
        a=shot.a,
        b=shot.b,
        m=shot.m[good],
        n=shot.n[good],
        frequency=shot.frequency,
        current=shot.current,
        voltage=values[good],
    )


def _fit_shot(shot: Shot) -> _Fit:
    """Find the ratio of voltage to current, and its model."""
    size = np.abs(shot.current)
    # The phase of the current is the reference.
    voltage = shot.voltage * (size / shot.current)
    voltage = voltage * _expected_sign(shot)[:, None, None]
    trust = _trust_repeats(voltage)
    current = trust @ size
    mean = np.einsum("s,csf->cf", trust, voltage)
    change = np.abs(voltage - mean[:, None]) ** 2
    # With few repeats, the errors are not well known either.
    few = 1 + 2 / (len(trust) - 1)
    shared = (trust**2).sum()
    # Half of the noise is in the real part, half in the imaginary.
    error = few * np.sqrt(
        np.einsum("s,csf->cf", trust, change)
        * shared
        / (2 * (1 - shared))
    )
    ratio = mean / current
    error = np.hypot(error / current, _MODEL * np.abs(ratio))
    middle = float(np.exp(np.log(shot.frequency).mean()))
    model, known = _solve(ratio, error, shot.frequency, middle)
    return _Fit(ratio, error, model, known, middle)


def _trust_repeats(voltage: NDArray) -> NDArray:
    """Give less weight to a repeat with a disturbance."""
    middle = np.median(voltage.real, axis=1) + 1j * np.median(
        voltage.imag, axis=1
    )
    away = np.abs(voltage - middle[:, None])
    usual = np.median(away, axis=1)[:, None]
    size = np.median(away / np.maximum(usual, 1e-300), axis=(0, 2))
    trust = np.minimum(1, (_LIMIT / np.maximum(size, 1e-12)) ** 2)
    return trust / trust.sum()


def _solve(
    ratio: NDArray, error: NDArray, frequency: NDArray, middle: float
) -> tuple[NDArray, NDArray]:
    """Return the model of each channel and its errors."""
    slope = _slope(frequency, middle)
    added = _coupling(frequency)
    start = (np.abs(ratio) / error) ** 2
    first = (ratio * start).sum(axis=1) / start.sum(axis=1)
    model = np.zeros((len(ratio), 4))
    model[:, 0] = np.log(np.abs(first))
    model[:, 1] = np.angle(first)
    trust = np.ones(ratio.shape)

    def predict(model: NDArray) -> tuple[NDArray, NDArray]:
        ground = _ground(model, frequency, middle)
        size = np.exp(model[:, :1])
        return ground, ground + size * (model[:, 2:] @ added.T)

    ground, now = predict(model)
    for _ in range(30):
        size = np.exp(model[:, :1])
        change = np.stack(
            [
                now,
                ground * slope,
                size * added[:, 0],
                size * added[:, 1],
            ],
            axis=2,
        )
        weight = (trust / error**2)[:, :, None] * change.conj()
        normal = np.einsum("cfi,cfj->cij", weight, change).real
        aim = np.einsum("cfi,cf->ci", weight, ratio - now).real
        # The second term of the coupling is small if the first is.
        likely = 2 * np.abs(model[:, 2]) ** 1.5 + 1e-4
        normal[:, 3, 3] += likely**-2.0
        aim[:, 3] -= model[:, 3] * likely**-2.0
        scale = np.sqrt(np.einsum("cii->ci", normal))
        normal /= scale[:, :, None] * scale[:, None, :]
        inverse = np.linalg.inv(normal + 1e-12 * np.eye(4))
        step = np.einsum("cij,cj->ci", inverse, aim / scale) / scale
        model = model + np.clip(step, -1, 1)
        ground, now = predict(model)
        away = np.abs(ratio - now) / error / np.sqrt(2)
        usual = np.maximum(1, np.median(away, axis=1) / 0.83)
        away = np.maximum(away / usual[:, None], 1e-12)
        trust = np.minimum(1, (_LIMIT / away) ** 2)
        if np.abs(step).max() < 1e-6:
            break
    known = np.sqrt(np.einsum("cii->ci", inverse)) / scale
    return model, known * usual[:, None]


def _merge(table: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Average the measurements made several times."""
    key = ["a", "b", "m", "n"]
    groups = table.groupby(key, sort=False).ngroup().to_numpy()
    count = np.bincount(groups)
    if (count == 1).all():
        return table.reset_index(drop=True), 0
    out = table.groupby(key, sort=False)[key].first()
    out = out.reset_index(drop=True)
    for name in table.columns.drop(key):
        if "error" in name:
            continue
        ending = name.removeprefix("resistance").removeprefix("phase")
        source = "error"
        if name.startswith("phase"):
            source = "phase_error" + ending
        elif name == "coupling":
            source = "phase_error"
        weight = table[source].to_numpy() ** -2.0
        total = np.bincount(groups, weight)
        out[name] = np.bincount(groups, weight * table[name]) / total
        out[source] = 1 / np.sqrt(total)
    return out[table.columns], int((count > 1).sum())
