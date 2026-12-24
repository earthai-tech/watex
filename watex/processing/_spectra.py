"""Steps for several frequencies: SIP, and recordings of SSIP."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..survey import SpreadSpectrumSurvey

# This module adds the steps that are only for the recordings.
from . import _spectra_recordings  # noqa: F401
from ._spectra_curves import (
    ENOUGH,
    allowed_scatter,
    find_spikes,
    reach,
    smooth_phases,
    smooth_sizes,
    usual_scatter,
)
from ._work import Option, Work, step

_SPECTRAL = ("spectral",)
_BOTH = ("spectral", "recordings")
# The processing of the recordings makes 4 groups of 2 or more.
_LEAST = {"spectral": 2, "recordings": 8}
# A frequency given by the person is the nearest one within this part.
_NEAR = 0.05
_LIMIT_TIP = "In times the usual jump of this line. Less rejects more."


def _band(work: Work) -> NDArray:
    if work.kind == "recordings":
        return work.recordings.frequency
    return work.spectra["frequency"]


def _keep(work: Work, keep: NDArray) -> str:
    """Leave out some frequencies, and say which ones."""
    band = _band(work)
    least = _LEAST[work.kind]
    if keep.sum() < least:
        name = "SIP" if work.kind == "spectral" else "SSIP"
        number = "two" if least == 2 else str(least)
        raise ValidationError(
            f"{name} needs {number} frequencies or more. This keeps "
            f"{int(keep.sum())} of {len(band)}."
        )
    if keep.all():
        return "0 frequencies left out."
    if work.kind == "spectral":
        for name, values in work.spectra.items():
            work.spectra[name] = values[..., keep]
    else:
        old = work.recordings
        work.recordings = SpreadSpectrumSurvey(
            [
                replace(
                    shot,
                    frequency=shot.frequency[keep],
                    current=shot.current[:, keep],
                    voltage=shot.voltage[..., keep],
                )
                for shot in old.shots
            ],
            old.topography,
        )
        work.recordings.log = list(old.log)
    lost = band[~keep]
    text = ", ".join(f"{f:g}" for f in lost[:6])
    more = ", ..." if len(lost) > 6 else ""
    return f"{len(lost)} frequencies left out: {text}{more} Hz."


@step(
    "frequencies",
    "Range of frequencies",
    group="Reject",
    kinds=_BOTH,
    options=(
        Option("low", "Least", None, low=0, unit="Hz", empty="first"),
        Option("high", "Most", None, low=0, unit="Hz", empty="last"),
    ),
)
def frequencies(
    work: Work, *, low: float | None, high: float | None
) -> str:
    """Leave out the frequencies outside of a range. The coupling
    between the cables is strongest at the highest ones.
    """
    band = _band(work)
    keep = band >= (0 if low is None else low)
    keep &= band <= (band.max() if high is None else high)
    return _keep(work, keep)


@step(
    "spectral_remove",
    "Remove some frequencies",
    group="Reject",
    kinds=_BOTH,
    options=(
        Option(
            "values",
            "Frequencies",
            "",
            "text",
            unit="Hz",
            tip="One or several, with commas: 12.5, 50. The nearest "
            "measured one is removed, within 5 percent.",
        ),
    ),
)
def spectral_remove(work: Work, *, values: str) -> str:
    """Leave out the frequencies that you name, for all the
    measurements. Use it when one frequency is bad on the whole line.
    """
    band = _band(work)
    try:
        asked = [
            float(one)
            for one in values.replace(";", ",").split(",")
            if one.strip()
        ]
    except ValueError:
        asked = []
    if not asked:
        raise ValidationError(
            "Write the frequencies as numbers with commas, such as "
            f"'12.5, 50', got {values!r}."
        )
    keep = np.ones(len(band), dtype=bool)
    for one in asked:
        nearest = int(np.abs(band - one).argmin())
        if not abs(band[nearest] - one) <= _NEAR * band[nearest]:
            known = ", ".join(f"{f:.4g}" for f in band)
            raise ValidationError(
                f"There is no frequency near {one:g} Hz. The line "
                f"has {known} Hz."
            )
        keep[nearest] = False
    return _keep(work, keep)


@step(
    "spectral_mains",
    "Power lines",
    group="Reject",
    kinds=_BOTH,
    options=(
        Option(
            "mains",
            "Current of the country",
            "50",
            "choice",
            choices={
                "50": "50 Hz (Africa, Europe, most of Asia)",
                "60": "60 Hz (North America, some others)",
                "16.7": "16.7 Hz (some electric trains)",
            },
        ),
        Option(
            "multiples",
            "Multiples",
            5,
            "whole",
            low=1,
            tip="5 also removes 2, 3, 4 and 5 times this frequency.",
        ),
        Option(
            "width",
            "Width",
            1.0,
            low=0,
            unit="Hz",
            tip="A measured frequency this close is removed.",
        ),
    ),
)
def spectral_mains(
    work: Work, *, mains: str, multiples: int, width: float
) -> str:
    """Leave out the frequencies of the power lines and their
    multiples, where the electric network adds its own voltage.
    """
    noise = float(mains) * np.arange(1, multiples + 1)
    away = np.abs(_band(work)[:, None] - noise).min(axis=1)
    return _keep(work, away > width)


def _need(work: Work, least: int, what: str) -> NDArray:
    band = work.spectra["frequency"]
    if len(band) < least:
        raise ValidationError(
            f"{what} needs {least} frequencies or more. These data "
            f"have {len(band)}."
        )
    return band


@step(
    "spectral_rough",
    "Spectra that are not smooth",
    group="Reject",
    kinds=_SPECTRAL,
    options=(
        Option("limit", "Limit", 4.0, low=1, tip=_LIMIT_TIP),
        Option(
            "least",
            "Always accepted",
            1.0,
            low=0,
            unit="mrad",
            tip="A spectrum whose usual jump is smaller stays.",
        ),
    ),
)
def spectral_rough(work: Work, *, limit: float, least: float) -> str:
    """Reject the measurements whose phase jumps from one frequency
    to the next. The phase of the ground changes slowly, so these
    jumps are noise.
    """
    band = _need(work, ENOUGH, "This step")
    found = smooth_phases(band, work.spectra["phase"])
    usual, error = allowed_scatter(found, work.use)
    count = work.reject(
        found.scatter > np.maximum(limit * error, least)
    )
    return (
        f"{count} spectra rejected. The usual jump is {usual:.2g} "
        "mrad."
    )


@step(
    "spectral_amplitude",
    "Phase against amplitude",
    group="Reject",
    kinds=_SPECTRAL,
    options=(
        Option(
            "limit",
            "Limit",
            4.0,
            low=1,
            tip="In times the usual difference. Less rejects more.",
        ),
        Option(
            "least",
            "Always accepted",
            10.0,
            low=0,
            unit="mrad",
            tip="A measurement with a smaller difference stays.",
        ),
    ),
)
def spectral_amplitude(
    work: Work, *, limit: float, least: float
) -> str:
    """Reject the measurements whose phase and resistance do not
    agree. When the ground is polarized, its resistance decreases
    with the frequency, so the resistance announces the phase.
    """
    _need(work, 3, "This step")
    survey = work._build_spectral()
    phase = survey.phase.mean(axis=1)
    away = np.abs(survey.expected_phase() - phase)
    usual = 1.4826 * float(np.median(away[work.use]))
    # The rule is not exact for a strong phase that has a peak.
    least = np.maximum(least, 0.25 * np.abs(phase))
    count = work.reject(away > np.maximum(limit * usual, least))
    return (
        f"{count} measurement(s) rejected. The usual difference is "
        f"{usual:.2g} mrad."
    )


def _is_positive(work: Work, phase: NDArray) -> bool:
    """Say if most phases have the other sign.

    The lower half of the band tells it: the coupling between the
    cables can change the sign of the other half.
    """
    half = (phase.shape[1] + 1) // 2
    return bool(np.median(phase[work.use, :half]) > 0)


@step(
    "spectral_spikes",
    "Spikes at one frequency",
    group="Correct",
    kinds=_SPECTRAL,
    options=(
        Option(
            "column",
            "Value",
            "both",
            "choice",
            choices={
                "both": "Phase and resistance",
                "phase": "Phase",
                "resistance": "Resistance",
            },
        ),
        Option(
            "limit",
            "Limit",
            5.0,
            low=1,
            tip="In times the usual jump of this line. Less corrects "
            "more.",
        ),
        Option(
            "action",
            "Then",
            "replace",
            "choice",
            choices={
                "replace": "Replace by the curve of the others",
                "reject": "Reject the measurement",
            },
        ),
    ),
)
def spectral_spikes(
    work: Work, *, column: str, limit: float, action: str
) -> str:
    """Correct a value that is far from the smooth curve through the
    other frequencies of the same measurement.
    """
    band = _need(work, ENOUGH + 1, "This step")
    phase, size = (work.spectra[k] for k in ("phase", "resistance"))
    found = np.zeros(phase.shape, dtype=bool)
    if column != "resistance":
        spikes, curve = find_spikes(
            phase,
            limit,
            1.0,
            lambda keep: smooth_phases(band, phase, keep),
            allowed_scatter(smooth_phases(band, phase), work.use)[1],
            reach(band, cable=True),
        )
        found |= spikes
        if action == "replace":
            work.spectra["phase"] = np.where(spikes, curve, phase)
    if column != "phase":
        # A resistance of 0 has no logarithm. It is a spike.
        logs = np.log(np.maximum(np.abs(size), 1e-12))
        spikes, curve = find_spikes(
            logs,
            limit,
            0.005,
            lambda keep: smooth_sizes(band, logs, keep),
            np.full(
                len(logs),
                usual_scatter(smooth_sizes(band, logs), work.use),
            ),
            reach(band, cable=False),
        )
        found |= spikes
        if action == "replace":
            sign = np.where(np.median(size, axis=1) < 0, -1.0, 1.0)
            work.spectra["resistance"] = np.where(
                spikes, sign[:, None] * np.exp(curve), size
            )
    lines = found.any(axis=1)
    if action == "reject":
        count = work.reject(lines)
        return f"{count} measurement(s) with a spike rejected."
    return (
        f"{int(found.sum())} value(s) replaced in {int(lines.sum())} "
        "measurement(s)."
    )


@step(
    "spectral_coupling",
    "Coupling between the cables",
    group="Correct",
    kinds=_SPECTRAL,
    options=(
        Option(
            "sure",
            "Proof needed",
            20.0,
            low=0,
            tip="The coupling is removed only where it explains the "
            "phases this much better than a rock alone. 0 removes it "
            "everywhere.",
        ),
    ),
)
def spectral_coupling(work: Work, *, sure: float) -> str:
    """Remove the coupling between the cables from the phases. It
    grows in proportion to the frequency, faster than the phase of a
    rock, so a wide band separates them.
    """
    band = _need(work, ENOUGH, "This correction")
    phase = work.spectra["phase"]
    if _is_positive(work, phase):
        raise ValidationError(
            "Most phases are positive at the low frequencies. Use "
            "the step 'spectral_sign' first."
        )
    rock = smooth_phases(band, phase, cable=False, one_sign=True)
    both = smooth_phases(band, phase, one_sign=True)
    noise = np.maximum(both.scatter**2, 1e-6)
    clear = rock.left - both.left > sure * noise
    cable = both.cable * clear[:, None]
    work.spectra["phase"] = phase - cable
    count = int(clear.sum())
    if not count:
        return "No clear coupling. The phases did not change."
    usual = float(np.median(np.abs(cable[clear, -1])))
    return (
        f"Coupling removed from {count} of {len(phase)} "
        f"measurements, usually {usual:.3g} mrad at {band[-1]:g} Hz."
    )


@step(
    "spectral_sign",
    "Sign of the phase",
    group="Correct",
    kinds=_SPECTRAL,
    options=(
        Option(
            "turn",
            "Change the sign",
            "found",
            "choice",
            choices={
                "found": "If most phases are positive",
                "always": "Always",
                "never": "Never, only the half turns",
            },
        ),
    ),
)
def spectral_sign(work: Work, *, turn: str) -> str:
    """Give the phases the sign that WATex uses: negative when the
    ground is polarized. A phase near a half turn (3142 mrad), from
    two exchanged cables, comes back near 0.
    """
    half = 1000 * np.pi
    phase = work.spectra["phase"]
    # The coupling can be large, but not at the lowest frequency.
    turns = np.round(phase[:, :1] / half)
    phase = phase - half * turns
    change = turn == "always" or (
        turn == "found" and _is_positive(work, phase)
    )
    work.spectra["phase"] = -phase if change else phase
    count = int((turns != 0).sum())
    first = "Sign changed" if change else "Sign not changed"
    return f"{first}. {count} spectra turned by a half turn."


@step(
    "spectral_shift",
    "Shift of the phase",
    group="Correct",
    kinds=_BOTH,
    options=(
        Option(
            "phase",
            "Add",
            0.0,
            unit="mrad",
            tip="The same at all the frequencies. If a resistor "
            "gives 3 mrad, write -3.",
        ),
        Option(
            "delay",
            "Delay of the voltage",
            0.0,
            unit="ms",
            tip="Time by which the instrument records the voltage "
            "after the current. Its phase grows with the frequency.",
        ),
    ),
)
def spectral_shift(work: Work, *, phase: float, delay: float) -> str:
    """Correct an error of the instrument that is the same for all the
    measurements, known from a test on a resistor.
    """
    if not phase and not delay:
        raise ValidationError("Give a phase or a delay.")
    added = phase + 2 * np.pi * _band(work) * delay
    if work.kind == "spectral":
        work.spectra["phase"] = work.spectra["phase"] + added
    else:
        old = work.recordings
        turn = np.exp(0.001j * added)
        work.recordings = SpreadSpectrumSurvey(
            [
                replace(shot, voltage=shot.voltage * turn)
                for shot in old.shots
            ],
            old.topography,
        )
        work.recordings.log = list(old.log)
    return (
        f"Phases changed by {added[0]:.3g} mrad at the lowest "
        f"frequency and {added[-1]:.3g} mrad at the highest."
    )


@step(
    "spectral_smooth",
    "Smooth the spectra",
    group="Smooth",
    kinds=_SPECTRAL,
    options=(
        Option(
            "strength",
            "Strength",
            100.0,
            low=0,
            high=100,
            unit="%",
            tip="100 puts the phases on the curve, 50 half way.",
        ),
        Option(
            "limit",
            "Limit",
            3.0,
            low=1,
            tip="A spectrum that jumps more than this many times the "
            "usual jump is not smoothed: its curve may be wrong.",
        ),
    ),
)
def spectral_smooth(
    work: Work, *, strength: float, limit: float
) -> str:
    """Move the phases to a smooth curve against the frequency: a
    Cole-Cole model with the coupling between the cables. Correct the
    spikes first.
    """
    band = _need(work, ENOUGH + 1, "This step")
    phase = work.spectra["phase"]
    found = smooth_phases(band, phase)
    usual, error = allowed_scatter(found, work.use)
    good = found.scatter <= limit * error
    part = strength / 100 * good[:, None]
    work.spectra["phase"] = phase + part * (found.curve - phase)
    return (
        f"{int(good.sum())} of {len(phase)} spectra smoothed. The "
        f"usual jump was {usual:.2g} mrad."
    )


@step(
    "spectral_errors",
    "Errors of the phases",
    group="Errors",
    kinds=_SPECTRAL,
    options=(
        Option(
            "least",
            "Least error",
            0.5,
            low=0,
            unit="mrad",
            tip="Precision of the instrument.",
        ),
        Option(
            "percent",
            "Part of the phase",
            2.0,
            low=0,
            unit="%",
            tip="Added for a strong phase.",
        ),
        Option(
            "jumps",
            "Add the jumps",
            True,
            "yes",
            tip="Adds how much each spectrum jumps between the "
            "frequencies. It needs 3 frequencies.",
        ),
    ),
)
def spectral_errors(
    work: Work, *, least: float, percent: float, jumps: bool
) -> str:
    """Give each phase an error. The inversion gives less weight to a
    phase with a large one. It replaces the errors of the file.
    """
    band, phase = (work.spectra[k] for k in ("frequency", "phase"))
    error = np.hypot(least, percent / 100 * np.abs(phase))
    if jumps and len(band) >= 3:
        found = smooth_phases(band, phase)
        usual = usual_scatter(found, work.use)
        # Few values check a curve, so the line helps to know its own
        # error, as if it brought 4 more values.
        free = np.maximum(found.free, 1)
        own = (found.left + 4 * usual**2) / (free + 4)
        error = np.hypot(error, np.sqrt(own)[:, None])
    if not (error > 0).all():
        raise ValidationError(
            "An error can not be 0. Give a least error."
        )
    work.spectra["phase_error"] = error
    middle = float(np.median(error[work.use]))
    return f"The usual error of a phase is now {middle:.2g} mrad."
