"""Steps for the recordings of SSIP only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ..api.typing import NDArray
from ..survey import Shot, SpreadSpectrumSurvey
from ._work import Option, Work, _keys, step

_RECORDINGS = ("recordings",)
# The errors come from the repeats, so a shot needs a few of them.
_LEAST = 3


def _replace_shots(work: Work, shots: Sequence[Shot]) -> None:
    old = work.recordings
    work.recordings = SpreadSpectrumSurvey(shots, old.topography)
    work.recordings.log = list(old.log)


def _keep_repeats(shot: Shot, keep: NDArray) -> Shot:
    return replace(
        shot,
        current=shot.current[keep],
        voltage=shot.voltage[:, keep],
    )


@step(
    "recordings_errors",
    "Limit of the errors",
    group="Reject",
    kinds=_RECORDINGS,
    options=(
        Option(
            "resistance",
            "Resistance",
            10.0,
            low=0,
            unit="%",
            tip="Most error, as a part of the resistance.",
        ),
        Option("phase", "Phase", 10.0, low=0, unit="mrad"),
    ),
)
def recordings_errors(
    work: Work, *, resistance: float, phase: float
) -> str:
    """Reject the measurements with a large error. The error comes
    from the differences between the repeats of the signal.
    """
    bad = work.table["error"] > resistance / 100
    bad |= work.table["phase_error"] > phase
    return f"{work.reject(bad)} measurement(s) over the limits."


@step(
    "recordings_coupling",
    "Strong coupling",
    group="Reject",
    kinds=_RECORDINGS,
    options=(
        Option(
            "most",
            "Most",
            300.0,
            low=0,
            unit="mrad",
            tip="Phase that the cables add at the highest frequency.",
        ),
    ),
)
def recordings_coupling(work: Work, *, most: float) -> str:
    """Reject the measurements where the coupling between the cables
    is very strong. SSIP removes the coupling, but a small part of a
    very strong one stays in the phase.
    """
    from ._spread import SpreadSpectrumProcessor

    found = SpreadSpectrumProcessor().fit(work.recordings).table_
    size = found["coupling"].abs() * work.recordings.frequency[-1]
    lost = {
        key
        for key, bad in zip(_keys(found), size > most, strict=True)
        if bad
    }
    count = work.reject([key in lost for key in _keys(work.table)])
    return (
        f"{count} measurement(s) over {most:g} mrad. The usual "
        f"coupling is {size.median():.3g} mrad at the highest "
        "frequency."
    )


@step(
    "recordings_current",
    "Weak current",
    group="Reject",
    kinds=_RECORDINGS,
    options=(
        Option(
            "least",
            "Least",
            20.0,
            low=0,
            high=100,
            unit="%",
            tip="Part of the usual current of the line.",
        ),
    ),
)
def recordings_current(work: Work, *, least: float) -> str:
    """Reject the shots with much less current than the others. The
    current electrode had a bad contact with the ground.
    """
    shots = work.recordings.shots
    size = np.array([np.abs(s.current).mean() for s in shots])
    weak = size < least / 100 * np.median(size)
    good = {
        round(shot.a, 3)
        for shot, bad in zip(shots, weak, strict=True)
        if not bad
    }
    # The weak shot leaves only if another one is at its place. If
    # not, its measurements stay in the table, as rejected.
    kept = [
        shot
        for shot, bad in zip(shots, weak, strict=True)
        if not bad or round(shot.a, 3) not in good
    ]
    if len(kept) < len(shots):
        _replace_shots(work, kept)
    place = work.table["a"].round(3)
    work.reject(~place.isin(good))
    return (
        f"{int(weak.sum())} of {len(shots)} shots rejected. The "
        f"usual current is {np.median(size):.3g} A."
    )


@step(
    "recordings_ends",
    "First and last repeats",
    group="Reject",
    kinds=_RECORDINGS,
    options=(
        Option("first", "First", 1, "whole", low=0),
        Option("last", "Last", 0, "whole", low=0),
    ),
)
def recordings_ends(work: Work, *, first: int, last: int) -> str:
    """Leave out the first or the last repeats of the signal in each
    shot, recorded while the current was starting or stopping.
    """
    shots, short, count = [], 0, 0
    for shot in work.recordings.shots:
        total = len(shot.current)
        if total - first - last < _LEAST:
            short += 1
        else:
            keep = np.arange(total)[first : total - last]
            count += total - len(keep)
            shot = _keep_repeats(shot, keep)
        shots.append(shot)
    if count:
        _replace_shots(work, shots)
    note = f"{count} repeat(s) left out."
    if short:
        note += f" {short} short shot(s) did not change."
    return note


def _distance(shot: Shot) -> NDArray:
    """Return how far each repeat is from the others.

    1 is the usual distance. It is the middle one of the channels and
    of the frequencies, because the disturbances come from outside,
    and reach all the channels.
    """
    ratio = shot.voltage / shot.current
    middle = np.median(ratio.real, axis=1) + 1j * np.median(
        ratio.imag, axis=1
    )
    away = np.abs(ratio - middle[:, None])
    usual = np.median(away, axis=1)[:, None]
    away = away / np.maximum(usual, 1e-9 * np.abs(middle)[:, None])
    return np.nanmedian(away, axis=(0, 2))


@step(
    "recordings_repeats",
    "Repeats that disagree",
    group="Reject",
    kinds=_RECORDINGS,
    options=(
        Option(
            "limit",
            "Limit",
            3.0,
            low=1.5,
            tip="In times the usual difference between the repeats "
            "of a shot. Less rejects more.",
        ),
    ),
)
def recordings_repeats(work: Work, *, limit: float) -> str:
    """Leave out the repeats of the signal that differ from the other
    ones of the same shot, such as during a storm or near a machine.
    """
    shots, count, total = [], 0, 0
    for shot in work.recordings.shots:
        total += len(shot.current)
        if len(shot.current) > _LEAST:
            away = _distance(shot)
            keep = ~(away > limit)
            # The best ones stay if there would be too few.
            keep[np.argsort(away)[:_LEAST]] = True
            count += int((~keep).sum())
            shot = _keep_repeats(shot, keep)
        shots.append(shot)
    if count:
        _replace_shots(work, shots)
    return f"{count} of {total} repeats left out."
