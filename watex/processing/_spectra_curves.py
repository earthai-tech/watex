"""Smooth curves through the spectra of SIP.

In a narrow band, the phase of a rock is almost a straight line
against the logarithm of the frequency, and the coupling between the
cables is a short series of powers of the frequency (Song 1984, *A new
IP decoupling scheme*, Exploration Geophysics 15, 99-112,
doi:10.1071/EG984099). Here the Cole-Cole model takes the place of the
straight line, so that a wide band is described too.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..api.typing import NDArray

#: Frequencies that a curve of Cole-Cole needs: it has 3 values, and
#: the coupling has one.
ENOUGH = 5
_EXPONENTS = np.arange(1, 8) / 10
_TIMES = 40
# Chargeability. The shape of the phase hardly depends on it.
_PART = 0.05


@dataclass(frozen=True)
class Curves:
    """One smooth curve for each spectrum.

    ``left`` is the sum of the squares of what each curve does not
    explain, ``free`` the number of values that check it, and
    ``cable`` the part of the curve that grows as the frequency.
    """

    curve: NDArray
    cable: NDArray
    left: NDArray
    free: NDArray

    @property
    def scatter(self) -> NDArray:
        """How much each spectrum jumps around its curve."""
        return np.sqrt(self.left / np.maximum(self.free, 1))


def smooth_phases(
    frequency: NDArray,
    phase: NDArray,
    keep: NDArray | None = None,
    *,
    cable: bool = True,
    one_sign: bool = False,
) -> Curves:
    """Fit the phases (mrad) by a rock and, if asked, a coupling.

    ``keep`` is False for the values to ignore. With ``one_sign`` the
    phase of the rock can only be negative. With fewer than 5
    frequencies, the curve is a straight line.
    """
    if keep is None:
        keep = np.ones(phase.shape, dtype=bool)
    if len(frequency) < ENOUGH:
        return _line(frequency, phase, keep)
    shapes = _shapes(frequency)
    grow = frequency / np.linalg.norm(frequency)
    weight = keep.astype(float)
    seen = weight * phase
    total = (seen * phase).sum(axis=1)[:, None]
    by_shape = seen @ shapes.T
    size = weight @ (shapes**2).T
    rock = by_shape / size
    slope = np.zeros_like(rock)
    if cable:
        by_grow = (seen @ grow)[:, None]
        across = weight @ (shapes * grow).T
        grown = (weight @ grow**2)[:, None]
        rock = by_shape * grown - by_grow * across
        rock = rock / (size * grown - across**2)
    if one_sign:
        rock = np.maximum(rock, 0)
    left = total - 2 * rock * by_shape + rock**2 * size
    if cable:
        slope = (by_grow - rock * across) / grown
        left += slope * (slope * grown + 2 * rock * across)
        left -= 2 * slope * by_grow
    best = left.argmin(axis=1)
    rows = np.arange(len(phase))
    added = slope[rows, best][:, None] * grow
    curve = rock[rows, best][:, None] * shapes[best] + added
    return _curves(phase, curve, added, keep, 4 if cable else 3)


def smooth_sizes(
    frequency: NDArray, size: NDArray, keep: NDArray | None = None
) -> Curves:
    """Fit logarithms of resistances by a parabola.

    With fewer than 5 frequencies, the curve is a straight line.
    """
    if keep is None:
        keep = np.ones(size.shape, dtype=bool)
    degree = 1 if len(frequency) < ENOUGH else 2
    return _line(frequency, size, keep, degree)


def _line(
    frequency: NDArray, values: NDArray, keep: NDArray, degree: int = 1
) -> Curves:
    band = np.log(frequency)
    band = (band - band.mean()) / np.ptp(band)
    base = np.vander(band, degree + 1)
    normal = np.einsum("nf,fi,fj->nij", keep, base, base)
    aim = np.einsum("nf,fi->ni", np.where(keep, values, 0), base)
    found = np.linalg.solve(normal, aim[..., None])[..., 0]
    curve = found @ base.T
    return _curves(
        values, curve, np.zeros_like(curve), keep, degree + 1
    )


def _curves(
    values: NDArray,
    curve: NDArray,
    cable: NDArray,
    keep: NDArray,
    used: int,
) -> Curves:
    left = (np.where(keep, values - curve, 0) ** 2).sum(axis=1)
    return Curves(curve, cable, left, keep.sum(axis=1) - used)


def _shapes(frequency: NDArray) -> NDArray:
    """Return phases of Cole-Cole models, each of length 1."""
    turn = 2 * np.pi * frequency
    times = np.geomspace(
        1 / turn.max() / 100, 100 / turn.min(), _TIMES
    )
    # The same law as watex.forward.cole_cole, which the processing
    # can not import.
    power = (1j * np.outer(times, turn))[None] ** _EXPONENTS[
        :, None, None
    ]
    ratio = 1 - _PART * (1 - 1 / (1 + power))
    shapes = np.angle(ratio).reshape(-1, len(frequency))
    return shapes / np.linalg.norm(shapes, axis=1)[:, None]


def allowed_scatter(
    curves: Curves, use: NDArray, part: float = 0.02
) -> tuple[float, NDArray]:
    """Return the usual error, and the one accepted in each spectrum.

    No curve is exact, so ``part`` of a strong phase is accepted too.
    """
    usual = usual_scatter(curves, use)
    size = np.median(np.abs(curves.curve), axis=1)
    return usual, np.hypot(usual, part * size)


def reach(frequency: NDArray, *, cable: bool) -> NDArray:
    """Return how uncertain a curve is where a value was left out.

    1 is the error of one value. It is large at the two ends, where
    the curve has neighbors on one side only.
    """
    band = np.log(frequency)
    band = (band - band.mean()) / np.ptp(band)
    base = np.vander(band, 3)
    if cable:
        base = np.column_stack([base, frequency / frequency.max()])
    base = np.linalg.qr(base)[0]
    share = (base**2).sum(axis=1)
    return 1 / np.sqrt(np.maximum(1 - share, 0.01))


def usual_scatter(curves: Curves, use: NDArray) -> float:
    """Return the middle scatter of the spectra in use.

    It is corrected for the few values that check each curve, so it
    is the usual error of one value.
    """
    free = max(int(np.median(curves.free)), 1)
    # Middle value of the chi-square law (Wilson and Hilferty).
    middle = free * (1 - 2 / (9 * free)) ** 3
    chosen = curves.scatter[use] if use.any() else curves.scatter
    return float(np.median(chosen) * np.sqrt(free / middle))


def find_spikes(
    values: NDArray,
    limit: float,
    least: float,
    fit: Callable[[NDArray], Curves],
    error: NDArray,
    far: NDArray,
) -> tuple[NDArray, NDArray]:
    """Return the spikes, and the curves without them.

    Each value is compared with the curve through the other ones, so
    a spike can not hide itself. The worst one of a spectrum is taken
    out, and the rest is compared again. ``error`` is the least error
    of each spectrum, and ``far`` how uncertain the curve is at each
    frequency.
    """
    rows, count = values.shape
    spikes = np.zeros(values.shape, dtype=bool)
    curve = values
    todo = np.arange(rows)
    for _ in range(max(1, count // 4)):
        away = np.zeros((rows, count))
        for i in range(count):
            keep = ~spikes
            keep[:, i] = False
            other = fit(keep)
            jumps = np.abs(values - other.curve)
            jump = jumps[:, i].copy()
            jumps[~keep] = np.nan
            # The middle jump does not grow with a second spike.
            own = 1.4826 * np.nanmedian(jumps, axis=1)
            own *= np.sqrt(keep.sum(axis=1) / other.free)
            own = np.minimum(own, other.scatter)
            most = np.maximum(own, error) * far[i]
            most = np.maximum(limit * most, least)
            away[:, i] = np.where(jump > most, jump / most, 0)
        away[spikes] = 0
        worst = away[todo].argmax(axis=1)
        todo, worst = (
            part[away[todo, worst] > 0] for part in (todo, worst)
        )
        if not len(todo):
            break
        spikes[todo, worst] = True
        curve = fit(~spikes).curve
    return spikes, curve
