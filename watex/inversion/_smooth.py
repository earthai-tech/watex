"""Inversion of a section: many blocks, tied to their neighbors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import (
    eigvalsh_tridiagonal,
    lapack,
    solve_triangular,
    solveh_banded,
)
from scipy.sparse import csr_array, diags_array, eye_array

from ..api.progress import current_tracker
from ..api.typing import NDArray
from ._band import BandFactor

__all__ = [
    "SmoothInversion",
    "Tuning",
    "invert_smooth",
    "solve_smooth",
]

# Weights of the smoothing that are tried, in decades.
_TRIED = np.logspace(-5, 5, 101)
# In a robust fit, a residual above this many errors counts less, and
# one above the second limit much less. The first models are far from
# strong bodies: with a lower second limit, the measurements of a good
# clay would lose their weight before the model can follow them.
_LIMIT, _FAR = 2.0, 5.0
# A blocky ground lets differences above this part change freely.
_EDGE = 0.05
# Residual that the first model leaves, as a part of the data, and how
# much the smoothing can decrease at each iteration.
_BEGIN, _COOLER = 0.7, 5.0
# After a step that failed, more smoothing, then less but slower.
_WARMER, _SLOW, _TRIES = 4.0, 2.0, 3
# Largest change of a logarithm in one iteration.
_STEP = 4.0
# How much a model stays near a first guess, or near the result of
# another inversion, compared with the smoothing.
_TIE, _NEAR = 1e-4, 0.01
# After these first iterations, stop once the misfit gains less than
# this part. More iterations would only add extreme values.
_WARM, _GAIN = 4, 0.05


@dataclass(frozen=True)
class Tuning:
    """Finer settings of :func:`invert_smooth`.

    Attributes
    ----------
    n_known : int
        The last ``n_known`` data are not measurements but values that
        are known. They always count, and the misfit leaves them out.
    scale : float
        Smoothing, compared with the amount that the data choose.
    bounds : tuple of float, optional
        Lowest and highest value of the model.
    enough : float, optional
        Stop when the RMS difference to the data is below this value,
        in the unit of the data.
    still : float, default=0.02
        Stop when the model moves less than this in one iteration.
        Small changes between two dates need a lower value.
    cooling : float, default=5.0
        Largest decrease of the smoothing in one iteration.
    careful : bool, default=False
        When no step makes the model better, go on with more
        smoothing. By default, the inversion ends there.
    sharpness : float, optional
        From 0 to 1. The section is first smooth, then its changes
        come together in a few limits. With 1, a limit costs the same
        whatever its contrast, so a strong rock is not made weaker.
    edge : float, default=0.1
        With ``sharpness``: a change of the logarithm below this is
        not a limit.
    apart : ndarray, optional
        With ``sharpness``: distance between the blocks of each link.
    twins : bool, default=False
        With ``sharpness``: the model is two properties of the same
        blocks, one after the other, and the links too. A limit costs
        the same if one property changes there or both, so the two
        sections come to have the same limits.
    """

    n_known: int = 0
    scale: float = 1.0
    bounds: tuple[float, float] | None = None
    enough: float | None = None
    still: float = 0.02
    cooling: float = _COOLER
    careful: bool = False
    sharpness: float | None = None
    edge: float = 0.1
    apart: NDArray | None = None
    twins: bool = False

    @property
    def stages(self) -> list[tuple[float, float]]:
        """Power of the changes, and the smallest one, by stage.

        A power of 2 is the smooth style. The number of limits, which
        a power of 0 counts, has many solutions: the result depends on
        the start, so each stage begins from the one before.
        """
        if self.sharpness is None:
            return []
        power = 1 - self.sharpness
        return [
            (2.0, 1.0),
            (1.0, _EDGE),
            (power, 3 * self.edge),
            (power, self.edge),
        ]


@dataclass(frozen=True)
class SmoothInversion:
    """Result of :func:`invert_smooth`.

    Attributes
    ----------
    model : ndarray
        Logarithm of the resistivity of each block.
    predicted : ndarray
        Logarithm of the response of this model.
    weight : ndarray
        Weight of each measurement at the end, 1 for a good one.
    change : ndarray
        Derivatives of the response at the end.
    history : list of float
        Misfit after each iteration, in errors of the data.
    converged : bool
        Whether the model stopped changing.
    amount : float
        Amount of smoothing of the last iteration.
    models : list of ndarray
        Model after each iteration.
    sizes : list of float
        RMS difference after each iteration, in the unit of the data.
    """

    model: NDArray
    predicted: NDArray
    weight: NDArray
    change: NDArray
    history: list[float]
    converged: bool
    amount: float
    models: list[NDArray] = field(default_factory=list)
    sizes: list[float] = field(default_factory=list)


class _ThreeDiagonals:
    """A symmetric matrix turned so that it has three diagonals.

    One turn is enough for all the amounts of smoothing.
    """

    def __init__(self, matrix: NDArray, data: NDArray) -> None:
        size = len(matrix)
        work = int(lapack.dsytrd_lwork(size, lower=1)[0])
        turned, main, next_to, scale, info = lapack.dsytrd(
            matrix, lower=1, lwork=work
        )
        if info:  # pragma: no cover
            raise np.linalg.LinAlgError("The matrix is not valid.")
        self._turn = turned[1:, :-1], scale
        self._bands = np.vstack([main, np.append(next_to, 0)])
        self.power = np.maximum(
            eigvalsh_tridiagonal(main, next_to)[::-1], 0
        )
        self._data = self._apply(data, "T")

    def _apply(self, values: NDArray, side: str) -> NDArray:
        out = np.array(values, dtype=float)
        if len(out) > 1:
            rest = out[1:, None]
            out[1:] = lapack.dormqr("L", side, *self._turn, rest, 64)[
                0
            ][:, 0]
        return out

    def solve(self, amount: float) -> NDArray:
        """Solve with ``amount`` added to the diagonal."""
        bands = self._bands.copy()
        bands[0] += amount
        if len(self._data) == 1:
            return self._data / bands[0]
        return solveh_banded(
            bands, self._data, lower=True, check_finite=False
        )

    def turn_back(self, values: NDArray) -> NDArray:
        """Return a solution in the order of the data."""
        return self._apply(values, "N")


def solve_smooth(
    change: NDArray,
    data: NDArray,
    lower: NDArray | BandFactor,
    *,
    least: float | None = None,
    most: float | None = None,
    scale: float = 1.0,
) -> tuple[NDArray, float]:
    """Solve a linear problem with the best amount of smoothing.

    Generalized cross-validation chooses it: the model must predict
    measurements that it did not use. It needs no exact knowledge of
    the errors, which field files rarely give. If the errors are
    right, the data are not fitted better than them.

    Parameters
    ----------
    change, data : ndarray
        Derivatives and data, both divided by the errors.
    lower : ndarray of shape (n_blocks, n_blocks) or BandFactor
        Cholesky factor of the matrix of the smoothing.
    least : float, optional
        Smallest amount of smoothing. By default, that of a first
        model: only what the data see best.
    most : float, optional
        Largest amount that cross-validation can choose. Only data
        that are already well fitted get more.
    scale : float, default=1.0
        Smooth this many times more than the best amount.

    Returns
    -------
    model : ndarray
    amount : float
        The amount of smoothing, before ``scale``.
    """
    band = isinstance(lower, BandFactor)
    plain = (
        lower.solve_lower(change.T)
        if band
        else solve_triangular(lower, change.T, lower=True)
    ).T
    # There are often more blocks than data, so this square matrix is
    # small. It is faster with three diagonals than with eigenvectors.
    small = _ThreeDiagonals(plain @ plain.T, data)
    power = small.power
    tried = _TRIED * power[0] * 1e-3
    first = least is None
    if first:
        least = 0.0
    tried = tried[tried >= min(least, tried[-1])]
    keep = power / (power + tried[:, None])
    misfit = np.array(
        [np.sum((a * small.solve(a)) ** 2) for a in tried]
    )
    free = len(data) - keep.sum(axis=1)
    # Below 1, close to the end of the data, the score has no sense.
    score = misfit / np.maximum(free, 1) ** 2
    score[free <= 1] = np.inf
    if most is not None:
        score[tried > max(most, tried[0])] = np.inf
    if first:
        # Explain a part of the data, as large steps can go wrong.
        part = np.flatnonzero(misfit <= _BEGIN**2 * (data @ data))
        score[: part.max(initial=0)] = np.inf
        score[part.max(initial=0) + 1 :] = np.inf
    best = int(score.argmin())
    # Nor fit the data better than their errors: that would be noise.
    enough = np.flatnonzero(misfit <= len(data))
    if enough.size:
        best = max(best, int(enough[tried[enough].argmax()]))
    model = plain.T @ small.turn_back(small.solve(scale * tried[best]))
    model = (
        lower.solve_upper(model)
        if band
        else solve_triangular(lower, model, lower=True, trans="T")
    )
    return model, float(tried[best])


def invert_smooth(
    predict: Callable[[NDArray], NDArray],
    derive: Callable[[NDArray], tuple[NDArray, NDArray]],
    observed: NDArray,
    *,
    error: NDArray,
    links: NDArray,
    start: NDArray,
    robust: bool = True,
    blocky: bool = False,
    max_iter: int = 10,
    amount: float | None = None,
    stage: str = "inversion",
    tuning: Tuning | None = None,
) -> SmoothInversion:
    """Find the smoothest section that explains the data.

    Parameters
    ----------
    predict : callable
        Response of a model.
    derive : callable
        Response of a model and its derivatives.
    observed, error : ndarray
        Data and their usual error.
    links : ndarray of shape (n_links, n_blocks)
        Differences between neighbors that must stay small.
    start : ndarray
        First model.
    robust : bool, default=True
        Give less weight to measurements that do not fit the others.
    blocky : bool, default=False
        Accept sharp limits between zones.
    max_iter : int, default=10
        Largest number of iterations.
    amount : float, optional
        Only if ``start`` comes from another inversion: the smoothing
        of that inversion. The change from ``start`` is then at least
        as smooth. By default, ``start`` is only a first guess.
    stage : str, default="inversion"
        Name of this part of the work, for ``verbose``.
    tuning : Tuning, optional
        Finer settings.
    """
    tuning = tuning or Tuning()
    real = slice(len(observed) - tuning.n_known)
    links = csr_array(links)

    def trust(left: NDArray) -> NDArray:
        weight = np.ones(len(left))
        if robust:
            weight[real] = _trust(left[real])
        return weight

    stages = tuning.stages
    if stages:
        # The size of a link, to read the change that it sees.
        wide = np.sqrt(
            np.maximum(links.multiply(links).sum(axis=1) / 2, 1e-300)
        )
        apart = np.ones(len(wide))
        if tuning.apart is not None:
            apart = tuning.apart / np.median(tuning.apart)
    number, since, lost, cooler = 0, 0, 0, tuning.cooling
    model, history, models, sizes = start, [], [], []
    response, change = derive(model)
    converged = False
    least, refine = amount, amount is not None
    with current_tracker().stage(stage, max_iter) as progress:
        for count in range(max_iter):
            left = (observed - response) / error
            weight = trust(left)
            steep = links @ model
            tie = np.ones(len(steep))
            if stages:
                power, edge = stages[number]
                if power < 2:
                    away = (steep / wide) ** 2
                    if tuning.twins:
                        half = len(away) // 2
                        away = np.tile(away[:half] + away[half:], 2)
                    away = away + edge**2
                    tie = apart * away ** (power / 2 - 1)
            elif blocky:
                tie = 1 / np.sqrt(steep**2 + _EDGE**2)
            if blocky or stages or not count:
                rough = links.T @ diags_array(tie) @ links
                rough /= rough.diagonal().mean()
                # It keeps blocks that no data see near the start.
                rough = rough + (
                    _NEAR if refine else _TIE
                ) * eye_array(len(model))
                lower = BandFactor(rough)
            part = np.sqrt(weight) / error
            aim, amount = solve_smooth(
                change * part[:, None],
                (observed - response + change @ (model - start))
                * part,
                lower,
                least=least,
                # A uniform section often looks best to
                # cross-validation at first, even when the data say
                # that it is wrong.
                most=None
                if refine
                else least
                if count < _WARM
                else least and 25 * least,
                scale=tuning.scale,
            )
            # The derivatives are those of the previous model, so
            # detail comes little by little.
            if not refine:
                least = amount / cooler
            # Extreme changes come from the linear problem, not data.
            step = start + aim - model
            if refine:
                step *= min(1, 1 / max(np.abs(step).max(), 1e-12))
            else:
                step = np.clip(step, -_STEP, _STEP)

            def cost(
                tried: NDArray,
                found: NDArray,
                weight: NDArray = weight,
                rough: csr_array = rough,
                amount: float = tuning.scale * amount,
            ) -> float:
                gap = (observed - found) / error
                away = tried - start
                return weight @ gap**2 + amount * away @ rough @ away

            before = cost(model, response)
            for part_of_step in (1.0, 0.5, 0.25, 0.1):
                tried = model + part_of_step * step
                if tuning.bounds is not None:
                    tried = np.clip(tried, *tuning.bounds)
                # Most often the full step is good, and one solution
                # gives the response and the next derivatives.
                slope = None
                if part_of_step == 1:
                    found, slope = derive(tried)
                else:
                    found = predict(tried)
                after = cost(tried, found)
                if after < before:
                    break
            else:
                gap = (observed - response) / error
                size = _rms(gap[real], weight[real])
                progress.step(
                    misfit=size, change=0.0, smoothing=amount
                )
                if tuning.careful and lost < _TRIES:
                    lost += 1
                    least, cooler = _WARMER * amount, _SLOW
                    continue
                if count < _WARM:
                    continue
                if number + 1 < len(stages):
                    number, since, lost = number + 1, count, 0
                    continue
                converged = True
                break
            lost = 0
            moved = np.sqrt(np.mean((tried - model) ** 2))
            progress.debug(
                f"{part_of_step:.0%} of the step was kept, cost "
                f"{before:.4g} to {after:.4g}"
            )
            response, change = (
                derive(tried) if slope is None else (found, slope)
            )
            model = tried
            left = (observed - response) / error
            weight = trust(left)
            history.append(_rms(left[real], weight[real]))
            models.append(model)
            sizes.append(
                _rms((observed - response)[real], weight[real])
            )
            progress.step(
                misfit=history[-1],
                change=float(moved),
                smoothing=amount,
            )
            gain = (
                1 - history[-1] / history[-2]
                if len(history) > 1
                else 1.0
            )
            # A shortened step gains little, even far from the end.
            slow = gain < _GAIN and part_of_step == 1.0
            still = moved < tuning.still or slow
            if (
                tuning.enough is not None
                and sizes[-1] <= tuning.enough
            ):
                converged = True
                break
            if still and number + 1 < len(stages):
                wait = 1 if number else _WARM
                if count - since >= wait or history[-1] <= 1:
                    number, since = number + 1, count
                continue
            if still and (count >= _WARM or history[-1] <= 1):
                converged = True
                break
        progress.end(
            "converged" if converged else "stopped at `max_iter`"
        )
    left = (observed - response) / error
    return SmoothInversion(
        model=model,
        predicted=response,
        weight=trust(left),
        change=change,
        history=history,
        converged=converged,
        amount=float(amount),
        models=models,
        sizes=sizes,
    )


def _rms(left: NDArray, weight: NDArray) -> float:
    return float(np.sqrt(np.average(left**2, weights=weight)))


def _trust(left: NDArray) -> NDArray:
    """Return a weight for each residual, given in errors."""
    # The errors of a file can be too small, so measure them too.
    usual = max(1.0, 1.4826 * float(np.median(np.abs(left))))
    away = np.maximum(np.abs(left) / usual, 1e-12)
    # With both, a very wrong value cannot pull more when it is worse.
    return np.minimum(1, _LIMIT / away) * np.minimum(1, _FAR / away)
