"""Inversion of a section: many blocks, tied to their neighbors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, eigh, solve_triangular

from ..api.progress import current_tracker
from ..api.typing import NDArray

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
    """

    n_known: int = 0
    scale: float = 1.0
    bounds: tuple[float, float] | None = None
    enough: float | None = None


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


def solve_smooth(
    change: NDArray,
    data: NDArray,
    lower: NDArray,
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
    lower : ndarray of shape (n_blocks, n_blocks)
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
    plain = solve_triangular(lower, change.T, lower=True).T
    # There are often more blocks than data, so this square matrix is
    # small and its eigenvectors are faster than an SVD.
    power, left = eigh(plain @ plain.T)
    power, left = np.maximum(power[::-1], 0), left[:, ::-1]
    seen = left.T @ data
    tried = _TRIED * power[0] * 1e-3
    first = least is None
    if first:
        least = 0.0
    tried = tried[tried >= min(least, tried[-1])]
    keep = power / (power + tried[:, None])
    misfit = (((1 - keep) * seen) ** 2).sum(axis=1)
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
    model = plain.T @ (left @ (seen / (power + scale * tried[best])))
    return (
        solve_triangular(lower, model, lower=True, trans="T"),
        float(tried[best]),
    )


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

    def trust(left: NDArray) -> NDArray:
        weight = np.ones(len(left))
        if robust:
            weight[real] = _trust(left[real])
        return weight

    model, history, models, sizes = start, [], [], []
    response, change = derive(model)
    converged = False
    least, refine = amount, amount is not None
    with current_tracker().stage(stage, max_iter) as progress:
        for count in range(max_iter):
            left = (observed - response) / error
            weight = trust(left)
            steep = links @ model
            tie = (
                1 / np.sqrt(steep**2 + _EDGE**2)
                if blocky
                else np.ones(len(steep))
            )
            if blocky or not count:
                rough = links.T @ (links * tie[:, None])
                rough /= np.trace(rough) / len(rough)
                # It keeps blocks that no data see near the start.
                rough[np.diag_indices_from(rough)] += (
                    _NEAR if refine else _TIE
                )
                lower = cho_factor(rough, lower=True)[0]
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
                least = amount / _COOLER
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
                rough: NDArray = rough,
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
                if count < _WARM:
                    continue
                converged = True
                break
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
            still = moved < 0.02 or slow
            if (
                tuning.enough is not None
                and sizes[-1] <= tuning.enough
            ):
                converged = True
                break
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
