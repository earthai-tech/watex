from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..api.progress import current_tracker
from ..api.typing import NDArray

__all__ = ["Inversion", "invert"]


@dataclass(frozen=True)
class Inversion:
    """Result of :func:`invert`.

    Attributes
    ----------
    model : ndarray
        Best model found.
    covariance : ndarray
        Its covariance, from the linearized problem.
    residual : ndarray
        Observed minus predicted data.
    converged : bool
        Whether the solver reached its target.
    n_iter : int
        Number of model evaluations of the best start.
    """

    model: NDArray
    covariance: NDArray
    residual: NDArray
    converged: bool
    n_iter: int


def invert(
    predict: Callable[[NDArray], NDArray],
    observed: NDArray,
    *,
    error: float | NDArray,
    prior: NDArray,
    spread: NDArray,
    starts: Sequence[NDArray],
    max_iter: int = 100,
) -> Inversion:
    """Fit a model by least squares with a Gaussian prior.

    Parameters
    ----------
    predict : callable
        Returns the data that a model would give.
    observed : ndarray
        Measured data.
    error : float or ndarray
        Standard error of the data.
    prior, spread : ndarray
        Expected model, and how far from it the model may be
        (standard deviation).
    starts : sequence of ndarray
        Models to start from. The best result is kept, because one
        start can end in a local solution.
    max_iter : int, default=100
        Limit for each start.

    Returns
    -------
    Inversion
        When the data fit is worse than ``error``, the covariance is
        enlarged in proportion.
    """
    size = len(observed)
    tried = []
    with current_tracker().stage(
        "starting models", len(starts)
    ) as progress:
        for start in starts:
            found = least_squares(
                lambda m: np.concatenate(
                    [
                        (predict(m) - observed) / error,
                        (m - prior) / spread,
                    ]
                ),
                start,
                x_scale="jac",
                max_nfev=max_iter,
            )
            tried.append(found)
            progress.step(
                misfit=float(np.sqrt(np.mean(found.fun[:size] ** 2))),
                cost=float(found.cost),
                iterations=int(found.nfev),
            )
    best = min(tried, key=lambda solution: solution.cost)
    precision = np.diag(1 / np.asarray(spread) ** 2)
    data = best.jac[:size].T @ best.jac[:size]
    # Parameters the data really determine, out of all of them.
    used = np.trace(np.linalg.solve(data + precision, data))
    misfit = best.fun[:size] @ best.fun[:size]
    scale = max(1.0, misfit / max(size - used, 1.0))
    return Inversion(
        model=best.x,
        covariance=np.linalg.inv(data / scale + precision),
        residual=observed - predict(best.x),
        converged=best.status > 0,
        n_iter=best.nfev,
    )
