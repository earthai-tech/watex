"""What all the models with a few positive parameters share."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from ..api.typing import NDArray
from ..base import BaseSurveyModel
from ..inversion import invert

# Half width of a 95% interval, in standard errors.
_WIDE = 1.96


class Parameter(NamedTuple):
    """One unknown, and what is expected of it before the data.

    A ``share`` stays between 0 and 1, the others are positive. The
    spread is a standard deviation of the logarithm, or of the logit
    of a share.
    """

    name: str
    expected: float
    spread: float
    share: bool = False

    def inside(self, value: Any) -> Any:
        """Go to the scale of the solver, which has no limit."""
        return logit(value) if self.share else np.log(value)

    def outside(self, value: Any) -> Any:
        """Come back from the scale of the solver."""
        return expit(value) if self.share else np.exp(value)


class CurveModel(BaseSurveyModel):
    """Base of the models fitted by least squares.

    A subclass calls ``_solve`` in ``fit``. It sets ``intervals_`` and
    returns the values of the parameters.
    """

    def _solve(
        self,
        predict: Callable[[NDArray], NDArray],
        observed: NDArray,
        error: NDArray,
        parameters: list[Parameter],
        starts: Iterable[Iterable[float]],
        log: list[str],
    ) -> NDArray:
        def outside(model: NDArray) -> NDArray:
            return np.array(
                [
                    p.outside(v)
                    for p, v in zip(parameters, model, strict=True)
                ]
            )

        def inside(values: Iterable[float]) -> NDArray:
            return np.array(
                [
                    p.inside(v)
                    for p, v in zip(parameters, values, strict=True)
                ]
            )

        solution = invert(
            lambda model: predict(outside(model)),
            observed,
            error=error,
            prior=inside(p.expected for p in parameters),
            spread=np.array([p.spread for p in parameters]),
            starts=[inside(start) for start in starts],
            max_iter=200,
        )
        if not solution.converged:
            log.append(
                "The solver stopped before its target. Check the data "
                "with `plot`."
            )
        self.misfit_ = float(
            np.sqrt(np.mean((solution.residual / error) ** 2))
        )
        if self.misfit_ > 2:
            log.append(
                f"The model misses the data by {self.misfit_:.1f} "
                "times their error. Another model may fit better, or "
                "the error is too small."
            )
        half = _WIDE * np.sqrt(np.diag(solution.covariance))
        self._model, self._covariance = (
            solution.model,
            solution.covariance,
        )
        self.intervals_ = pd.DataFrame(
            {
                "value": outside(solution.model),
                "low": outside(solution.model - half),
                "high": outside(solution.model + half),
            },
            index=[p.name for p in parameters],
        )
        return outside(solution.model)
