from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score
from sklearn.utils.validation import check_is_fitted, validate_data

from ..api.docs import SHARED_DOCS
from ..api.progress import Tracked
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..decorators import with_docs
from ..exceptions import ValidationError


@register(
    "sip.permeability",
    summary="Permeability from induced polarization, by a power law",
    assumptions=(
        "One power law for all the samples. Weller et al. found "
        "different laws for sandstones and loose sands, so fit them "
        "separately."
    ),
    reference=Reference(
        authors=(
            "Weller, Andreas",
            "Slater, Lee",
            "Binley, Andrew",
            "Nordsiek, Sven",
            "Xu, S.",
        ),
        year=2015,
        title=(
            "Permeability prediction based on induced polarization: "
            "Insights from measurements on sandstone and "
            "unconsolidated samples spanning a wide permeability range"
        ),
        journal="Geophysics",
        volume="80",
        pages="D161-D173",
        doi="10.1190/geo2014-0368.1",
    ),
)
@with_docs(SHARED_DOCS)
class SIPPermeabilityRegressor(RegressorMixin, Tracked, BaseEstimator):
    """Predict permeability from the electrical properties of samples.

    The law is ``k = c * x1**p1 * x2**p2...``. Usual features are the
    formation factor with the imaginary conductivity, or with the
    relaxation time. The exponents come from your samples: no published
    law holds for all rocks.

    Parameters
    ----------
    %(verbose)s

    Attributes
    ----------
    constant_ : float
        ``c``, in the unit of the permeability.
    exponents_ : ndarray
        One for each feature.
    spread_ : float
        Usual error on the samples, in powers of ten. With 0.5, the
        permeability is known within a factor of 3.
    n_features_in_ : int
        Number of features.

    Notes
    -----
    ``score`` is the R2 of the logarithm of the permeability.
    Otherwise the largest values alone would decide it.

    Examples
    --------
    >>> import numpy as np
    >>> from watex.petrophysics import SIPPermeabilityRegressor
    >>> X = np.array([[5, 1e-5], [10, 2e-5], [20, 1e-5], [8, 5e-5]])
    >>> k = 1e-20 / X[:, 0] / X[:, 1] ** 2
    >>> model = SIPPermeabilityRegressor().fit(X, k)
    >>> model.exponents_.round(2).tolist()
    [-1.0, -2.0]
    """

    def __init__(self, *, verbose: int | bool | None = None) -> None:
        self.verbose = verbose

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.positive_only = True
        tags.target_tags.positive_only = True
        return tags

    def fit(self, X: Any, y: ArrayLike) -> SIPPermeabilityRegressor:
        """Find the power law.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_features)
            Positive features.
        y : array-like of shape (n_samples,)
            Permeability or hydraulic conductivity, in any unit.
        """
        X, y = validate_data(
            self, X, y, y_numeric=True, ensure_min_samples=2
        )
        if (y <= 0).any():
            raise ValidationError(
                "The permeability must be positive in all the samples."
            )
        logs, target = self._logs(X), np.log10(y)
        center = logs.mean(axis=0)
        self.exponents_ = np.linalg.lstsq(
            logs - center, target - target.mean(), rcond=None
        )[0]
        self._level = float(target.mean() - center @ self.exponents_)
        self.constant_ = float(10**self._level)
        gap = target - self._level - logs @ self.exponents_
        free = max(len(y) - X.shape[1] - 1, 1)
        self.spread_ = float(np.sqrt(gap @ gap / free))
        return self

    def predict(self, X: Any) -> NDArray:
        """Return the permeability, in the unit of ``fit``.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_samples, n_features)
            The same features as in ``fit``.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return 10 ** (self._level + self._logs(X) @ self.exponents_)

    def score(
        self, X: Any, y: ArrayLike, sample_weight: Any = None
    ) -> float:
        """Return the R2 of the logarithm of the permeability."""
        return r2_score(
            np.log10(y),
            np.log10(self.predict(X)),
            sample_weight=sample_weight,
        )

    @staticmethod
    def _logs(X: NDArray) -> NDArray:
        if (X <= 0).any():
            raise ValidationError(
                "Negative values in data: all the features must be "
                "positive. Give the absolute value of the imaginary "
                "conductivity."
            )
        return np.log10(X)
