from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    MetaEstimatorMixin,
    RegressorMixin,
    clone,
    is_classifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils import (
    _safe_indexing,
    check_consistent_length,
    column_or_1d,
)
from sklearn.utils.validation import check_is_fitted

from ..api.docs import SHARED_DOCS
from ..api.progress import Tracked, current_tracker
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import (
    COUNT,
    FRACTION,
    NUMBER,
    YES_NO,
    HasMethods,
    validate_params,
)
from ..decorators import with_docs
from ..exceptions import ValidationError

_BARBER = Reference(
    authors=(
        "Barber, Rina Foygel",
        "Candès, Emmanuel J.",
        "Ramdas, Aaditya",
        "Tibshirani, Ryan J.",
    ),
    year=2021,
    title="Predictive inference with the jackknife+",
    journal="The Annals of Statistics",
    volume="49",
    doi="10.1214/20-AOS1965",
)

_DOCS = {
    "verbose": SHARED_DOCS["verbose"],
    "coverage": """
        coverage : float, default=0.9
            Part of the new sites whose true value must be inside.
        """,
    "cv": """
        cv : int or splitter, default=5
            How the known sites are split to measure the errors. For
            new areas, use ``SpatialBlockKFold`` and give the
            coordinates as ``groups`` in ``fit``.
        """,
    "fit": """
        X : DataFrame or array-like of shape (n_sites, n_features)
            Features.
        y : array-like of shape (n_sites,)
            Known results.
        groups : array-like, optional
            Given to ``cv``, such as the coordinates of the sites.
        """,
    "calibrate": """
        Measure the errors again, on sites that the model never saw.

        It replaces the errors found by ``fit``. Use it when you have
        boreholes from the area where you will predict.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_sites, n_features)
            Features.
        y : array-like of shape (n_sites,)
            Known results.
        """,
    "now": """
        coverage : float, optional
            Another coverage than the one of the object.
        """,
    "notes": """
        The coverage is an average over sites like the known ones. It
        is not a promise for one site, nor for a different geology.
        Measure it with :func:`check_coverage`.
        """,
}


class _Conformal(MetaEstimatorMixin, Tracked, BaseEstimator):
    """What the regressor and the classifier share."""

    estimator: Any
    coverage: float
    cv: Any

    def _out_of_fold(
        self, X: Any, y: NDArray, groups: Any, default: Any
    ) -> Iterator[tuple[Any, NDArray]]:
        """Yield a model and the sites it never saw."""
        cv = self.cv
        if isinstance(cv, (int, np.integer)):
            cv = default(
                max(2, min(cv, len(y))), shuffle=True, random_state=0
            )
        folds = list(cv.split(X, y, groups))
        for train, test in current_tracker().loop(folds, "errors"):
            model = clone(self.estimator)
            yield model.fit(_safe_indexing(X, train), y[train]), test

    def _publish(self) -> None:
        for name in ("n_features_in_", "feature_names_in_"):
            if hasattr(self.estimator_, name):
                setattr(self, name, getattr(self.estimator_, name))

    def predict(self, X: Any) -> NDArray:
        """Predict one value for each site, like ``estimator``."""
        check_is_fitted(self)
        return self.estimator_.predict(X)


@register(
    "uncertainty.conformal",
    summary="Prediction intervals for any model",
    status="experimental",
    assumptions=(
        "New sites are like the known ones. The errors come from "
        "cross-validation, so the coverage is close to the target, "
        "not guaranteed. The width follows the predicted value."
    ),
    reference=_BARBER,
)
@with_docs(_DOCS)
class ConformalRegressor(RegressorMixin, _Conformal):
    """Give an interval around the prediction of any model.

    Parameters
    ----------
    estimator : estimator
        A WATex or scikit-learn regressor.
    %(coverage)s
    %(cv)s
    scaled : bool, default=True
        Make the interval wider where the prediction is larger, as the
        errors of flows usually are. With False, all the intervals
        have the same width.
    %(verbose)s

    Attributes
    ----------
    estimator_ : estimator
        The model, fitted on all the known sites.
    errors_ : ndarray
        Result minus prediction at known sites that the model did not
        see. Divided by the size of the prediction if ``scaled``.
    errors_unscaled_ : ndarray of shape (n_sites,)
        The same in the unit of the result, one for each site of
        ``fit``. Missing (NaN) where ``cv`` did not test the site.
    minimum_ : float
        No interval goes below it: 0 when no known result is
        negative.

    See Also
    --------
    check_coverage : Measure the coverage that you really get.

    Notes
    -----
    %(notes)s

    Examples
    --------
    >>> import watex as wx
    >>> from watex.uncertainty import ConformalRegressor
    >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
    >>> X, flow = X[flow > 0], flow[flow > 0]
    >>> ridge = wx.GroundwaterRegressor("ridge", features=["power"])
    >>> model = ConformalRegressor(ridge, coverage=0.8).fit(X, flow)
    >>> list(model.predict_interval(X[:2]).columns)
    ['prediction', 'low', 'high']
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "estimator": [HasMethods(["fit", "predict"])],
        "coverage": FRACTION,
        "cv": "no_validation",
        "scaled": YES_NO,
    }

    def __init__(
        self,
        estimator: Any,
        *,
        coverage: float = 0.9,
        cv: Any = 5,
        scaled: bool = True,
        verbose: int | bool | None = None,
    ) -> None:
        self.estimator = estimator
        self.coverage = coverage
        self.cv = cv
        self.scaled = scaled
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self, X: Any, y: ArrayLike, groups: Any = None
    ) -> ConformalRegressor:
        """Fit the model and measure its errors.

        Parameters
        ----------
        %(fit)s
        """
        X = _to_rows(X)
        # First, so that wrong data get the message of the model.
        with current_tracker().stage("model"):
            self.estimator_ = clone(self.estimator).fit(X, y)
        y = column_or_1d(y, warn=True).astype(float)
        self._publish()
        self._unit = float(np.median(np.abs(y))) or 1.0
        self.minimum_ = 0.0 if y.min() >= 0 else -np.inf
        gaps, errors = np.full((2, len(y)), np.nan)
        for model, test in self._out_of_fold(X, y, groups, KFold):
            found = model.predict(_safe_indexing(X, test))
            gaps[test] = y[test] - found
            errors[test] = self._error(found, y[test])
        self.errors_unscaled_ = gaps
        seen = ~np.isnan(errors)
        self.errors_ = errors[seen]
        self._pairs = (y - gaps)[seen], y[seen]
        return self

    @with_docs(_DOCS)
    def calibrate(self, X: Any, y: ArrayLike) -> ConformalRegressor:
        """%(calibrate)s"""
        check_is_fitted(self)
        y = column_or_1d(y).astype(float)
        found = self.predict(X)
        self.errors_ = self._error(found, y)
        self._pairs = found, y
        return self

    @validate_params({"recent": [*COUNT, None]})
    def update(
        self, X: Any, y: ArrayLike, *, recent: int | None = None
    ) -> ConformalRegressor:
        """Add the errors at new places or days to the known ones.

        Use it when results arrive one after the other. The model
        itself does not change, only the width of its intervals.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_sites, n_features)
            Features, in the order of time.
        y : array-like of shape (n_sites,)
            Their results, which the model never saw.
        recent : int, optional
            Keep only this number of errors, the last ones, so that
            the interval follows a change. By default, all of them.

        Returns
        -------
        ConformalRegressor
            The same object.
        """
        check_is_fitted(self)
        y = column_or_1d(y).astype(float)
        found = self.predict(X)
        last = slice(-recent if recent else None, None)
        errors = np.r_[self.errors_, self._error(found, y)]
        before, results = self._pairs
        self.errors_ = errors[last]
        self._pairs = (
            np.r_[before, found][last],
            np.r_[results, y][last],
        )
        return self

    @with_docs(_DOCS)
    @validate_params(
        {
            "coverage": [*FRACTION, None],
        }
    )
    def predict_interval(
        self, X: Any, *, coverage: float | None = None
    ) -> pd.DataFrame:
        """Return the prediction and its interval.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_sites, n_features)
            Features of the new sites.
        %(now)s

        Returns
        -------
        DataFrame
            ``prediction``, ``low`` and ``high`` for each site.
        """
        found = self.predict(X)
        wanted = self.coverage if coverage is None else coverage
        half = _quantile(np.abs(self.errors_), wanted)
        half = half * self._size(found)
        return pd.DataFrame(
            {
                "prediction": np.maximum(found, self.minimum_),
                "low": np.maximum(found - half, self.minimum_),
                "high": np.maximum(found + half, self.minimum_),
            },
            index=getattr(X, "index", None),
        )

    @validate_params(
        {
            "value": NUMBER,
        }
    )
    def predict_chance(self, X: Any, value: float) -> NDArray:
        """Return the chance that the result is more than a value.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_sites, n_features)
            Features of the new sites.
        value : float
            For example the lowest flow that is useful.

        Returns
        -------
        ndarray of shape (n_sites,)
            From 0 to 1. It is learned from the known sites: how often
            the result was above ``value`` when the model, without
            seeing the site, predicted about the same.
        """
        new = self.predict(X)
        found, y = self._pairs
        above = y > value
        # One more site, half on each side: never 0 or 1.
        usual = (above.sum() + 0.5) / (len(y) + 1)
        if above.all() or not above.any():
            return np.full(len(new), usual)
        curve = LogisticRegression().fit(self._level(found), above)
        if curve.coef_[0, 0] <= 0:
            # The predictions say nothing about this value.
            return np.full(len(new), usual)
        return curve.predict_proba(self._level(new))[:, 1]

    def _level(self, found: NDArray) -> NDArray:
        """Return predictions on a scale that suits small and large.

        The factor makes the penalty of the logistic curve negligible.
        """
        return 10 * np.arcsinh(5 * found / self._unit).reshape(-1, 1)

    def _size(self, found: NDArray) -> NDArray:
        """Return the scale of the error for each prediction."""
        if not self.scaled:
            return np.ones(len(found))
        return np.abs(found) + self._unit

    def _error(self, found: NDArray, y: NDArray) -> NDArray:
        check_consistent_length(found, y)
        return (y - found) / self._size(found)


@register(
    "uncertainty.conformal_classes",
    summary="Sets of possible classes for any model",
    status="experimental",
    assumptions=(
        "New sites are like the known ones. The errors come from "
        "cross-validation."
    ),
    reference=_BARBER,
)
@with_docs(_DOCS)
class ConformalClassifier(ClassifierMixin, _Conformal):
    """Give all the classes that are possible at a site.

    One class means that the model is sure. Several classes mean that
    the features can not separate them.

    Parameters
    ----------
    estimator : estimator
        A WATex or scikit-learn classifier with ``predict_proba``.
    %(coverage)s
    %(cv)s
    by_class : bool, default=True
        Reach the coverage in each class. With False, it is reached on
        average, and a rare class can be missed often.
    %(verbose)s

    Attributes
    ----------
    estimator_ : estimator
        The model, fitted on all the known sites.
    classes_ : ndarray
        The classes.
    errors_ : DataFrame
        ``class`` of each known site, and ``error``: 1 minus the
        probability that the model gave to this class without seeing
        the site.

    See Also
    --------
    check_coverage : Measure the coverage that you really get.

    Notes
    -----
    %(notes)s

    Examples
    --------
    >>> import watex as wx
    >>> from watex.uncertainty import ConformalClassifier
    >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
    >>> model = wx.GroundwaterClassifier("logistic")
    >>> model = model.set_params(features=["power"])
    >>> sets = ConformalClassifier(model).fit(X, flow > 1)
    >>> sets.predict_set(X[:2]).shape
    (2, 2)
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "estimator": [HasMethods(["fit"])],
        "coverage": FRACTION,
        "cv": "no_validation",
        "by_class": YES_NO,
    }

    def __init__(
        self,
        estimator: Any,
        *,
        coverage: float = 0.9,
        cv: Any = 5,
        by_class: bool = True,
        verbose: int | bool | None = None,
    ) -> None:
        self.estimator = estimator
        self.coverage = coverage
        self.cv = cv
        self.by_class = by_class
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self, X: Any, y: ArrayLike, groups: Any = None
    ) -> ConformalClassifier:
        """Fit the model and measure its errors.

        Parameters
        ----------
        %(fit)s
        """
        X = _to_rows(X)
        with current_tracker().stage("model"):
            self.estimator_ = clone(self.estimator).fit(X, y)
        if not hasattr(self.estimator_, "predict_proba"):
            raise ValidationError(
                "`estimator` must have `predict_proba`. For "
                "GroundwaterClassifier, use 'random_forest' or "
                "'logistic'."
            )
        y = column_or_1d(y, warn=True)
        self._publish()
        self.classes_ = self.estimator_.classes_
        parts = [
            self._error(model, _safe_indexing(X, test), y[test])
            for model, test in self._out_of_fold(
                X, y, groups, StratifiedKFold
            )
        ]
        self.errors_ = pd.concat(parts, ignore_index=True)
        return self

    @with_docs(_DOCS)
    def calibrate(self, X: Any, y: ArrayLike) -> ConformalClassifier:
        """%(calibrate)s"""
        check_is_fitted(self)
        self.errors_ = self._error(self.estimator_, X, column_or_1d(y))
        return self

    def predict_proba(self, X: Any) -> NDArray:
        """Return the probabilities of ``estimator``."""
        check_is_fitted(self)
        return self.estimator_.predict_proba(X)

    @with_docs(_DOCS)
    @validate_params(
        {
            "coverage": [*FRACTION, None],
        }
    )
    def predict_set(
        self, X: Any, *, coverage: float | None = None
    ) -> pd.DataFrame:
        """Return which classes are possible at each site.

        Parameters
        ----------
        X : DataFrame or array-like of shape (n_sites, n_features)
            Features of the new sites.
        %(now)s

        Returns
        -------
        DataFrame of bool
            One column for each class. The most probable class is
            always possible. So is a class with too few known sites to
            measure its errors.
        """
        wanted = self.coverage if coverage is None else coverage
        proba = self.predict_proba(X)
        errors = self.errors_["error"].to_numpy()
        if self.by_class:
            known = self.errors_["class"].to_numpy()
            limits = np.array(
                [
                    _quantile(
                        errors[known == name], wanted, strict=False
                    )
                    for name in self.classes_
                ]
            )
        else:
            limits = _quantile(errors, wanted)
        possible = 1 - proba <= limits + 1e-12
        possible[np.arange(len(proba)), proba.argmax(axis=1)] = True
        return pd.DataFrame(
            possible,
            columns=self.classes_,
            index=getattr(X, "index", None),
        )

    def _error(self, model: Any, X: Any, y: NDArray) -> pd.DataFrame:
        # A fold can miss a class. It then has the probability 0.
        proba = pd.DataFrame(
            model.predict_proba(X), columns=model.classes_
        ).reindex(columns=self.classes_, fill_value=0.0)
        check_consistent_length(proba, y)
        where = proba.columns.get_indexer(y)
        if (where < 0).any():
            raise ValidationError(
                "`y` has a class that the model does not know."
            )
        given = proba.to_numpy()[np.arange(len(y)), where]
        return pd.DataFrame({"class": y, "error": 1 - given})


def check_coverage(
    model: ConformalRegressor | ConformalClassifier,
    X: Any,
    y: ArrayLike,
    *,
    cv: Any = 5,
    groups: Any = None,
) -> pd.DataFrame:
    """Measure the coverage on sites that the model never saw.

    Parameters
    ----------
    model : ConformalRegressor or ConformalClassifier
        It is not modified.
    X, y : array-like
        Features and known results.
    cv : int or splitter, default=5
        How to choose the sites to test. For new areas, use
        ``SpatialBlockKFold``.
    groups : array-like, optional
        Given to ``cv``, and to the model.

    Returns
    -------
    DataFrame
        For all the sites, then for each class, or for the low, middle
        and high predictions: number of ``sites``, real ``coverage``
        and usual ``size``. The size is the median width of the
        intervals, or the mean number of classes in a set.

    Examples
    --------
    >>> import watex as wx
    >>> from watex.uncertainty import (
    ...     ConformalRegressor,
    ...     check_coverage,
    ... )
    >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
    >>> ridge = wx.GroundwaterRegressor("ridge", features=["power"])
    >>> table = check_coverage(ConformalRegressor(ridge), X, flow)
    >>> list(table.index)
    ['all', 'low', 'middle', 'high']
    """
    classes = is_classifier(model)
    y = column_or_1d(y)
    if isinstance(cv, (int, np.integer)):
        kind = StratifiedKFold if classes else KFold
        cv = kind(cv, shuffle=True, random_state=1)
    parts = []
    folds = list(cv.split(X, y, groups))
    for train, test in current_tracker().loop(folds, "coverage"):
        near = (
            None if groups is None else _safe_indexing(groups, train)
        )
        fitted = clone(model).fit(
            _safe_indexing(X, train), y[train], near
        )
        new, truth = _safe_indexing(X, test), y[test]
        if classes:
            sets = fitted.predict_set(new)
            where = sets.columns.get_indexer(truth)
            table = sets.to_numpy()
            inside = (where >= 0) & table[np.arange(len(test)), where]
            size, by = table.sum(axis=1), truth
        else:
            found = fitted.predict_interval(new)
            inside = found["low"].to_numpy() <= truth
            inside &= truth <= found["high"].to_numpy()
            size = (found["high"] - found["low"]).to_numpy()
            by = found["prediction"].to_numpy()
        parts.append(
            pd.DataFrame({"inside": inside, "size": size, "by": by})
        )
    table = pd.concat(parts, ignore_index=True)
    if not classes:
        rank = table["by"].rank(pct=True)
        table["by"] = pd.cut(
            rank,
            [0, 1 / 3, 2 / 3, 1],
            labels=["low", "middle", "high"],
        )
    groups_of = [
        ("all", table),
        *table.groupby("by", observed=True),
    ]
    usual = "mean" if classes else "median"
    return pd.DataFrame(
        {
            "sites": [len(t) for _, t in groups_of],
            "coverage": [t["inside"].mean() for _, t in groups_of],
            "size": [t["size"].agg(usual) for _, t in groups_of],
        },
        index=[name for name, _ in groups_of],
    )


def _quantile(
    errors: NDArray, coverage: float, *, strict: bool = True
) -> float:
    """Return the error that ``coverage`` of new sites do not pass."""
    # The tiny number removes the rounding of, for example, 10 * 0.9.
    rank = int(np.ceil((len(errors) + 1) * coverage - 1e-9))
    if rank <= len(errors):
        return float(np.sort(errors)[rank - 1])
    if strict:
        least = int(np.ceil(coverage / (1 - coverage) - 1e-9))
        raise ValidationError(
            f"{len(errors)} known site(s) are not enough for a "
            f"coverage of {coverage:g}. It needs {least}."
        )
    return np.inf


def _to_rows(X: Any) -> Any:
    """Return data whose rows can be selected."""
    if issparse(X):
        raise TypeError(
            "Sparse input is not supported. Use X.toarray() to "
            "convert it to a dense array."
        )
    return X if hasattr(X, "iloc") else np.asarray(X)
