from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    RegressorMixin,
    clone,
)
from sklearn.compose import make_column_transformer
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.utils import check_consistent_length, column_or_1d
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ..api.docs import SHARED_DOCS
from ..api.progress import Tracked, current_tracker
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import SEED
from ..decorators import with_docs
from ..exceptions import ValidationError, WatexWarning
from ..utils.validation import check_option

# Columns of WATex tables that a model must not learn from by default.
_LEFT_OUT = {
    "borehole": "a name",
    "station": "a position",
    "easting": "a position",
    "northing": "a position",
    "longitude": "a position",
    "latitude": "a position",
    "lwi": "known only after drilling",
}
# A repeated value is suspect when it nearly always goes with one
# result, and this could hardly happen by chance.
_PURE = 0.95
_CHANCE = 1e-6
_REPEATED = 5

_DOCS = SHARED_DOCS | {
    "features": """
        features : list of str, optional
            Columns to learn from. By default, all the columns except
            the name and position of the site, and ``lwi``, which is
            known only after drilling.
        """,
    "attributes": """
        features_ : list of str
            Columns the model uses, when ``X`` is a DataFrame.
        pipeline_ : Pipeline
            The fitted scikit-learn model, with the preparation of the
            data.
        fit_log_ : list of str
            What WATex decided, and what to check in the data.
        """,
    "Xy": """
        X : DataFrame or array-like of shape (n_sites, n_features)
            Features. Text columns, such as the shape of the anomaly,
            work. Missing values are replaced by the usual one.
        """,
}


class _GroundwaterModel(Tracked, BaseEstimator):
    """What the classifier and the regressor share."""

    _models: ClassVar[dict[str, Callable[..., Any]]] = {}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "estimator": "no_validation",
        "features": ["array-like", None],
        "random_state": SEED,
    }

    def __init__(
        self,
        estimator: Any = "random_forest",
        *,
        features: Sequence[str] | None = None,
        random_state: Any = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.estimator = estimator
        self.features = features
        self.random_state = random_state
        self.verbose = verbose

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.input_tags.string = True
        return tags

    def _fit(self, X: Any, y: NDArray) -> None:
        self.fit_log_: list[str] = []
        tracker = current_tracker()
        with tracker.stage("features"):
            X, prepare = self._start(X, y)
        tracker.info(f"{X.shape[0]} rows, {X.shape[1]} features")
        with tracker.stage("model"):
            self.pipeline_ = Pipeline(
                [("prepare", prepare), ("model", self._make())]
            ).fit(X, y)

    def _start(
        self,
        X: Any,
        y: NDArray,
        known: Any = slice(None),
    ) -> tuple[Any, Any]:
        """Choose the features, and how to prepare them.

        ``known`` are the rows with a result, which ``y`` holds.
        """
        log = self.fit_log_
        if isinstance(X, pd.DataFrame):
            X = self._choose(X, log)
            self.features_ = list(X.columns)
            validate_data(self, X, skip_check_array=True)
            text = [
                c
                for c in X
                if not pd.api.types.is_numeric_dtype(X[c])
                or pd.api.types.is_bool_dtype(X[c])
            ]
            numbers = [c for c in X if c not in text]
            _look_for_leaks(X.loc[known, numbers], y, log)
        else:
            if self.features is not None:
                raise ValidationError(
                    "`features` needs a DataFrame with column names."
                )
            X = validate_data(
                self,
                X,
                dtype="numeric",
                ensure_all_finite="allow-nan",
            )
            text, numbers = [], list(range(X.shape[1]))
        prepare = make_column_transformer(
            (
                make_pipeline(
                    SimpleImputer(
                        strategy="median", keep_empty_features=True
                    ),
                    StandardScaler(),
                ),
                numbers,
            ),
            (OneHotEncoder(handle_unknown="ignore"), text),
        )
        return X, prepare

    def _make(self) -> Any:
        if isinstance(self.estimator, str):
            name = check_option(
                self.estimator, self._models, "estimator"
            )
            return self._models[name](self.random_state)
        if not hasattr(self.estimator, "fit"):
            raise ValidationError(
                "`estimator` must be one of "
                f"{', '.join(map(repr, self._models))}, or a "
                f"scikit-learn model. Got {self.estimator!r}."
            )
        model = clone(self.estimator)
        if (
            self.random_state is not None
            and model.get_params().get("random_state", 0) is None
        ):
            model.set_params(random_state=self.random_state)
        return model

    def _choose(self, X: pd.DataFrame, log: list) -> pd.DataFrame:
        if self.features is not None:
            return _take(X, list(self.features))
        out = [c for c in X if str(c).lower() in _LEFT_OUT]
        if out and len(out) < X.shape[1]:
            log += [
                f"{c!r} was left out: it is "
                f"{_LEFT_OUT[str(c).lower()]}."
                for c in out
            ]
            return X.drop(columns=out)
        return X

    def _prepare(self, X: Any) -> Any:
        check_is_fitted(self)
        if hasattr(self, "features_") and isinstance(X, pd.DataFrame):
            return _take(X, self.features_)
        return validate_data(
            self,
            X,
            reset=False,
            dtype="numeric",
            ensure_all_finite="allow-nan",
        )

    @with_docs(_DOCS)
    def predict(self, X: Any) -> NDArray:
        """Predict at new sites.

        Parameters
        ----------
        %(Xy)s

        Returns
        -------
        ndarray of shape (n_sites,)
        """
        X = self._prepare(X)
        return self.pipeline_.predict(X)


@with_docs(_DOCS)
class GroundwaterClassifier(ClassifierMixin, _GroundwaterModel):
    """Predict the class of a site, such as dry or productive.

    Parameters
    ----------
    estimator : str or estimator, default="random_forest"
        ``"random_forest"``, ``"svm"``, ``"logistic"``, or any
        scikit-learn classifier.
    %(features)s
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    classes_ : ndarray
        The classes.
    %(attributes)s

    See Also
    --------
    flow_classes : Turn flow rates into classes.
    validate_spatially : Measure how good the model is in new areas.

    Examples
    --------
    >>> import watex as wx
    >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
    >>> wet = flow > 0
    >>> X, y = X[wet], wx.flow_classes(flow[wet])
    >>> model = wx.GroundwaterClassifier(random_state=0).fit(X, y)
    >>> model.predict(X[:3]).shape
    (3,)
    """

    _models = {
        "random_forest": lambda seed: RandomForestClassifier(
            300, min_samples_leaf=3, random_state=seed
        ),
        "svm": lambda seed: SVC(C=2.0, random_state=seed),
        "logistic": lambda seed: LogisticRegression(
            max_iter=2000, random_state=seed
        ),
    }

    @with_docs(_DOCS)
    def fit(self, X: Any, y: ArrayLike) -> GroundwaterClassifier:
        """Learn from known boreholes.

        Parameters
        ----------
        %(Xy)s
        y : array-like of shape (n_sites,)
            Class of each site.
        """
        y = _check_target(X, y)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        self._fit(X, y)
        return self

    @available_if(
        lambda self: (
            isinstance(self.estimator, str)
            and self.estimator != "svm"
            or hasattr(self.estimator, "predict_proba")
        )
    )
    @with_docs(_DOCS)
    def predict_proba(self, X: Any) -> NDArray:
        """Return the probability of each class.

        Parameters
        ----------
        %(Xy)s

        Returns
        -------
        ndarray of shape (n_sites, n_classes)
            In the order of ``classes_``.
        """
        X = self._prepare(X)
        return self.pipeline_.predict_proba(X)


@with_docs(_DOCS)
class GroundwaterRegressor(RegressorMixin, _GroundwaterModel):
    """Predict a number, such as flow or specific capacity.

    Parameters
    ----------
    estimator : str or estimator, default="random_forest"
        ``"random_forest"``, ``"svm"``, ``"ridge"``, or any
        scikit-learn regressor.
    %(features)s
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    %(attributes)s

    See Also
    --------
    validate_spatially : Measure how good the model is in new areas.

    Examples
    --------
    >>> import watex as wx
    >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
    >>> X, flow = X[flow > 0], flow[flow > 0]
    >>> model = wx.GroundwaterRegressor("ridge").fit(X, flow)
    >>> model.features_[:3]
    ['power', 'magnitude', 'shape']
    """

    _models = {
        "random_forest": lambda seed: RandomForestRegressor(
            300, min_samples_leaf=3, random_state=seed
        ),
        "svm": lambda _: SVR(),
        "ridge": lambda seed: Ridge(random_state=seed),
    }

    @with_docs(_DOCS)
    def fit(self, X: Any, y: ArrayLike) -> GroundwaterRegressor:
        """Learn from known boreholes.

        Parameters
        ----------
        %(Xy)s
        y : array-like of shape (n_sites,)
            Value of each site.
        """
        y = _check_target(X, y, numbers=True)
        self._fit(X, y)
        return self


def _check_target(
    X: Any,
    y: ArrayLike,
    *,
    numbers: bool = False,
) -> NDArray:
    if y is None:
        raise ValidationError(
            "This model requires y to be passed, but the target y is "
            "None."
        )
    y = column_or_1d(y, warn=True)
    check_consistent_length(X, y)
    if numbers:
        try:
            y = y.astype(float)
        except (TypeError, ValueError):
            raise ValidationError(
                "The target must hold numbers. For classes, use "
                "GroundwaterClassifier."
            ) from None
    if pd.isna(y).any() or (numbers and np.isinf(y).any()):
        raise ValidationError(
            "The target contains NaN or infinity. Remove these sites."
        )
    return y


def _take(X: pd.DataFrame, names: list) -> pd.DataFrame:
    absent = [n for n in names if n not in X]
    if absent:
        raise ValidationError(
            f"Column(s) {', '.join(map(repr, absent))} not found. "
            f"Columns are: {', '.join(map(str, X.columns))}."
        )
    return X[names]


def _look_for_leaks(
    X: pd.DataFrame,
    y: NDArray,
    log: list[str],
) -> None:
    """Find a filled value that gives the result away.

    For example, a feature set to zero at every dry borehole.
    """
    for name in X:
        counts = X[name].value_counts()
        if (
            len(counts) < 2
            or counts.iloc[0] < _REPEATED * counts.iloc[1]
        ):
            continue
        value, count = counts.index[0], int(counts.iloc[0])
        there = y[(X[name] == value).to_numpy()]
        results, sizes = np.unique(there, return_counts=True)
        result, share = results[sizes.argmax()], sizes.max() / count
        usual = np.mean(y == result)
        if share >= _PURE and usual ** sizes.max() < _CHANCE:
            message = (
                f"{name!r} is {value:g} at {count} sites, and the "
                f"result is {result!s} at {sizes.max()} of them. If "
                "this value was filled in after drilling, the model "
                "learns the answer. Correct these sites, or leave "
                "out the feature."
            )
            log.append(message)
            warnings.warn(message, WatexWarning, stacklevel=6)
