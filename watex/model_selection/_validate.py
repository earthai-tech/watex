from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import (
    KFold,
    LeaveOneGroupOut,
    StratifiedKFold,
    cross_val_score,
)

from ..api.progress import current_tracker
from ..api.typing import ArrayLike
from ..compat.sklearn import (
    NOT_NEGATIVE,
    POSITIVE,
    validate_params,
    whole_from,
)
from ..exceptions import ValidationError
from ._spatial import SpatialBlockKFold, check_places


@validate_params(
    {
        "block_size": POSITIVE,
        "buffer": NOT_NEGATIVE,
        "n_splits": [whole_from(2)],
    }
)
def validate_spatially(
    model: Any,
    X: Any,
    y: ArrayLike,
    *,
    places: ArrayLike,
    block_size: float,
    buffer: float = 0.0,
    n_splits: int = 5,
    scoring: Any = None,
) -> pd.DataFrame:
    """Score a model at random sites and in new areas.

    Trust the score in new areas when you want to choose a place far
    from the known boreholes. Compare it with the simple guess, which
    looks at no feature.

    Parameters
    ----------
    model : estimator
        A WATex or scikit-learn model. It is not modified.
    X, y : array-like
        Features and target.
    places : array-like of shape (n_sites, 2)
        Easting and northing of the sites (m).
    block_size, buffer, n_splits
        See :class:`SpatialBlockKFold`.
    scoring : str or callable, optional
        A scikit-learn score. By default, ``"balanced_accuracy"`` for
        classes, where all the classes count the same, and ``"r2"``
        for numbers.

    Returns
    -------
    DataFrame
        The mean ``score`` of the folds and its ``spread`` (standard
        deviation) for ``simple guess``, ``random sites`` and ``new
        areas``.

    Examples
    --------
    >>> import watex as wx
    >>> X, y = wx.datasets.load_bagoue(return_X_y=True)
    >>> table = wx.validate_spatially(
    ...     wx.GroundwaterClassifier("logistic", features=["power"]),
    ...     X,
    ...     y > 1,
    ...     places=X[["easting", "northing"]],
    ...     block_size=10_000,
    ... )
    >>> list(table.index)
    ['simple guess', 'random sites', 'new areas']
    """
    classes = is_classifier(model)
    if scoring is None:
        scoring = "balanced_accuracy" if classes else "r2"
    check_places(places)
    blocks = SpatialBlockKFold(
        n_splits, block_size=block_size, buffer=buffer
    )
    mix = (StratifiedKFold if classes else KFold)(
        n_splits, shuffle=True, random_state=0
    )
    guess = (
        DummyClassifier(strategy="prior")
        if classes
        else DummyRegressor()
    )
    # The simple guess must not read the features, which can be text.
    empty = np.zeros((len(y), 1))
    rows = {}
    with current_tracker().stage("validation", 3) as progress:
        for name, estimator, data, cv in (
            ("simple guess", guess, empty, blocks),
            ("random sites", model, X, mix),
            ("new areas", model, X, blocks),
        ):
            scores = cross_val_score(
                estimator,
                data,
                y,
                groups=places if cv is blocks else None,
                cv=cv,
                scoring=scoring,
                error_score="raise",
            )
            rows[name] = {
                "score": scores.mean(),
                "spread": scores.std(),
            }
            progress.step(test=name, score=float(scores.mean()))
    return pd.DataFrame.from_dict(rows, orient="index")


@validate_params(
    {
        "n_splits": [whole_from(2)],
    }
)
def validate_boreholes(
    model: Any,
    X: Any,
    y: ArrayLike,
    *,
    boreholes: ArrayLike,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Score a model on random layers and in new boreholes.

    Trust the score in new boreholes. The layers of one pumping test
    share one result, so random layers make a model look better than
    it is.

    Parameters
    ----------
    model : estimator
        A WATex or scikit-learn model. It is not modified.
    X : DataFrame or array-like of shape (n_layers, n_features)
        Logging data.
    y : array-like of shape (n_layers,)
        Target, None or NaN where it is unknown. The scores use the
        known layers only. The other layers help to train models that
        accept them, such as ``MXS``.
    boreholes : array-like of shape (n_layers,)
        Borehole of each layer.
    n_splits : int, default=5
        Number of parts for the random layers. The new boreholes are
        left out one by one.

    Returns
    -------
    DataFrame
        The ``score`` for ``simple guess``, ``random layers`` and
        ``new boreholes``: balanced accuracy for classes, where all
        the classes count the same, and R2 for numbers. Each is
        computed once on all the predictions, because one borehole
        often has one class only.

    Examples
    --------
    >>> import watex as wx
    >>> X, k = wx.datasets.load_hongliu(return_X_y=True)
    >>> table = wx.validate_boreholes(
    ...     wx.GroundwaterClassifier("logistic"),
    ...     X,
    ...     wx.permeability_classes(k),
    ...     boreholes=X["borehole"],
    ... )
    >>> list(table.index)
    ['simple guess', 'random layers', 'new boreholes']
    """
    classes = is_classifier(model)
    y, boreholes = np.asarray(y), np.asarray(boreholes)
    if not len(y) == len(boreholes) == len(X):
        raise ValidationError(
            "`X`, `y` and `boreholes` must have the same length."
        )
    known = np.flatnonzero(~pd.isna(y))
    truth = np.asarray(y[known].tolist())
    if len(np.unique(boreholes[known])) < 2:
        raise ValidationError(
            "At least two boreholes with a known result are needed."
        )
    mix: Any = KFold(n_splits, shuffle=True, random_state=0)
    if classes:
        smallest = np.unique(truth, return_counts=True)[1].min()
        mix = StratifiedKFold(
            max(2, min(n_splits, smallest)),
            shuffle=True,
            random_state=0,
        )
    guess = (
        DummyClassifier(strategy="prior")
        if classes
        else DummyRegressor()
    )
    # The simple guess must not read the features, which can be text.
    empty = np.zeros((len(y), 1))
    unknown_too = getattr(model, "_learns_without_y", False)
    score = balanced_accuracy_score if classes else r2_score
    rows = {}
    for name, estimator, data, cv in (
        ("simple guess", guess, empty, LeaveOneGroupOut()),
        ("random layers", model, X, mix),
        ("new boreholes", model, X, LeaveOneGroupOut()),
    ):
        found = np.empty_like(truth)
        by_hole = isinstance(cv, LeaveOneGroupOut)
        holes = boreholes[known] if by_hole else None
        for _, test in cv.split(known, truth, holes):
            train = np.ones(len(y), dtype=bool)
            train[known[test]] = False
            if by_hole:
                # A new borehole has no layer in the training data.
                train &= boreholes != holes[test[0]]
            if not unknown_too or estimator is guess:
                train &= ~pd.isna(y)
            target = y[train]
            if not pd.isna(target).any():
                target = np.asarray(target.tolist())
            fitted = clone(estimator).fit(_rows(data, train), target)
            found[test] = fitted.predict(_rows(data, known[test]))
        rows[name] = {"score": score(truth, found)}
    return pd.DataFrame.from_dict(rows, orient="index")


def _rows(X: Any, chosen: Any) -> Any:
    if isinstance(X, pd.DataFrame):
        return X.iloc[chosen]
    return np.asarray(X)[chosen]
