from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
)

from ..api.typing import ArrayLike
from ._spatial import SpatialBlockKFold, check_places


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
        rows[name] = {"score": scores.mean(), "spread": scores.std()}
    return pd.DataFrame.from_dict(rows, orient="index")
