from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.utils import _safe_indexing, check_consistent_length

from ..api.progress import current_tracker
from ..api.typing import ArrayLike
from ..compat.sklearn import COUNT, FRACTION, validate_params
from ..exceptions import ValidationError


@validate_params({"start": FRACTION, "step": COUNT})
def validate_in_time(
    model: Any,
    X: Any,
    y: ArrayLike,
    *,
    dates: ArrayLike | None = None,
    start: float = 1 / 3,
    step: int = 1,
) -> pd.DataFrame:
    """Predict each result with the earlier ones only.

    A model that will be used day after day must be tested the same
    way. When the days are mixed, it learns from tomorrow to predict
    today, and its score is too good.

    Parameters
    ----------
    model : estimator
        A WATex or scikit-learn model. It is not modified.
    X, y : array-like
        Features and target.
    dates : array-like, optional
        Date of each row. By default, the rows are already in the
        order of time.
    start : float, default=1/3
        Part of the rows, the oldest, used only to learn.
    step : int, default=1
        Rows predicted before the model learns again. More is faster.

    Returns
    -------
    DataFrame
        ``actual``, ``predicted`` and ``previous``, the last result
        known when the row was predicted. A useful model is closer
        than ``previous``. The index is the one of ``X``, or its row
        number, and the rows are in the order of time.

    Examples
    --------
    >>> import numpy as np
    >>> import watex as wx
    >>> from sklearn.linear_model import LinearRegression
    >>> X = np.arange(12.0).reshape(-1, 1)
    >>> table = wx.validate_in_time(LinearRegression(), X, 3 * X[:, 0])
    >>> table.head(2).round(1)
       actual  predicted  previous
    4    12.0       12.0       9.0
    5    15.0       15.0      12.0
    """
    y = np.asarray(y)
    check_consistent_length(X, y)
    order = np.arange(len(y))
    if dates is not None:
        check_consistent_length(y, dates)
        when = pd.Series(pd.to_datetime(np.asarray(dates)))
        if when.isna().any():
            raise ValidationError(
                f"{when.isna().sum()} row(s) have no date."
            )
        order = when.argsort(kind="stable").to_numpy()
    first = max(2, int(np.ceil(start * len(y))))
    if first >= len(y):
        raise ValidationError(
            f"{len(y)} rows are not enough to learn and to test."
        )
    rows = []
    starts = range(first, len(y), step)
    for i in current_tracker().loop(starts, "time"):
        past, now = order[:i], order[i : i + step]
        fitted = clone(model).fit(_safe_indexing(X, past), y[past])
        found = fitted.predict(_safe_indexing(X, now))
        rows.append(
            pd.DataFrame(
                {
                    "actual": y[now],
                    "predicted": found,
                    "previous": y[past[-1]],
                },
                index=now,
            )
        )
    table = pd.concat(rows)
    if hasattr(X, "index"):
        table.index = X.index[table.index]
    return table
