from __future__ import annotations

import copy
import inspect
import pickle
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..api.result import Result
from ..base import BaseSurveyModel
from ..exceptions import NotFittedError, ValidationError
from ._plugins import make_step
from ._survey import apply_step


def check_plugin(plugin: Any, data: Any, **options: Any) -> None:
    """Test that a method or a step follows the rules of WATex.

    Put it in the tests of your package. It says all that is wrong at
    once, and nothing when all is right.

    Parameters
    ----------
    plugin : str, class or function
        The plug-in, or its name.
    data : object
        A small survey that it accepts.
    **options
        Options of ``fit``, for a method that needs them.

    Raises
    ------
    ValidationError
        With one line for each rule that is not followed.

    Examples
    --------
    >>> import watex as wx
    >>> line = wx.datasets.load_gbalo(line=3)
    >>> wx.check_plugin("erp", line)
    """
    problems: list[str] = []
    made = _make(plugin, problems)
    if made is not None:
        if not _documented(made):
            problems.append("It has no docstring.")
        before = copy.deepcopy(data)
        if isinstance(made, BaseSurveyModel):
            _check_method(made, data, options, problems)
        else:
            _check_step(made, data, problems)
        if not _same(before, data):
            problems.append("It changes the data of the user.")
    if problems:
        raise ValidationError(
            f"{plugin!r} does not follow the rules of WATex:\n- "
            + "\n- ".join(problems)
        )


def _make(plugin: Any, problems: list[str]) -> Any:
    try:
        return make_step(plugin)
    except TypeError as error:
        problems.append(
            f"All its options need a default value. {error}"
        )
        return None


def _documented(plugin: Any) -> bool:
    if inspect.isroutine(plugin):
        return bool(plugin.__doc__)
    # `partial` and other tools describe themselves, not the step.
    inside = getattr(plugin, "func", None)
    return bool((inside or type(plugin)).__doc__)


def _check_step(step: Any, data: Any, problems: list[str]) -> None:
    try:
        apply_step("step", step, data)
    except ValidationError as error:
        problems.append(str(error))


def _check_method(
    made: BaseSurveyModel,
    data: Any,
    options: dict[str, Any],
    problems: list[str],
) -> None:
    if not made._results:
        problems.append("`_results` lists no result.")
    if not made._kind:
        problems.append("`_kind`, the title of the summary, is empty.")
    try:
        params = made.get_params(deep=False)
        clone(made)
    except (AttributeError, RuntimeError, TypeError) as error:
        problems.append(
            "`__init__` must store each option unchanged, under its "
            f"own name. {error}"
        )
        return
    params = copy.deepcopy(params)
    try:
        made.summary()
        problems.append("`summary` works before `fit`.")
    except NotFittedError:
        pass

    if made.fit(data, **options) is not made:
        problems.append("`fit` must return self.")
    if not _same(params, made.get_params(deep=False)):
        problems.append("`fit` changes the options.")
    if not hasattr(made, "fit_log_"):
        problems.append(
            "`fit` must end with `return self._finish(log)`."
        )
        return
    if not isinstance(made.summary(), Result):
        problems.append("`summary` must return a Result.")
    if len(made.to_frame()) != 1:
        problems.append("`to_frame` must return one row.")
    try:
        pickle.dumps(made)
    except Exception as error:
        problems.append(f"It cannot be saved with pickle. {error}")


def _same(a: Any, b: Any) -> bool:
    """Compare two values, with the tables and arrays inside."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return a.equals(b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            _same(a[k], b[k]) for k in a
        )
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if callable(a):
        return True
    if hasattr(a, "__dict__"):
        return _same(vars(a), vars(b))
    return bool(a == b) or a != a
