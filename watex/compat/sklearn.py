"""Rules of parameters, written as in scikit-learn.

scikit-learn checks its own parameters with rules, but keeps them in a
private module. This is the only file of WATex that imports it.

An estimator writes its rules in ``_parameter_constraints``, and its
``fit`` checks them first. A function gets them from
:func:`validate_params`. A parameter is right when it follows one rule
of its list.
"""

from __future__ import annotations

import difflib
import functools
import inspect
from collections.abc import Callable, Iterable, Mapping
from itertools import repeat
from numbers import Integral, Real
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from sklearn.utils._param_validation import (
    HasMethods,
    Interval,
    make_constraint,
)
from sklearn.utils._param_validation import (
    StrOptions as _StrOptions,
)

from ..exceptions import ValidationError

__all__ = [
    "COUNT",
    "DURATION",
    "FRACTION",
    "JOBS",
    "NOT_NEGATIVE",
    "NUMBER",
    "POSITIVE",
    "SEED",
    "SHARE",
    "YES_NO",
    "HasMethods",
    "Interval",
    "StrOptions",
    "check_params",
    "closest",
    "validate_params",
    "whole_from",
]

F = TypeVar("F", bound=Callable[..., Any])


class StrOptions(_StrOptions):
    """One text of a list. The messages keep the order of the list."""

    def __init__(self, options: Iterable[str]) -> None:
        self.names = tuple(options)
        super().__init__(set(self.names))


class _Duration(StrOptions):
    """A length of time that pandas can read, above 0."""

    def __init__(self) -> None:
        super().__init__(("15min", "1h", "1D", "30D"))

    def is_satisfied_by(self, val: Any) -> bool:
        if not isinstance(val, str):
            return False
        try:
            return bool(pd.Timedelta(val) > pd.Timedelta(0))
        except ValueError:
            return False


def whole_from(low: int, high: int | None = None) -> Interval:
    """Return the rule of a whole number, both limits included."""
    closed = "left" if high is None else "both"
    return Interval(Integral, low, high, closed=closed)


#: Rules that many methods share. Add ``None`` to a list with ``+``.
NUMBER = [Interval(Real, None, None, closed="neither")]
POSITIVE = [Interval(Real, 0, None, closed="neither")]
NOT_NEGATIVE = [Interval(Real, 0, None, closed="left")]
#: Between 0 and 1, without them, such as an error of 0.03.
FRACTION = [Interval(Real, 0, 1, closed="neither")]
#: From 0 to 1, with them.
SHARE = [Interval(Real, 0, 1, closed="both")]
COUNT = [whole_from(1)]
YES_NO = ["boolean"]
SEED = ["random_state"]
#: A length of time, such as "1h".
DURATION = [_Duration()]
#: Number of processors, where -1 is all of them.
JOBS = [
    whole_from(1),
    Interval(Integral, None, -1, closed="right"),
    None,
]


def validate_params(rules: Mapping[str, Any]) -> Callable[[F], F]:
    """Check the parameters of a function before it starts.

    Parameters
    ----------
    rules : mapping
        ``{parameter: list of rules}``. A rule is one of those of this
        module, a class, None, or a word of scikit-learn such as
        ``"boolean"``, ``"array-like"`` or ``"random_state"``.

    Returns
    -------
    callable
        The decorator.

    Raises
    ------
    ValidationError
        When the function is called with a wrong value.

    Examples
    --------
    >>> from watex.compat.sklearn import POSITIVE, validate_params
    >>> @validate_params({"depth": POSITIVE})
    ... def drill(depth):
    ...     return f"{depth} m"
    >>> drill(60)
    '60 m'
    >>> drill("60")
    Traceback (most recent call last):
    ...
    watex.exceptions.ValidationError: `depth` must be a number above \
0, got '60'. Write it without quotes.
    """

    def decorate(func: F) -> F:
        signature = inspect.signature(func)
        unknown = [n for n in rules if n not in signature.parameters]
        if unknown:
            raise TypeError(
                f"{func.__qualname__} has no parameter {unknown[0]!r}"
            )

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            given = signature.bind(*args, **kwargs)
            check_params(rules, given.arguments)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def check_params(
    rules: Mapping[str, Any], values: Mapping[str, Any]
) -> None:
    """Raise an error for the first value that breaks its rules.

    Parameters
    ----------
    rules : mapping
        As in :func:`validate_params`. The word ``"no_validation"``
        leaves a parameter to the code that uses it.
    values : mapping
        ``{parameter: value}``. A value without rules is not checked.
    """
    for name, value in values.items():
        listed = rules.get(name, "no_validation")
        if isinstance(listed, str) and listed == "no_validation":
            continue
        checks = [make_constraint(rule) for rule in listed]
        if any(map(_follows, repeat(value), listed, checks)):
            continue
        *first, last = [
            text
            for rule, check in zip(listed, checks, strict=True)
            for text in _describe(rule, check)
        ]
        expected = f"{', '.join(first)} or {last}" if first else last
        if isinstance(value, np.generic):
            value = value.item()
        raise ValidationError(
            f"`{name}` must be {expected}, got {value!r}."
            f"{_hint(value, checks)}"
        )


def closest(value: Any, options: Iterable[Any]) -> str:
    """Return " Did you mean ...?", or nothing."""
    near = difflib.get_close_matches(
        str(value), map(str, options), n=1
    )
    return f" Did you mean {near[0]!r}?" if near else ""


def _follows(value: Any, rule: Any, check: Any) -> bool:
    if isinstance(check, Interval) and isinstance(value, bool):
        # For Python, True is the number 1.
        return False
    if rule == "array-like" and isinstance(value, str | Mapping):
        # They have a length too.
        return False
    return check.is_satisfied_by(value)


def _describe(rule: Any, check: Any) -> list[str]:
    """Say in plain words what a rule accepts."""
    if isinstance(check, _Duration):
        return ["a time such as '15min', '1h' or '30D'"]
    if isinstance(check, StrOptions):
        names = [repr(name) for name in check.names]
        return [
            f"one of {', '.join(names)}" if names[1:] else names[0]
        ]
    if isinstance(check, Interval):
        return [_describe_interval(check)]
    if isinstance(check, HasMethods):
        names = " and ".join(f"`{name}`" for name in check.methods)
        return [f"an object with {names}"]
    if rule is None:
        return ["None"]
    if isinstance(rule, type):
        name = rule.__name__
        article = "an" if name[0] in "AEIOU" else "a"
        return [_CLASSES.get(rule, f"{article} {name}")]
    if isinstance(rule, str):
        return _WORDS[rule]
    return [str(check)]


_CLASSES = {str: "a text", dict: "a dict", Mapping: "a dict"}
_WORDS = {
    "boolean": ["True or False"],
    "array-like": ["a list or an array"],
    "random_state": ["a whole number from 0", "a RandomState", "None"],
}


def _describe_interval(rule: Interval) -> str:
    low, high = rule.left, rule.right
    whole = rule.type is Integral
    kind = "a whole number" if whole else "a number"
    with_low = rule.closed in ("left", "both")
    with_high = rule.closed in ("right", "both")
    if low is None and high is None:
        return kind
    if high is None:
        if whole and with_low:
            return f"{kind} from {low:g}"
        return (
            f"{kind}, {low:g} or more"
            if with_low
            else (f"{kind} above {low:g}")
        )
    if low is None:
        return f"{kind} {'up to' if with_high else 'below'} {high:g}"
    if with_low and with_high:
        return f"{kind} from {low:g} to {high:g}"
    if not with_low and not with_high:
        return f"{kind} between {low:g} and {high:g}"
    start = "from" if with_low else "above"
    end = "up to" if with_high else "below"
    return f"{kind} {start} {low:g} and {end} {high:g}"


def _hint(value: Any, checks: list[Any]) -> str:
    """Help with the usual mistakes."""
    ranges = [c for c in checks if isinstance(c, Interval)]
    if isinstance(value, str):
        number = _to_number(value)
        if number is not None and any(number in c for c in ranges):
            return " Write it without quotes."
        names = [
            name
            for check in checks
            if isinstance(check, StrOptions)
            for name in check.names
        ]
        return closest(value, names)
    if isinstance(value, bool) or not isinstance(value, Real):
        return ""
    if 1 <= value <= 100 and any(c.right == 1 for c in ranges):
        return (
            f" It is a part of 1, so {value:g} percent is "
            f"{value / 100:g}."
        )
    return ""


def _to_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None
