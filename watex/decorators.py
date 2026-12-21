"""Decorators shared by the whole package."""

from __future__ import annotations

import functools
import inspect
import re
import warnings
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from .exceptions import WatexDeprecationWarning

__all__ = ["deprecated", "renamed_parameter", "requires", "with_docs"]

T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., Any])


def deprecated(
    reason: str, *, removed_in: str = "3.0"
) -> Callable[[F], F]:
    """Warn each time the decorated function is called.

    Parameters
    ----------
    reason : str
        What to use instead, as a full sentence.
    removed_in : str, default="3.0"
        Version in which the function disappears.
    """

    def decorate(func: F) -> F:
        message = (
            f"`{func.__qualname__}` is deprecated and will be "
            f"removed in WATex {removed_in}. {reason}"
        )

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            warnings.warn(
                message, WatexDeprecationWarning, stacklevel=2
            )
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def renamed_parameter(
    old: str, new: str, *, removed_in: str = "3.0"
) -> Callable[[F], F]:
    """Accept the keyword ``old`` as another spelling of ``new``."""

    def decorate(func: F) -> F:
        if new not in inspect.signature(func).parameters:
            raise TypeError(
                f"{func.__qualname__} has no parameter {new!r}"
            )

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(
                        f"Use `{new}` only. `{old}` is its old name."
                    )
                warnings.warn(
                    f"`{old}` was renamed `{new}`. The old name will "
                    f"be removed in WATex {removed_in}.",
                    WatexDeprecationWarning,
                    stacklevel=2,
                )
                kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def requires(*packages: str) -> Callable[[F], F]:
    """Check for optional packages when the function runs."""

    def decorate(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            from .utils.optional import import_optional

            for package in packages:
                import_optional(package, purpose=func.__qualname__)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def with_docs(parts: Mapping[str, str]) -> Callable[[T], T]:
    """Fill ``%(name)s`` in a docstring with shared text.

    The inserted text follows the indentation of the placeholder. An
    unknown name raises ``KeyError`` at import, so a mistake is found
    immediately.
    """
    pattern = re.compile(r"^([ \t]*)%\((\w+)\)s", flags=re.MULTILINE)

    def decorate(obj: T) -> T:
        def fill(match: re.Match[str]) -> str:
            indent, name = match.groups()
            lines = inspect.cleandoc(parts[name]).splitlines()
            return "\n".join(indent + x if x else x for x in lines)

        if obj.__doc__:
            obj.__doc__ = pattern.sub(fill, obj.__doc__)
        return obj

    return decorate
