"""Keep an old name working. Adapted from ``pycsamt.compat.aliases``."""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable
from typing import Any

from ..exceptions import WatexDeprecationWarning

__all__ = ["make_alias"]


def make_alias(
    obj: Callable[..., Any],
    old_name: str,
    new_name: str,
    *,
    removed_in: str = "3.0",
) -> Callable[..., Any]:
    """Return ``obj`` under an old name, with a deprecation warning.

    For a class, the alias is a subclass, so ``isinstance``, subclassing and
    scikit-learn's ``clone`` keep working.
    """
    message = (
        f"`{old_name}` is deprecated and will be removed in WATex {removed_in}. "
        f"Use `{new_name}`."
    )
    target = obj.__init__ if inspect.isclass(obj) else obj

    @functools.wraps(target)
    def warn_and_call(*args, **kwargs):
        warnings.warn(message, WatexDeprecationWarning, stacklevel=2)
        return target(*args, **kwargs)

    alias: Any = warn_and_call
    if inspect.isclass(obj):
        body = {
            "__init__": warn_and_call,
            "__doc__": obj.__doc__,
            "__module__": obj.__module__,
        }
        alias = type(old_name.rpartition(".")[2], (obj,), body)
    alias.__watex_alias_of__ = new_name
    return alias
