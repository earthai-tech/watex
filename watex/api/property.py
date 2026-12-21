"""Common display behavior. Adapted from ``pycsamt.api.property``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import pandas as pd

__all__ = ["WatexObject", "short_repr"]


def short_repr(value: Any, *, max_string: int = 48) -> str:
    """Describe any value on one short line."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str) and len(value) > max_string:
        return repr(value[: max_string - 3] + "...")
    if isinstance(value, np.ndarray):
        if value.size <= 6 and value.ndim == 1:
            return np.array2string(value, precision=4, separator=", ")
        return f"ndarray(shape={value.shape}, dtype={value.dtype})"
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return f"{type(value).__name__}(shape={value.shape})"
    if isinstance(value, Mapping) and len(value) > 3:
        return f"{type(value).__name__}(len={len(value)})"
    if (
        isinstance(value, (list, tuple, set, frozenset))
        and len(value) > 6
    ):
        return f"{type(value).__name__}(len={len(value)})"
    return repr(value)


class WatexObject:
    """Root of WATex objects that are not estimators.

    ``_repr_names`` lists the attributes to show. Without it, all
    public instance attributes are shown.
    """

    _repr_names: ClassVar[tuple[str, ...] | None] = None

    def __repr__(self) -> str:
        names = self._repr_names
        if names is None:
            names = tuple(
                n for n in vars(self) if not n.startswith("_")
            )
        items = ", ".join(
            f"{n}={short_repr(getattr(self, n))}" for n in names
        )
        return f"{type(self).__name__}({items})"
