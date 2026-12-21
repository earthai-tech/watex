"""pandas differences between 2.2 and 3.x."""

from __future__ import annotations

import pandas as pd

__all__ = ["is_text"]


def is_text(series: pd.Series) -> bool:
    """Tell whether a column holds text.

    pandas 3 stores text with the ``str`` dtype, pandas 2 with
    ``object``.
    """
    if series.dtype == object:
        return (
            pd.api.types.infer_dtype(series, skipna=True) == "string"
        )
    return isinstance(series.dtype, pd.StringDtype)
