from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..api.typing import SurveyLike
from ..exceptions import SurveyError
from ..io._table import read_table
from ..utils.validation import find_columns


def read_villages(
    data: SurveyLike,
    names: Sequence[str],
    *,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Return the known columns, one row for each site, and a log.

    A missing value stays missing: it is never read as zero.
    """
    table, log = read_table(data, sheet=sheet)
    found, renamed = find_columns(
        table, [], ["site", *names], columns=columns
    )
    log += renamed
    out = pd.DataFrame(index=table.index)
    out["site"] = (
        table[found["site"]].astype(str)
        if "site" in found
        else [f"site {i}" for i in range(1, len(table) + 1)]
    )
    twice = out["site"].duplicated()
    if twice.any():
        raise SurveyError(
            f"The site {out['site'][twice].iloc[0]!r} is there "
            "twice. Each site needs its own name and one row."
        )
    for name in names:
        if name not in found:
            continue
        try:
            values = table[found[name]].astype(float)
        except (TypeError, ValueError):
            raise SurveyError(
                f"`{name}` must contain numbers only. Leave the cell "
                "empty when the value is not known."
            ) from None
        if np.isinf(values).any():
            raise SurveyError(f"`{name}` has an infinite value.")
        out[name] = values
    return out, log


def join_names(sites: Sequence[str]) -> str:
    """Return the first names, and how many others there are."""
    first = ", ".join(map(str, sites[:3]))
    more = len(sites) - 3
    return f"{first} and {more} other(s)" if more > 0 else first
