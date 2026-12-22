from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import check_series, match_columns
from ._table import read_table

_NAMES = ("pump_x", "pump_depth", "x", "depth", "flow", "drawdown")


@with_docs(SHARED_DOCS)
def read_flow_tests(
    data: SurveyLike,
    *,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read pumping tests between boreholes on a line.

    Each row is one place where the drawdown was measured while water
    was pumped at another place, once the drawdown was steady.

    Parameters
    ----------
    %(data_survey)s
        Columns: ``pump_x`` and ``pump_depth``, the middle of the
        pumped interval (m); ``x`` and ``depth``, the middle of the
        observed one (m); ``flow``; and ``drawdown`` (m). Depths are
        under the ground surface.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        The six columns, with ``flow`` in the unit of the file. What
        WATex decided is listed in ``frame.attrs["log"]``.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_flow_tests
    >>> field = pd.DataFrame(
    ...     {"pump_x": [20], "pump_depth": [8], "x": [30],
    ...      "depth": [8], "Q": [2], "s": [0.4]}
    ... )
    >>> read_flow_tests(field)["drawdown"].tolist()
    [0.4]
    """
    table, log = read_table(data, sheet=sheet)
    frame, renamed = match_columns(
        table, list(_NAMES), [], columns=columns
    )
    log += renamed
    out = pd.DataFrame(
        {
            name: check_series(
                frame[name], name, positive=name in _NAMES[4:]
            )
            for name in _NAMES
        }
    )
    if (out[["pump_depth", "depth"]] < 0).any(axis=None):
        raise SurveyError(
            "Depths are positive, from the ground surface down."
        )
    apart = np.hypot(
        out["pump_x"] - out["x"], out["pump_depth"] - out["depth"]
    )
    if (apart == 0).any():
        raise SurveyError(
            f"Row {int((apart == 0).idxmax())} is observed where the "
            "water is pumped. Its drawdown depends on the borehole "
            "itself, so keep only the other places."
        )
    out.attrs["log"] = log
    return out
