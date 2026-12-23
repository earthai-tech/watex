from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..compat.sklearn import NUMBER, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import check_series, match_columns
from ._table import read_table


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "static_level": [*NUMBER, None],
    }
)
def read_pumping(
    data: SurveyLike,
    *,
    static_level: float | None = None,
    by: str = "time",
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read the drawdown of a pumping test or of a step test.

    Parameters
    ----------
    %(data_survey)s
    static_level : float, optional
        Depth of the water before pumping (m). Needed when the file
        gives the depth of the water instead of the drawdown.
    by : {"time", "flow"}, default="time"
        First column to read. Use ``"flow"`` for a step test.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``time`` or ``flow``, in the unit of the file, and
        ``drawdown`` (m). What WATex decided is listed in
        ``frame.attrs["log"]``.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_pumping
    >>> field = pd.DataFrame({"t": [1, 2, 5], "level": [11, 12, 14]})
    >>> read_pumping(field, static_level=10)["drawdown"].tolist()
    [1.0, 2.0, 4.0]
    """
    table, log = read_table(data, sheet=sheet)
    frame, renamed = match_columns(
        table, [by], ["drawdown", "water_level"], columns=columns
    )
    log += renamed
    if "drawdown" in frame:
        drawdown = check_series(frame["drawdown"], "drawdown")
    elif "water_level" not in frame:
        raise SurveyError(
            "No 'drawdown' or 'water_level' column found. Columns "
            f"are: {', '.join(map(str, table.columns))}. Name it with "
            "columns={'your column': 'drawdown'}."
        )
    elif static_level is None:
        raise SurveyError(
            "The table gives the depth of the water. Add "
            "`static_level`, its depth before pumping, to get the "
            "drawdown."
        )
    else:
        level = check_series(frame["water_level"], "water_level")
        drawdown = level - static_level
        log.append(
            "The drawdown is the water level less the static level "
            f"of {static_level:g} m."
        )
    out = pd.DataFrame(
        {by: check_series(frame[by], by), "drawdown": drawdown}
    )
    start = (out[by] == 0) & (out["drawdown"].abs() < 0.01)
    if start.any():
        out = out[~start]
    check_series(out[by], by, positive=True)
    if (out["drawdown"] < 0).any():
        raise SurveyError(
            f"The drawdown is negative at {by} "
            f"{out[by][out['drawdown'] < 0].iloc[0]:g}. Check the "
            "static level, or the sign of the column."
        )
    if out[by].duplicated().any():
        raise SurveyError(
            f"`{by}` {out[by][out[by].duplicated()].iloc[0]:g} "
            "appears more than once. Keep one test per file."
        )
    if not out[by].is_monotonic_increasing:
        out = out.sort_values(by)
        log.append(f"Rows were sorted by {by}.")
    out = out.reset_index(drop=True)
    out.attrs["log"] = log
    return out
