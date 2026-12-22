from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import check_series, match_columns
from ._erp import COORDINATES, find_stations
from ._table import read_table


@with_docs(SHARED_DOCS)
def read_sp(
    data: SurveyLike,
    *,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read a self-potential profile.

    Parameters
    ----------
    %(data_survey)s
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``station`` (m) and ``potential`` (mV), sorted by station, and
        ``elevation`` (m) if the file has it. What WATex decided is
        listed in ``frame.attrs["log"]``.

    Notes
    -----
    Without a ``station`` column, stations are the distances along the
    coordinates. Several readings at one station are averaged.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_sp
    >>> field = pd.DataFrame({"pk": [0, 10, 10], "SP": [5, -10, -12]})
    >>> read_sp(field)["potential"].tolist()
    [5.0, -11.0]
    """
    table, log = read_table(data, sheet=sheet)
    frame, renamed = match_columns(
        table,
        ["potential"],
        ["station", "elevation", *COORDINATES],
        columns=columns,
    )
    log += renamed
    if "station" not in frame:
        frame.insert(0, "station", find_stations(frame, table))
        log.append("Stations were computed from the coordinates.")
    out = pd.DataFrame(
        {
            name: check_series(frame[name], name)
            for name in ("station", "potential", "elevation")
            if name in frame
        }
    )
    count = len(out)
    out = out.groupby("station", as_index=False).mean()
    if len(out) < count:
        log.append(
            f"{count - len(out)} repeated reading(s) were averaged "
            "with those of the same station."
        )
    if len(out) < 2:
        raise SurveyError("A profile needs 2 stations or more.")
    if out["potential"].abs().max() < 1:
        log.append(
            "All the potentials are below 1 mV. They must be in "
            "millivolts, not in volts."
        )
    out.attrs["log"] = log
    return out
