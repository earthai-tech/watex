from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..survey import RefractionSurvey
from ..utils.validation import match_columns
from ._ert import _read_part, read_ground
from ._table import read_table

#: A line whose longest time is less than this has seconds.
_SECONDS = 2.0
_UNIFIED = {".sgt", ".gtt", ".tt"}


@with_docs(SHARED_DOCS)
def read_refraction(
    data: SurveyLike | RefractionSurvey,
    *,
    topography: SurveyLike | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> RefractionSurvey:
    """Read the first arrivals of a seismic refraction line.

    Parameters
    ----------
    data : DataFrame, path-like or RefractionSurvey
        A table with the columns ``shot``, ``geophone`` and ``time``,
        or a file ``.sgt`` of pyGIMLi. The positions are in metres
        along the line. Times in seconds are found, and changed to
        milliseconds.
    topography : DataFrame or path-like, optional
        ``x`` and ``elevation`` of the ground (m), if the file does
        not have them.
    %(columns)s
    %(sheet)s

    Returns
    -------
    RefractionSurvey
        What WATex decided is listed in ``survey.log``.

    Notes
    -----
    WATex reads the times that you picked, and not the records of the
    seismograph. Pick them first in another program.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> field = pd.DataFrame(
    ...     {"Source": 0, "Receiver": [5, 10], "t": [0.011, 0.02]}
    ... )
    >>> wx.read_refraction(field).data["time"].tolist()
    [11.0, 20.0]
    """
    if isinstance(data, RefractionSurvey):
        return data
    log: list[str] = []
    ground = None
    if (
        isinstance(data, (str, PathLike))
        and Path(data).suffix.lower() in _UNIFIED
    ):
        table, ground = _read_unified(Path(data))
    else:
        table, log = read_table(data, sheet=sheet)
        table, renamed = match_columns(
            table,
            ["shot", "geophone", "time"],
            ["error", "shot_depth"],
            columns=columns,
        )
        log += renamed
    if topography is not None:
        ground = read_ground(topography)
    table = table.dropna(subset=["shot", "geophone", "time"])
    if not len(table):
        raise SurveyError("There is no arrival in this table.")
    if table["time"].max() < _SECONDS:
        table = table.assign(time=(1000 * table["time"]).round(6))
        if "error" in table:
            table = table.assign(error=1000 * table["error"])
        log.append("The times were in seconds. They are now in ms.")
    near = (table["shot"] - table["geophone"]).abs() < 1e-3
    near |= table["time"] <= 1e-3
    if near.any():
        table = table[~near]
        log.append(
            f"{near.sum()} arrival(s) at the shot, or without a "
            "time, were left out."
        )
    survey = RefractionSurvey(table, ground)
    survey.log = log
    return survey


def _read_unified(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the places and the times of a file of pyGIMLi."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [one.strip() for one in text.splitlines() if one.strip()]
    try:
        places, rest = _read_part(lines, ["x", "y"])
        table, _ = _read_part(rest, ["s", "g", "t"])
        # The height is in the last column that changes.
        names = [n for n in ("z", "y") if n in places]
        high = next(
            (n for n in names if np.ptp(places[n]) > 0), names[-1]
        )
        if {"y", "z"} <= set(places) and high == "z":
            steps = np.hypot(*np.diff(places[["x", "y"]], axis=0).T)
            if np.ptp(places["y"]) > 0:
                places["x"] = np.append(0, np.cumsum(steps))
        x = places["x"].to_numpy()
        shot = table["s"].to_numpy(dtype=int) - 1
        geophone = table["g"].to_numpy(dtype=int) - 1
        if min(shot.min(), geophone.min()) < 0:
            raise ValueError("a place is missing")
        out = pd.DataFrame(
            {
                "shot": x[shot],
                "geophone": x[geophone],
                "time": table["t"].to_numpy(),
            }
        )
    except (ValueError, IndexError, KeyError) as error:
        raise SurveyError(
            f"{path.name!r} is not a refraction file of pyGIMLi. It "
            "needs the places, then the columns s, g and t."
        ) from error
    if "err" in table:
        out["error"] = table["err"].to_numpy()
    if "valid" in table:
        out = out[table["valid"].to_numpy() > 0]
    ground = pd.DataFrame({"x": x, "elevation": places[high]})
    return out, ground.groupby("x", as_index=False).mean()
