from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError, WatexWarning
from ..utils.geo import distance_along, to_utm
from ..utils.validation import check_series, match_columns
from ._table import read_table

COORDINATES = ("easting", "northing", "longitude", "latitude")
# Two neighbours this many station intervals apart are not on one line.
_JUMP = 3.0


@with_docs(SHARED_DOCS)
def read_erp(
    data: SurveyLike,
    *,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read an electrical resistivity profile.

    Parameters
    ----------
    %(data_survey)s
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``station`` (m) and ``resistivity`` (ohm.m), sorted by station,
        then the coordinates found in the file. What WATex decided,
        such as a renamed column, is listed in ``frame.attrs["log"]``.

    Warns
    -----
    WatexWarning
        If the coordinates jump, which means that the file joins
        several lines or that a coordinate is wrong.

    Notes
    -----
    Without a ``station`` column, stations are the distances along the
    coordinates.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_erp
    >>> field = pd.DataFrame({"pk": [0, 10, 20], "rho": [120, 80, 95]})
    >>> profile = read_erp(field)
    >>> profile["resistivity"].tolist()
    [120.0, 80.0, 95.0]
    >>> profile.attrs["log"][0]
    "Column 'rho' was read as 'resistivity'."
    """
    table, log = read_table(data, sheet=sheet)
    frame, renamed = match_columns(
        table,
        ["resistivity"],
        ["station", *COORDINATES],
        columns=columns,
    )
    log += renamed
    for first, second in (
        ("easting", "northing"),
        ("longitude", "latitude"),
    ):
        alone = {first, second} & set(frame)
        if len(alone) == 1:
            name = alone.pop()
            log.append(
                f"{name!r} was ignored, because the other coordinate "
                "is absent."
            )
            frame = frame.drop(columns=name)
    if "station" not in frame:
        frame.insert(0, "station", find_stations(frame, table))
        log.append("Stations were computed from the coordinates.")

    out = pd.DataFrame(
        {
            name: check_series(
                frame[name], name, positive=name == "resistivity"
            )
            for name in ("station", "resistivity", *COORDINATES)
            if name in frame
        }
    )
    repeated = out["station"].duplicated()
    if repeated.any():
        raise SurveyError(
            f"Station {out['station'][repeated].iloc[0]:g} appears "
            "more than once. Keep one line per file, and one reading "
            "per station."
        )
    if not out["station"].is_monotonic_increasing:
        out = out.sort_values("station", ignore_index=True)
        log.append("Rows were sorted by station.")
    if "easting" in out:
        _warn_about_jumps(out)
    out.attrs["log"] = log
    return out


def find_stations(
    frame: pd.DataFrame, table: pd.DataFrame
) -> np.ndarray:
    if "easting" in frame:
        x = check_series(frame["easting"], "easting")
        y = check_series(frame["northing"], "northing")
    elif "longitude" in frame:
        x, y, _ = to_utm(
            check_series(frame["latitude"], "latitude"),
            check_series(frame["longitude"], "longitude"),
        )
    else:
        raise SurveyError(
            "Column 'station' not found, and there are no "
            "coordinates to compute it. Columns are: "
            f"{', '.join(map(str, table.columns))}. Name it with "
            "columns={'your column': 'station'}."
        )
    return distance_along(x, y)


def _warn_about_jumps(frame: pd.DataFrame) -> None:
    spacing = np.diff(frame["station"])
    steps = np.diff(
        distance_along(frame["easting"], frame["northing"])
    )
    jumps = np.flatnonzero(steps > _JUMP * spacing)
    if jumps.size:
        i = jumps[0]
        a, b = frame["station"].iloc[[i, i + 1]]
        warnings.warn(
            f"The coordinates jump {jumps.size} time(s). The first "
            f"jump is {steps[i]:.0f} m between stations {a:g} and "
            f"{b:g}. If the file joins several lines, read them one "
            "by one. An anomaly that crosses a jump is not real.",
            WatexWarning,
            stacklevel=3,
        )
