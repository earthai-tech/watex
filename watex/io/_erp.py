from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError, WatexWarning
from ..survey._operation import find_operation
from ..utils.geo import distance_along, to_utm
from ..utils.validation import (
    check_option,
    check_series,
    find_columns,
    match_columns,
)
from ._table import read_table

COORDINATES = ("easting", "northing", "longitude", "latitude")
# Two neighbours this many station intervals apart are not on one line.
_JUMP = 3.0


@with_docs(SHARED_DOCS)
def read_erp(
    data: SurveyLike,
    *,
    line: str | float | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
    keep_repeats: bool = False,
) -> pd.DataFrame:
    """Read an electrical resistivity profile.

    Parameters
    ----------
    %(data_survey)s
    line : str or float, optional
        Line to read when the file holds several ones, as its column
        ``line`` names it. See :func:`read_profiles` to read all.
    %(columns)s
    %(sheet)s
    keep_repeats : bool, default=False
        Accept several readings at one station. A method needs one,
        so this is only to join them with
        :class:`~watex.DataProcessor`.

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

    See Also
    --------
    read_profiles : Read all the lines of a file.
    read_gradient : Read a map of parallel lines.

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
    if line is not None:
        profiles = read_profiles(data, columns=columns, sheet=sheet)
        wanted = str(line)
        if isinstance(line, float) and line.is_integer():
            wanted = f"{line:g}"
        return profiles[check_option(wanted, list(profiles), "line")]
    table, log = read_table(data, sheet=sheet, wanted="profile")
    names = _names_of_lines(table, columns)
    if names is not None and names.nunique() > 1:
        repeated = _repeats_stations(table, columns)
        if repeated:
            some = ", ".join(map(repr, names.unique()[:5]))
            raise SurveyError(
                f"This table holds {names.nunique()} lines: {some}"
                f"{' and others' if names.nunique() > 5 else ''}. "
                f"Choose one with line={names.iloc[0]!r}, or read "
                "them all with read_profiles."
            )
    return _read(table, log, columns, keep_repeats)


@with_docs(SHARED_DOCS)
def read_profiles(
    data: SurveyLike,
    *,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> dict[str, pd.DataFrame]:
    """Read all the profiles of a table with a column for the line.

    Parameters
    ----------
    %(data_survey)s
        The column ``line``, or ``Profil`` in French, has the name of
        the line of each row. A column ``site`` is added to the name
        if there are several sites.
    %(columns)s
    %(sheet)s

    Returns
    -------
    dict
        Names and tables, each as :func:`read_erp` returns it. Without
        a column for the line, there is only one, called ``"1"``.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_profiles
    >>> field = pd.DataFrame(
    ...     {
    ...         "Profil": ["L1", "L1", "L2", "L2"],
    ...         "Station": [0, 10, 0, 10],
    ...         "Rho": [120, 80, 95, 60],
    ...     }
    ... )
    >>> lines = read_profiles(field)
    >>> list(lines)
    ['L1', 'L2']
    >>> lines["L2"]["resistivity"].tolist()
    [95.0, 60.0]
    """
    table, log = read_table(data, sheet=sheet, wanted="profile")
    names = _names_of_lines(table, columns)
    if names is None:
        return {"1": _read(table, log, columns)}
    empty = names.isna()
    if empty.any():
        log.append(
            f"{empty.sum()} row(s) without a line were removed."
        )
    out = {}
    for name, rows in table[~empty].groupby(names[~empty], sort=False):
        try:
            out[name] = _read(
                rows.reset_index(drop=True), list(log), columns
            )
        except SurveyError as error:
            raise SurveyError(f"Line {name!r}: {error}") from None
    return out


def _names_of_lines(
    table: pd.DataFrame, columns: Mapping[str, str] | None
) -> pd.Series | None:
    """Return the name of the line of each row, or None."""
    given = {
        c: name
        for c, name in (columns or {}).items()
        if name in ("line", "site")
    }
    found, _ = find_columns(table, (), ["line", "site"], columns=given)
    if "line" not in found:
        return None
    names = table[found["line"]].map(_name, na_action="ignore")
    if "site" in found and table[found["site"]].nunique() > 1:
        sites = table[found["site"]].map(_name, na_action="ignore")
        names = sites + " " + names
    return names


def _name(value: Any) -> str:
    """Write 100.0 as "100"."""
    if isinstance(value, (float, np.floating)):
        return f"{value:g}"
    return str(value)


def _repeats_stations(
    table: pd.DataFrame, columns: Mapping[str, str] | None
) -> bool:
    given = {
        c: n for c, n in (columns or {}).items() if n == "station"
    }
    found, _ = find_columns(table, (), ["station"], columns=given)
    return (
        "station" in found
        and table[found["station"]].duplicated().any()
    )


def _read(
    table: pd.DataFrame,
    log: list[str],
    columns: Mapping[str, str] | None,
    keep_repeats: bool = False,
) -> pd.DataFrame:
    columns = {
        c: name
        for c, name in (columns or {}).items()
        if name not in ("line", "site")
    }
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
    same = out.duplicated()
    for name, column in find_operation(table).items():
        out[name] = column.to_numpy()
    if same.any():
        out = out[~same].reset_index(drop=True)
        log.append(f"{same.sum()} row(s) written twice were removed.")
    repeated = out["station"].duplicated()
    if repeated.any() and not keep_repeats:
        raise SurveyError(
            f"Station {out['station'][repeated].iloc[0]:g} appears "
            "more than once. Keep one line per file, and one reading "
            "per station, or join them with "
            "wx.DataProcessor(['repeats'])."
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
            stacklevel=4,
        )
