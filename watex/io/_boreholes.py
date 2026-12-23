from __future__ import annotations

import re
import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError, WatexWarning
from ..utils.geo import parse_angle
from ..utils.validation import find_columns
from ._table import read_table

_NUMBERS = (
    "elevation",
    "weathered",
    "bedrock",
    "depth",
    "flow",
    "static_level",
    "pump_depth",
)
_PLACES = {
    "longitude": "easting",
    "latitude": "northing",
}
_INFLOWS = ("inflow_top", "inflow_bottom")
# A place farther than this from the others is an error (degrees).
_FAR = 3.0


@with_docs(SHARED_DOCS)
def read_boreholes(
    data: SurveyLike,
    *,
    west: bool | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read the table of the boreholes of a drilling campaign.

    Names on several lines, coordinates in degrees, minutes and
    seconds, and depths such as ``66 - 75`` are understood.

    Parameters
    ----------
    %(data_survey)s
        It needs a column for the borehole, called ``site``,
        ``Village``, ``Forage`` or similar.
    west : bool, optional
        ``True`` if the longitudes are west of Greenwich and the file
        does not say it, with a letter or a minus.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        One row for each borehole, with the columns found among:

        - ``site``, ``district`` and ``formation``;
        - ``longitude`` and ``latitude`` (degrees), or ``easting`` and
          ``northing`` (m), and ``elevation`` (m);
        - ``weathered``, ``bedrock`` and ``depth``: thickness of the
          weathered ground, thickness drilled in the rock, and total
          depth (m);
        - ``inflow_top`` and ``inflow_bottom``: the first and the last
          depth where water came (m);
        - ``flow``, in the unit of the file, ``static_level`` and
          ``pump_depth`` (m).

        What WATex decided is listed in ``frame.attrs["log"]``.

    Warns
    -----
    WatexWarning
        If a longitude does not say east or west, or if a borehole is
        far from all the others. The place of the latter is removed.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_boreholes
    >>> field = pd.DataFrame(
    ...     {
    ...         "Village": ["A", "B"],
    ...         "X": ["003° 22' 58.9''", "003° 12' 10.0''"],
    ...         "Y": ["07° 14' 01.4''", "06° 53' 20.3''"],
    ...         "Altération (m)": [52, 2],
    ...         "AE (m)": ["66 - 75", "58"],
    ...         "Q (m3/h)": [5, 4],
    ...     }
    ... )
    >>> table = read_boreholes(field, west=True)
    >>> table[["site", "longitude", "inflow_top", "flow"]].round(3)
      site  longitude  inflow_top  flow
    0    A     -3.383        66.0     5
    1    B     -3.203        58.0     4
    """
    table, log = read_table(data, sheet=sheet)
    found, renamed = find_columns(
        table,
        ["site"],
        [
            *("district", "formation", "easting", "northing"),
            *("longitude", "latitude", "inflow", *_NUMBERS),
            *_INFLOWS,
        ],
        columns=columns,
    )
    log += renamed
    for degrees, metres in _PLACES.items():
        column = found.get(metres)
        if column is not None and _has_degrees(table[column]):
            if degrees in found:
                raise SurveyError(
                    f"Both {column!r} and {found[degrees]!r} could "
                    f"be the {degrees}. Remove one of them."
                )
            found[degrees] = found.pop(metres)
            log.append(f"Column {column!r} has degrees: {degrees}.")
    out = pd.DataFrame(
        {"site": table[found["site"]].astype(str).str.strip()}
    )
    for name in ("district", "formation"):
        if name in found:
            out[name] = table[found[name]]
    if {"longitude", "latitude"} <= set(found):
        _add_places(out, table, found, west, log)
    elif {"easting", "northing"} <= set(found):
        for name in ("easting", "northing"):
            out[name] = _to_numbers(table[found[name]], name, log)
    for name in _NUMBERS:
        if name in found:
            out[name] = _to_numbers(table[found[name]], name, log)
    if "inflow" in found:
        depths = table[found["inflow"]].map(_depths)
        out["inflow_top"] = depths.map(min, na_action="ignore")
        out["inflow_bottom"] = depths.map(max, na_action="ignore")
    for name in _INFLOWS:
        # A table that WATex has already read.
        if name in found and name not in out:
            out[name] = _to_numbers(table[found[name]], name, log)
    if "flow" in out and out["flow"].isna().any():
        log.append(
            f"{out['flow'].isna().sum()} borehole(s) have no flow: "
            "dry, or not tested."
        )
    _check_depths(out, log)
    out.attrs["log"] = log
    return out


def _has_degrees(column: pd.Series) -> bool:
    return column.astype(str).str.contains("[°º]").any()


def _add_places(out, table, found, west, log) -> None:
    given = table[found["longitude"]]
    x = given.map(parse_angle, na_action="ignore").astype(float)
    y = (
        table[found["latitude"]]
        .map(parse_angle, na_action="ignore")
        .astype(float)
    )
    said = (x < 0).any() or given.astype(str).str.contains(
        "[EWOewo]"
    ).any()
    if west and not said:
        x = -x
        log.append("The longitudes were read as west of Greenwich.")
    elif west is None and not said and _has_degrees(given):
        _warn(
            "The longitudes do not say east or west, and were read "
            "as east. Use west=True if they are west of Greenwich, "
            "as in Ivory Coast.",
            log,
        )
    far = (np.abs(x - x.median()) > _FAR) | (
        np.abs(y - y.median()) > _FAR
    )
    if far.any() and len(out) > 2:
        _warn(
            "These boreholes are very far from the others, so their "
            f"places were removed: {', '.join(out['site'][far])}.",
            log,
        )
        x, y = x.mask(far), y.mask(far)
    out["longitude"], out["latitude"] = x, y


def _warn(text: str, log: list[str]) -> None:
    log.append(text)
    warnings.warn(text, WatexWarning, stacklevel=4)


def _to_numbers(
    column: pd.Series, name: str, log: list[str]
) -> pd.Series:
    if pd.api.types.is_numeric_dtype(column):
        return column
    text = column.astype(str).str.strip().str.replace(",", ".")
    out = pd.to_numeric(text, errors="coerce")
    lost = column.notna() & (text != "") & out.isna()
    if lost.any():
        log.append(
            f"{lost.sum()} value(s) of {name!r} are not numbers and "
            f"were left out. The first is {column[lost].iloc[0]!r}."
        )
    return out


def _depths(cell: object) -> list[float] | float:
    """Read "63 - 68 - 72,2" as three depths."""
    found = re.findall(r"\d+(?:[.,]\d+)?", str(cell))
    if not found:
        return np.nan
    return [float(d.replace(",", ".")) for d in found]


def _check_depths(out: pd.DataFrame, log: list[str]) -> None:
    if {"weathered", "bedrock", "depth"} <= set(out):
        total = out["weathered"] + out["bedrock"]
        wrong = (total - out["depth"]).abs() > 1
        if wrong.any():
            log.append(
                "The weathered ground and the rock do not add up to "
                f"the depth at: {', '.join(out['site'][wrong])}."
            )
    if {"static_level", "pump_depth"} <= set(out):
        wrong = out["static_level"] >= out["pump_depth"]
        if wrong.any():
            log.append(
                "The pump is above the water at: "
                f"{', '.join(out['site'][wrong])}."
            )
