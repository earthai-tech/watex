from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import (
    check_option,
    check_series,
    find_columns,
    normalize_name,
)
from ._table import read_table

# Full spacing: half spacing used by WATex.
_FULL = {"ab": "ab2", "mn": "mn2"}
_NOT_SOUNDINGS = [
    "station",
    "easting",
    "northing",
    "longitude",
    "latitude",
]


@with_docs(SHARED_DOCS)
def read_ves(
    data: SurveyLike,
    *,
    sounding: str | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read one vertical electrical sounding.

    Parameters
    ----------
    %(data_survey)s
    sounding : str, optional
        Column to read when the file holds several soundings, such as
        ``"SE1"``.
    %(columns)s
        If your spacings are the full AB and MN, use ``{"AB": "ab",
        "MN": "mn"}`` and WATex divides them by two.
    %(sheet)s

    Returns
    -------
    DataFrame
        ``ab2`` (m), ``mn2`` (m, when it is in the file) and
        ``resistivity`` (ohm.m), in the order of the file. What WATex
        decided is listed in ``frame.attrs["log"]``.

    See Also
    --------
    read_soundings : Read all the soundings of a file.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_ves
    >>> field = pd.DataFrame(
    ...     {"AB/2": [1, 2], "SE1": [94, 118], "SE2": [29, 50]}
    ... )
    >>> read_ves(field, sounding="SE2")
       ab2  resistivity
    0  1.0         29.0
    1  2.0         50.0
    """
    soundings = read_soundings(data, columns=columns, sheet=sheet)
    if sounding is not None:
        return soundings[
            check_option(sounding, list(soundings), "sounding")
        ]
    if len(soundings) > 1:
        names = list(soundings)
        raise SurveyError(
            f"This table holds {len(names)} soundings: "
            f"{', '.join(map(repr, names))}. Choose one with "
            f"sounding={names[0]!r}, or read them all with "
            "read_soundings."
        )
    return next(iter(soundings.values()))


@with_docs(SHARED_DOCS)
def read_soundings(
    data: SurveyLike,
    *,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> dict[str, pd.DataFrame]:
    """Read all the soundings of a table.

    There is one column for each sounding, or a column ``sounding``
    with its name in each row.

    Parameters
    ----------
    %(data_survey)s
    %(columns)s
    %(sheet)s

    Returns
    -------
    dict
        Sounding names and tables, each as :func:`read_ves` returns it.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_soundings
    >>> field = pd.DataFrame(
    ...     {"AB/2": [1, 2], "SE1": [94, 118], "SE2": [29, 50]}
    ... )
    >>> list(read_soundings(field))
    ['SE1', 'SE2']
    """
    table, log = read_table(data, sheet=sheet, wanted="sounding")
    table = _read_wenner(table, columns, log)
    table, columns = _halve(table, dict(columns or {}), log)
    found, renamed = find_columns(
        table, ["ab2"], ["mn2", "resistivity"], columns=columns
    )
    log += renamed

    if "resistivity" in found:
        # One sounding below the other, with a column for the name.
        places, _ = find_columns(table, [], ["sounding", "site"])
        name = places.get("sounding", places.get("site"))
        if (
            name is not None
            and table[name].nunique() > 1
            and table.groupby(name).size().min() > 1
        ):
            names = table[name]
            if "sounding" in places and "site" in places:
                sites = table[places["site"]]
                if sites.nunique() > 1:
                    names = sites.map(str) + " " + names.map(str)
            return {
                str(one): _sounding(
                    str(one),
                    rows[
                        [
                            found[n]
                            for n in ("ab2", "mn2")
                            if n in found
                        ]
                    ].set_axis(
                        [n for n in ("ab2", "mn2") if n in found],
                        axis=1,
                    ),
                    rows[found["resistivity"]],
                    log,
                )
                for one, rows in table.groupby(names, sort=False)
            }
        values = {"resistivity": table[found["resistivity"]]}
    else:
        places, _ = find_columns(table, [], _NOT_SOUNDINGS)
        used = {*found.values(), *places.values()}
        values = {
            str(name): table[name]
            for name in table
            if name not in used
            and pd.api.types.is_numeric_dtype(table[name])
        }
    if not values:
        raise SurveyError(
            "No resistivity column found. Columns are: "
            f"{', '.join(map(str, table.columns))}. "
            "Name it with columns={'your column': 'resistivity'}."
        )
    spacings = pd.DataFrame(
        {n: table[found[n]] for n in ("ab2", "mn2") if n in found}
    )
    return {
        name: _sounding(name, spacings, v, log)
        for name, v in values.items()
    }


def _read_wenner(
    table: pd.DataFrame,
    columns: Mapping[str, str] | None,
    log: list[str],
) -> pd.DataFrame:
    """Read the field sheet of a Wenner sounding: only ``a``."""
    names = {normalize_name(c): c for c in table}
    spacing = names.get("a")
    if spacing is None or columns or {"m", "n", "b"} & set(names):
        return table
    if find_columns(table, [], ["ab2"])[0] or {"ab"} & set(names):
        return table
    log.append(
        f"Column {spacing!r} is the distance between the electrodes "
        "of a Wenner array: AB/2 is 1.5 times this distance, and "
        "MN/2 is half of it."
    )
    size = check_series(table[spacing], str(spacing), positive=True)
    table = table.drop(columns=spacing)
    table.insert(0, "AB/2", 1.5 * size)
    table.insert(1, "MN/2", size / 2)
    return table


def _halve(
    table: pd.DataFrame, columns: dict[str, str], log: list[str]
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Convert full spacings. Do not guess when a name is not clear."""
    for full, half in _FULL.items():
        given = [c for c, name in columns.items() if name == full]
        if given:
            name = given[0]
            if name not in table:
                raise SurveyError(
                    f"Column {name!r} not found. Columns are: "
                    f"{', '.join(map(str, table.columns))}."
                )
            table[name] = check_series(table[name], str(name)) / 2
            columns[name] = half
            log.append(
                f"Column {name!r} was divided by two to get {half!r}."
            )
            continue
        if half in columns.values():
            continue
        for name in table:
            if normalize_name(name) == full and name not in columns:
                raise SurveyError(
                    f"Column {name!r} can be the full spacing or "
                    f"half of it. Use columns={{{name!r}: {full!r}}} "
                    "for the full spacing, or "
                    f"columns={{{name!r}: {half!r}}} for half."
                )
    return table, columns


def _sounding(
    name: str,
    spacings: pd.DataFrame,
    values: pd.Series,
    log: list[str],
) -> pd.DataFrame:
    log = list(log)
    measured = values.notna()
    if not measured.all():
        log.append(
            f"{(~measured).sum()} row(s) without resistivity were "
            "removed."
        )
    out = pd.DataFrame(
        {
            column: check_series(
                spacings[column][measured], column, positive=True
            )
            for column in spacings
        }
    )
    out["resistivity"] = check_series(
        values[measured], name, positive=True
    )
    if "mn2" in out:
        wrong = np.flatnonzero(out["mn2"] >= out["ab2"])
        if wrong.size:
            i = wrong[0]
            raise SurveyError(
                "MN must be smaller than AB. At AB/2 = "
                f"{out['ab2'][i]:g} m, MN/2 is {out['mn2'][i]:g} m."
            )
    out.attrs["log"] = log
    return out
