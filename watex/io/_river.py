from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..compat.sklearn import YES_NO, StrOptions, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.units import FLOW_UNITS, to_si
from ..utils.validation import (
    check_option,
    find_columns,
    normalize_name,
)
from ._table import read_table

CONCENTRATION_UNITS = {"mg/L": 1.0, "g/L": 1000.0, "kg/m3": 1000.0}
_PLACES = ("station", "stations", "gauge", "gage", "stationname")
_KNOWN = ("flow", "turbidity", "concentration", "rain")


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "flow_unit": [StrOptions(FLOW_UNITS)],
        "concentration_unit": [StrOptions(CONCENTRATION_UNITS)],
        "day_first": [*YES_NO, None],
    }
)
def read_river(
    data: SurveyLike,
    *,
    site: str | None = None,
    flow_unit: str = "m3/s",
    concentration_unit: str = "mg/L",
    day_first: bool | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read the measurements of a river station, with their dates.

    Parameters
    ----------
    %(data_survey)s
    site : str, optional
        Station to read, when the table has several. Its name is in
        the column ``site``.
    flow_unit : str, default="m3/s"
        Unit of the flow in the file: ``"m3/s"``, ``"m3/h"``,
        ``"m3/day"``, ``"L/s"`` or ``"L/min"``.
    concentration_unit : {"mg/L", "g/L", "kg/m3"}, default="mg/L"
        Unit of the suspended matter in the file.
    day_first : bool, optional
        True if 06/04/2011 is 6 April, False if it is 4 June. By
        default, WATex finds it from the order of the dates.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``date``, then the columns found: ``flow`` (m3/s),
        ``turbidity`` (NTU), ``concentration`` of suspended matter
        (mg/L) and ``rain`` (mm). Other columns with numbers keep
        their name. Rows are sorted, and a date that appears twice
        takes the mean. What WATex decided is listed in
        ``frame.attrs["log"]``.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_river
    >>> field = pd.DataFrame(
    ...     {
    ...         "Date": ["13/06/2024 08:00", "13/06/2024 09:00"],
    ...         "Débit": [420.0, 435.0],
    ...         "MES": [31.0, 38.0],
    ...     }
    ... )
    >>> river = read_river(field)
    >>> list(river)
    ['date', 'flow', 'concentration']
    """
    table, log = read_table(data, sheet=sheet)
    found, renamed = find_columns(
        table, ["date"], ["site", *_KNOWN], columns=columns
    )
    log += renamed
    place = found.get("site") or find_site(table, found)
    if place is not None:
        found["site"] = place
    if "site" in found:
        table = choose_site(table, found["site"], site, log)
    elif site is not None:
        raise SurveyError(
            f"No column gives the station, so site={site!r} cannot "
            "be found. Name it with columns={'your column': 'site'}."
        )
    out = pd.DataFrame(
        {"date": to_dates(table[found["date"]], day_first, log)}
    )
    for name in _KNOWN:
        if name in found:
            out[name] = _to_values(table[found[name]], name)
    if "flow" in out:
        out["flow"] = to_si(out["flow"].to_numpy(), flow_unit)
    if "concentration" in out:
        out["concentration"] *= CONCENTRATION_UNITS[concentration_unit]
    used = set(found.values())
    others = [
        c
        for c in table
        if c not in used and pd.api.types.is_numeric_dtype(table[c])
    ]
    for name in others:
        out[str(name)] = table[name].to_numpy(dtype=float)
    if out.shape[1] == 1:
        raise SurveyError(
            "The table has dates but no measurement. Columns are: "
            f"{', '.join(map(str, table.columns))}. Name them with "
            "columns={'your column': 'flow'}."
        )
    empty = out["date"].isna()
    if empty.any():
        log.append(
            f"{empty.sum()} row(s) without a date were removed."
        )
        out = out[~empty]
    if out["date"].duplicated().any():
        log.append(
            f"{out['date'].duplicated().sum()} date(s) appear more "
            "than once. Their values were averaged."
        )
        out = out.groupby("date", as_index=False).mean()
    elif not out["date"].is_monotonic_increasing:
        log.append("Rows were sorted by date.")
    out = out.sort_values("date").reset_index(drop=True)
    out.attrs["log"] = log
    return out


def find_site(table: pd.DataFrame, found: dict[str, Any]) -> Any:
    """Return the column of the station, or None.

    On a river, a station is a place and not a distance.
    """
    for name in table:
        if (
            normalize_name(name) in _PLACES
            and name not in found.values()
        ):
            return name
    return None


def choose_site(
    table: pd.DataFrame, column: str, site: str | None, log: list[str]
) -> pd.DataFrame:
    """Keep the rows of one station."""
    names = table[column].astype(str)
    known = names.unique().tolist()
    if site is None:
        if len(known) > 1:
            raise SurveyError(
                f"The table has {len(known)} stations. Choose one "
                f"with `site`: {', '.join(map(repr, known[:8]))}."
            )
        return table
    check_option(site, known, "site")
    log.append(f"Only the station {site!r} was read.")
    return table[names == site].reset_index(drop=True)


def _to_values(column: pd.Series, name: str) -> pd.Series:
    values = pd.to_numeric(column, errors="coerce")
    lost = column.notna() & values.isna()
    if lost.any():
        raise SurveyError(
            f"`{name}` has the value {column[lost].iloc[0]!r}, which "
            "is not a number. Leave a missing value empty."
        )
    if (values < 0).any():
        raise SurveyError(
            f"`{name}` is {values[values < 0].iloc[0]:g} at row "
            f"{int(values.index[values < 0][0]) + 1}. It must be 0 or "
            "more. Leave a missing value empty."
        )
    return values.astype(float)


def to_dates(
    column: pd.Series, day_first: bool | None, log: list[str]
) -> pd.Series:
    """Read the dates, and find if the day comes first."""
    if pd.api.types.is_datetime64_any_dtype(column):
        return _without_zone(column, log)
    text = column.astype("string").str.strip().replace("", pd.NA)
    numbers = text.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
    both = numbers.notna().all(axis=1)
    if both.any() and day_first is None:
        first, second = (numbers[both][k].astype(int) for k in (0, 1))
        if (first > 12).any():
            day_first = True
        elif (second > 12).any():
            day_first = False
        else:
            # The right reading has no long jumps between two rows.
            jumps = [
                _parse(text, choice).diff().abs().sum()
                for choice in (True, False)
            ]
            day_first = bool(jumps[0] <= jumps[1])
        log.append(
            f"Dates such as {text[both].iloc[0]!r} were read with the "
            f"{'day' if day_first else 'month'} first. Change it with "
            "`day_first`."
        )
    out = _parse(text, bool(day_first) and bool(both.any()))
    lost = text.notna() & out.isna()
    if lost.any():
        raise SurveyError(
            f"The date {text[lost].iloc[0]!r} cannot be read. Write "
            "it such as 2024-06-13 08:00."
        )
    return _without_zone(out, log)


def _parse(text: pd.Series, day_first: bool) -> pd.Series:
    # One format for all the rows is fast, and is usually right.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = pd.to_datetime(text, dayfirst=day_first, errors="coerce")
    left = text.notna() & out.isna()
    if left.any():
        out[left] = pd.to_datetime(
            text[left],
            dayfirst=day_first,
            format="mixed",
            errors="coerce",
        )
    return out


def _without_zone(dates: pd.Series, log: list[str]) -> pd.Series:
    if getattr(dates.dt, "tz", None) is None:
        return dates.astype("datetime64[ns]")
    log.append("The dates were converted to UTC.")
    out = dates.dt.tz_convert("UTC").dt.tz_localize(None)
    return out.astype("datetime64[ns]")
