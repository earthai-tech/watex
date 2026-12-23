from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..compat.sklearn import YES_NO, StrOptions, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import find_columns, normalize_name
from ._river import choose_site, find_site, to_dates
from ._table import read_table
from ._water import TRACES, to_numbers

# Factor to mg of substance for each kg of dry matter.
CONTENT_UNITS = {
    "mg/kg": 1.0,
    "µg/g": 1.0,
    "ppm": 1.0,
    "µg/kg": 1e-3,
    "ng/g": 1e-3,
    "ppb": 1e-3,
    "ng/kg": 1e-6,
    "g/kg": 1e3,
    "%": 1e4,
}
_STARTS = (
    *("start", "startdate", "datestart"),
    *("debut", "datedebut", "début", "datedébut"),
)
_ENDS = ("end", "enddate", "dateend", "fin", "datefin", "stop")
_UNIT = re.compile(r"\s*[(\[]([^)\]]*)[)\]]\s*$")


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "unit": [StrOptions(CONTENT_UNITS)],
        "day_first": [*YES_NO, None],
    }
)
def read_contaminants(
    data: SurveyLike,
    *,
    site: str | None = None,
    unit: str = "mg/kg",
    day_first: bool | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read analyses of suspended matter or sediment, with dates.

    Parameters
    ----------
    %(data_survey)s
        One row for each sample and one column for each substance.
    site : str, optional
        Station to read, when the table has several.
    unit : str, default="mg/kg"
        Unit of the columns that do not name one, for dry matter:
        ``"mg/kg"``, ``"µg/kg"``, ``"ng/g"``. A unit in a column name
        has priority, such as ``"PCB 180 (µg/kg)"``.
    day_first : bool, optional
        True if 06/04/2011 is 6 April, False if it is 4 June. By
        default, WATex finds it from the order of the dates.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``date``, ``end`` if the file has the two dates of a trap,
        and the substances in mg/kg. Metals take their English name,
        and the other columns with numbers keep theirs. What WATex
        decided is listed in ``frame.attrs["log"]``, and
        ``frame.attrs["below"]`` gives, for each substance, the rows
        below the detection limit.

    Notes
    -----
    A value such as ``"<0.5"`` is replaced with half the limit.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_contaminants
    >>> lab = pd.DataFrame(
    ...     {
    ...         "Date début": ["2017-01-02", "2017-02-01"],
    ...         "Date fin": ["2017-01-30", "2017-03-01"],
    ...         "Pb": [31.0, 28.0],
    ...         "PCB 180 (µg/kg)": [4.0, "<1"],
    ...     }
    ... )
    >>> samples = read_contaminants(lab)
    >>> list(samples)
    ['date', 'end', 'lead', 'PCB 180']
    >>> samples["PCB 180"].tolist()
    [0.004, 0.0005]
    """
    table, log = read_table(data, sheet=sheet)
    given = dict(columns or {})
    names = {normalize_name(c): c for c in table}
    if not {"date", "end"} & set(given.values()):
        first = next((names[n] for n in _STARTS if n in names), None)
        if first is not None:
            given[first] = "date"
    if "end" not in given.values():
        last = next((names[n] for n in _ENDS if n in names), None)
        if last is not None:
            given[last] = "end"
    # A name that WATex does not know stays that of the substance.
    renamed = {
        k: v
        for k, v in given.items()
        if v not in ("date", "end", "site", *TRACES)
    }
    found, notes = find_columns(
        table,
        ["date"],
        ["end", "site", *TRACES],
        columns={k: v for k, v in given.items() if k not in renamed},
    )
    log += notes
    place = found.pop("site", None) or find_site(table, found)
    if place is not None:
        table = choose_site(table, place, site, log)
    elif site is not None:
        raise SurveyError(
            f"No column gives the station, so site={site!r} cannot "
            "be found. Name it with columns={'your column': 'site'}."
        )
    out = pd.DataFrame(index=table.index)
    for name in ("date", "end"):
        if name in found:
            column = table[found[name]]
            out[name] = to_dates(column, day_first, log)
    wanted = {c: n for n, c in found.items() if n in TRACES}
    skipped = {found["date"], found.get("end"), place}
    lost = []
    for column in table:
        if column in skipped or column in wanted:
            continue
        plain, _ = _split_unit(str(column))
        if column in renamed:
            wanted[column] = renamed[column]
        elif _has_numbers(table[column]):
            wanted[column] = plain
        else:
            lost.append(str(column))
    if not wanted:
        raise SurveyError(
            "No substance was found. Columns are: "
            f"{', '.join(map(str, table.columns))}. Use names such as "
            "lead or Pb."
        )
    if lost:
        log.append(f"Columns that were not read: {', '.join(lost)}.")
    below: dict[str, np.ndarray] = {}
    for column, name in wanted.items():
        if name in out:
            raise SurveyError(
                f"Two columns give {name!r}. Remove one of them."
            )
        values, limits = to_numbers(table[column], name)
        out[name] = values * _factor(str(column), unit)
        mark = np.zeros(len(table), dtype=bool)
        mark[list(limits)] = True
        below[name] = mark
    out = out.dropna(how="all", subset=list(below))
    keep = out["date"].notna()
    if not keep.all():
        log.append(
            f"{(~keep).sum()} row(s) without a date were removed."
        )
    out = out[keep].sort_values("date", kind="stable")
    if out.empty:
        raise SurveyError("No sample has a date and a value.")
    if "end" in out and (out["end"] < out["date"]).any():
        row = out.index[out["end"] < out["date"]][0]
        raise SurveyError(
            f"Row {row + 1} ends before it starts. Check its dates."
        )
    order = out.index.to_numpy()
    below = {n: m[order] for n, m in below.items()}
    if any(m.any() for m in below.values()):
        some = [n for n, m in below.items() if m.any()]
        log.append(
            "Values below a detection limit were replaced with half "
            f"the limit: {', '.join(some)}."
        )
    out = out.reset_index(drop=True)
    out.attrs["log"] = log
    out.attrs["below"] = {
        n: np.flatnonzero(m).tolist() for n, m in below.items()
    }
    return out


def _split_unit(header: str) -> tuple[str, str]:
    """Return the name of a column, and the unit in its brackets."""
    match = _UNIT.search(header)
    if match is None:
        return header.strip(), ""
    return header[: match.start()].strip(), match[1].strip()


def _factor(header: str, unit: str) -> float:
    _, given = _split_unit(header)
    if not given:
        return CONTENT_UNITS[unit]
    key = given.lower().replace("μ", "µ").replace("ug", "µg")
    key = key.replace(" ", "")
    if key not in CONTENT_UNITS:
        raise SurveyError(
            f"Unknown unit {given!r} in column {header!r}. Use one "
            f"of: {', '.join(CONTENT_UNITS)}."
        )
    return CONTENT_UNITS[key]


def _has_numbers(column: pd.Series) -> bool:
    """Say if a column holds values, or limits such as "<0.5"."""
    text = column.dropna().astype(str).str.strip().str.lstrip("<≤ ")
    text = text.str.replace(",", ".")
    return bool(pd.to_numeric(text, errors="coerce").notna().any())
