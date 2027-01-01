from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..compat.sklearn import YES_NO, StrOptions, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.units import FLOW_UNITS, to_si
from ..utils.validation import find_columns, normalize_name
from ._river import to_dates
from ._table import read_table

#: What a plant measures on the raw water.
RAW = (
    "turbidity",
    "ph",
    "conductivity",
    "temperature",
    "alkalinity",
    "color",
    "uv254",
)
_PLANT = (*RAW, "dose", "settled_turbidity", "flow", "rain")
_JARS = ("dose", "settled_turbidity")

# Spellings of the tables of a plant. They stay here, because "raw" or
# "dose" mean something else in other files.
_SPELLINGS = {
    "turbidity": (
        "rawturbidity",
        "rawwaterturbidity",
        "turbidityraw",
        "turbraw",
        "turbiditebrute",
        "turbiditeeaubrute",
        "turbiditedeleaubrute",
    ),
    "ph": ("rawph", "phraw", "phbrut", "pheaubrute"),
    "conductivity": (
        "rawconductivity",
        "conductivityraw",
        "condraw",
        "conductivitebrute",
        "conductiviteeaubrute",
    ),
    "temperature": (
        "temp",
        "watertemperature",
        "temperatureraw",
        "rawtemperature",
        "temperatureeaubrute",
        "temperaturedeleau",
        "t°",
    ),
    "alkalinity": (
        "rawalkalinity",
        "alkalinityraw",
        "alcaliniteeaubrute",
    ),
    "color": ("colour", "rawcolor", "colorraw", "couleur"),
    "uv254": ("uv", "uva254", "absorbance", "absorbanceuv254"),
    "dose": (
        "coagulant",
        "coagulantdose",
        "dosecoagulant",
        "dosedecoagulant",
        "alumdose",
        "alum",
        "dosesulfate",
        "dosesulfatedalumine",
        "sulfatedalumine",
        "sulfatealumine",
        "doseappliquee",
        "tauxdetraitement",
    ),
    "settled_turbidity": (
        "settled",
        "settledwaterturbidity",
        "turbiditysettled",
        "turbiditedecantee",
        "turbiditeeaudecantee",
        "turbiditeresiduelle",
        "residualturbidity",
        "supernatantturbidity",
        "turbiditesurnageant",
    ),
    "flow": ("rawflow", "plantflow", "debiteaubrute", "debitusine"),
    "rain": ("rainupstream", "pluieamont"),
    "final_ph": (
        "phfinal",
        "phapres",
        "settledph",
        "phsettled",
        "phdecante",
        "pheaudecantee",
    ),
    "test": (
        "testid",
        "jartest",
        "jartestid",
        "essai",
        "numeroessai",
        "nessai",
    ),
}
_ACCENTS = str.maketrans("éèêëàâîïôûùç", "eeeeaaiiouuc")
_ABOVE = re.compile(r"\s*[>≥]\s*(\d+(?:[.,]\d+)?)\s*")
_BELOW = re.compile(r"\s*[<≤]\s*(\d+(?:[.,]\d+)?)\s*")


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "flow_unit": [StrOptions(FLOW_UNITS)],
        "day_first": [*YES_NO, None],
    }
)
def read_plant(
    data: SurveyLike,
    *,
    flow_unit: str = "m3/h",
    day_first: bool | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read the records of a water treatment plant, with their dates.

    Parameters
    ----------
    %(data_survey)s
    flow_unit : str, default="m3/h"
        Unit of the flow in the file: ``"m3/s"``, ``"m3/h"``,
        ``"m3/day"``, ``"L/s"`` or ``"L/min"``.
    day_first : bool, optional
        True if 06/04/2026 is 6 April, False if it is 4 June. By
        default, WATex finds it from the order of the dates.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``date``, then the columns found. For the raw water:
        ``turbidity`` (NTU), ``ph``, ``conductivity`` (µS/cm),
        ``temperature`` (°C), ``alkalinity`` (mg/L of CaCO3),
        ``color`` and ``uv254``. For the plant: ``dose`` of coagulant
        (mg/L), ``settled_turbidity`` (NTU), ``flow`` (m3/h) and
        ``rain`` (mm). Other columns with numbers keep their name.
        Rows are sorted, and what WATex decided is in
        ``frame.attrs["log"]``.

    See Also
    --------
    watex.SensorCheck : Find the values that a sensor got wrong.

    Notes
    -----
    A word such as ``"fault"`` in a column of numbers becomes a
    missing value. ``">1000"`` becomes 1000 and ``"<0.1"`` becomes
    0.05. The strange values stay: ``SensorCheck`` looks for them.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_plant
    >>> book = pd.DataFrame(
    ...     {
    ...         "Date": ["14/07/2026 14:00", "14/07/2026 15:00"],
    ...         "Turbidité brute (NTU)": [60, 380],
    ...         "Dose coagulant (mg/L)": [14, 32],
    ...         "Turbidité décantée": [3.1, "panne"],
    ...     }
    ... )
    >>> plant = read_plant(book)
    >>> list(plant)
    ['date', 'turbidity', 'dose', 'settled_turbidity']
    """
    table, log = read_table(data, sheet=sheet)
    found = _find(table, ["date"], _PLANT, columns, log)
    dates = to_dates(table[found["date"]], day_first, log)
    out = pd.DataFrame({"date": dates})
    for name in _PLANT:
        if name in found:
            out[name] = _to_values(table[found[name]], name, log)
    if "flow" in out:
        out["flow"] = 3600 * to_si(out["flow"], flow_unit)
    used = set(found.values())
    for name in table:
        if name in used:
            continue
        if pd.api.types.is_numeric_dtype(table[name]):
            out[str(name)] = table[name].to_numpy(dtype=float)
    if out.shape[1] == 1:
        raise SurveyError(
            "The table has dates but no measurement of a plant. "
            f"Columns are: {', '.join(map(str, table.columns))}. "
            "Name them with columns={'your column': 'turbidity'}."
        )
    return _sort(out, log)


@with_docs(SHARED_DOCS)
@validate_params({"day_first": [*YES_NO, None]})
def read_jar_tests(
    data: SurveyLike,
    *,
    day_first: bool | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read jar tests, one row for each jar.

    Parameters
    ----------
    %(data_survey)s
    day_first : bool, optional
        True if 06/04/2026 is 6 April, False if it is 4 June. By
        default, WATex finds it from the order of the dates.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``test``, ``dose`` (mg/L) and ``settled_turbidity`` (NTU),
        and if the file has them: ``date``, ``final_ph`` and the raw
        water of the test, with the names of :func:`read_plant`. What
        WATex decided is in ``frame.attrs["log"]``.

    See Also
    --------
    watex.JarTest : Find the best dose of each test.

    Notes
    -----
    Without a column ``test``, a new test begins when the date
    changes, or when the dose is not higher than in the jar before.
    So write the jars of a test from the smallest dose to the
    largest. The date and the raw water can be written on the first
    jar only.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_jar_tests
    >>> book = pd.DataFrame(
    ...     {
    ...         "Alum dose (mg/L)": [10, 20, 30, 10, 20, 30],
    ...         "Settled turbidity": [9, 4, 2, 30, 14, 6],
    ...     }
    ... )
    >>> read_jar_tests(book)["test"].tolist()
    ['1', '1', '1', '2', '2', '2']
    """
    table, log = read_table(data, sheet=sheet)
    names = ["test", "date", "final_ph", *RAW]
    found = _find(table, _JARS, names, columns, log)
    out = pd.DataFrame(index=table.index)
    if "date" in found:
        dates = to_dates(table[found["date"]], day_first, log)
        out["date"] = dates
    for name in ("dose", "settled_turbidity", "final_ph", *RAW):
        if name in found:
            values = _to_values(table[found[name]], name, log)
            if (values < 0).any():
                row = int(np.flatnonzero(values < 0)[0]) + 1
                raise SurveyError(
                    f"`{name}` is negative at row {row}. Leave a "
                    "missing value empty."
                )
            out[name] = values
    if "test" in found:
        names_ = table[found["test"]].ffill()
        out.insert(0, "test", names_.map(_label).astype(object))
        if names_.isna().any():
            raise SurveyError("The first jar has no name of test.")
    else:
        out.insert(0, "test", _split_tests(out))
        count = out["test"].nunique()
        log.append(
            f"No column gives the test, so WATex found {count} from "
            "the dates and the order of the doses."
        )
    # Written on the first jar only, they are for the whole test.
    shared = [n for n in ("date", *RAW) if n in out]
    if shared:
        groups = out.groupby("test", sort=False)
        out[shared] = groups[shared].transform(
            lambda column: column.ffill().bfill()
        )
    lost = out[list(_JARS)].isna().any(axis=1)
    if lost.any():
        log.append(
            f"{int(lost.sum())} jar(s) without a dose or a settled "
            "turbidity were left out."
        )
        out = out[~lost]
    if out.empty:
        raise SurveyError(
            "No jar has both a dose and a settled turbidity."
        )
    out = out.reset_index(drop=True)
    out.attrs["log"] = log
    return out


def _find(
    table: pd.DataFrame,
    required: Sequence[str],
    optional: Sequence[str],
    columns: Mapping[str, str] | None,
    log: list[str],
    spellings: Mapping[str, tuple[str, ...]] = _SPELLINGS,
) -> dict[str, Any]:
    """Find the columns, with the names that plants use."""
    given = dict(columns or {})
    wanted = [n for n in (*required, *optional) if n not in table]
    free = [c for c in table if c not in given]
    for name in wanted:
        if name in given.values():
            continue
        same = [
            c
            for c in free
            if _plain(c) in spellings.get(name, ()) and c not in given
        ]
        if len(same) == 1:
            given[same[0]] = name
            log.append(
                f"Column {str(same[0])!r} was read as {name!r}."
            )
    found, renamed = find_columns(
        table, required, optional, columns=given
    )
    log += renamed
    return found


def _plain(name: Any) -> str:
    text = normalize_name(name).translate(_ACCENTS)
    return re.sub(r"['’/,:]", "", text)


def _to_values(
    column: pd.Series, name: str, log: list[str]
) -> pd.Series:
    """Return numbers. A word becomes a missing value."""
    if pd.api.types.is_numeric_dtype(column):
        return column.astype(float)
    values = np.full(len(column), np.nan)
    words: list[str] = []
    for i, cell in enumerate(column):
        if not isinstance(cell, str):
            values[i] = np.nan if pd.isna(cell) else float(cell)
            continue
        text = cell.strip()
        if not text:
            continue
        above, below = _ABOVE.fullmatch(text), _BELOW.fullmatch(text)
        if above or below:
            limit = float((above or below)[1].replace(",", "."))
            values[i] = limit if above else limit / 2
            continue
        try:
            values[i] = float(text.replace(",", "."))
        except ValueError:
            words.append(text)
    if words:
        some = ", ".join(map(repr, dict.fromkeys(words[:3])))
        log.append(
            f"{len(words)} value(s) of `{name}` are not numbers "
            f"({some}), and were read as missing."
        )
    return pd.Series(values, index=column.index)


def _split_tests(jars: pd.DataFrame) -> pd.Series:
    """Number the tests, when nothing names them."""
    new = jars["dose"].diff().le(0)
    if "date" in jars:
        date = jars["date"].ffill()
        new |= date.ne(date.shift()) & date.notna()
    new.iloc[0] = True
    return new.cumsum().astype(str).astype(object)


def _label(value: Any) -> Any:
    """Write the test 3.0 of a spreadsheet as 3."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value if pd.isna(value) else str(value).strip()


def _sort(out: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    attrs = dict(out.attrs)
    empty = out["date"].isna()
    if empty.any():
        log.append(
            f"{empty.sum()} row(s) without a date were removed."
        )
        out = out[~empty]
    if out.empty:
        raise SurveyError("No row has a date.")
    twice = out["date"].duplicated()
    if twice.any():
        log.append(
            f"{twice.sum()} date(s) appear more than once. Their "
            "values were averaged."
        )
        out = out.groupby("date", as_index=False).mean()
    elif not out["date"].is_monotonic_increasing:
        log.append("Rows were sorted by date.")
    out = out.sort_values("date").reset_index(drop=True)
    out.attrs.update(attrs, log=log)
    return out
