from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..compat.sklearn import StrOptions, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.chemistry import EQUIVALENT, MOLAR
from ..utils.validation import find_columns
from ._table import read_table

TRACES = (
    "aluminium",
    "antimony",
    "arsenic",
    "barium",
    "beryllium",
    "boron",
    "cadmium",
    "chromium",
    "cobalt",
    "copper",
    "cyanide",
    "iron",
    "lead",
    "lithium",
    "manganese",
    "mercury",
    "molybdenum",
    "nickel",
    "selenium",
    "uranium",
    "vanadium",
    "zinc",
)
_OTHERS = (
    "alkalinity",
    "ph",
    "conductivity",
    "tds",
    "chlorine",
    "suspended_solids",
)
_COUNTS = ("turbidity", "e_coli")
UNITS = ("mg/L", "meq/L", "mmol/L")
# One mg/L of CaCO3 is 1/50.04 meq/L.
_CACO3 = 50.04
_BRACKETS = re.compile(r"[(\[](.*?)[)\]]")
_LESS = re.compile(r"\s*[<≤]\s*(\d+(?:[.,]\d+)?)\s*")
_ABSENT = {"nd", "n.d.", "nm", "n.a.", "na", "-", "--", "/"}


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "unit": [StrOptions(UNITS)],
    }
)
def read_water(
    data: SurveyLike,
    *,
    unit: str = "mg/L",
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read water analyses, one row for each sample.

    Parameters
    ----------
    %(data_survey)s
    unit : {"mg/L", "meq/L", "mmol/L"}, default="mg/L"
        Unit of the ions. A unit in a column name has priority, for
        example ``"As (µg/L)"``. Metals are always in mg/L unless
        their column names another unit.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``site`` and the substances found, all in mg/L;
        ``conductivity`` in µS/cm; ``ph``; ``turbidity`` in NTU;
        ``e_coli`` in counts per 100 mL. What WATex decided is listed
        in ``frame.attrs["log"]``. ``frame.attrs["below"]`` gives the
        detection limits of the values written such as ``"<0.01"``.

    Notes
    -----
    A value below a detection limit is replaced with half the limit.
    A missing value stays missing.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_water
    >>> lab = pd.DataFrame(
    ...     {"Forage": ["F1"], "Ca": [40.0], "As (µg/L)": ["<10"]}
    ... )
    >>> read_water(lab)[["calcium", "arsenic"]].iloc[0].tolist()
    [40.0, 0.005]
    """
    table, log = read_table(data, sheet=sheet)
    names = ["site", *EQUIVALENT, *TRACES, *_OTHERS, *_COUNTS]
    found, renamed = find_columns(table, [], names, columns=columns)
    log += renamed
    known = [n for n in found if n != "site"]
    if not known:
        raise SurveyError(
            "No substance was found. Columns are: "
            f"{', '.join(map(str, table.columns))}. Use names such as "
            "calcium or Ca, or name them with `columns`."
        )
    unread = [c for c in table if c not in set(found.values())]
    if unread:
        log.append(
            "Columns that were not read: "
            f"{', '.join(map(str, unread))}."
        )
    out = pd.DataFrame(index=table.index)
    out["site"] = (
        table[found["site"]].astype(str)
        if "site" in found
        else [f"sample {i}" for i in range(1, len(table) + 1)]
    )
    below: dict[str, dict[int, float]] = {}
    for name in known:
        values, limits = to_numbers(table[found[name]], name)
        factor = _factor(name, str(found[name]), unit)
        out[name] = values * factor
        if limits:
            below[name] = {i: v * factor for i, v in limits.items()}
    if below:
        log.append(
            "Values below a detection limit were replaced with half "
            f"the limit: {', '.join(below)}."
        )
    if "alkalinity" in out:
        _use_alkalinity(out, log)
    _check_units(out, log)
    out.attrs["log"] = log
    out.attrs["below"] = below
    return out


def to_numbers(
    column: pd.Series, name: str
) -> tuple[np.ndarray, dict[int, float]]:
    """Return the values, and the detection limits by row."""
    values = np.full(len(column), np.nan)
    limits: dict[int, float] = {}
    for i, cell in enumerate(column):
        if cell is None:
            continue
        if isinstance(cell, str):
            less = _LESS.fullmatch(cell)
            if less:
                limits[i] = float(less[1].replace(",", "."))
                values[i] = limits[i] / 2
                continue
            if not cell.strip() or cell.strip().lower() in _ABSENT:
                continue
            cell = cell.strip().replace(",", ".")
        try:
            values[i] = float(cell)
        except (TypeError, ValueError):
            raise SurveyError(
                f"Row {i + 1} of {name!r} is not a number: {cell!r}."
            ) from None
    if (values < 0).any() or np.isinf(values).any():
        raise SurveyError(
            f"`{name}` has a negative or infinite value. "
            "`LabCheck` finds them all and writes a clean table."
        )
    return values, limits


def _factor(name: str, header: str, unit: str) -> float:
    """Return the factor to mg/L, or to µS/cm for conductivity."""
    if name in _COUNTS or name == "ph":
        return 1.0
    bracket = _BRACKETS.search(header)
    given = bracket[1].strip() if bracket else ""
    key = given.lower().replace("μ", "µ").replace("ug", "µg")
    key = key.replace(" ", "")
    if name == "conductivity":
        factors: dict[str, Any] = {
            "": 1.0,
            "µs/cm": 1.0,
            "us/cm": 1.0,
            "ms/cm": 1000.0,
            "ds/m": 1000.0,
            "ms/m": 10.0,
            "s/m": 10000.0,
        }
    else:
        factors = {"mg/l": 1.0, "µg/l": 1e-3, "g/l": 1e3, "ppm": 1.0}
        factors["ppb"] = 1e-3
        if name in EQUIVALENT:
            factors["meq/l"] = EQUIVALENT[name]
            factors["mmol/l"] = MOLAR[name]
            factors[""] = factors[unit.lower()]
        else:
            factors[""] = 1.0
        if name == "alkalinity":
            factors["meq/l"] = _CACO3
            factors["mg/lcaco3"] = factors["mg/lascaco3"] = 1.0
    if key not in factors:
        raise SurveyError(
            f"Unknown unit {given!r} in column {header!r}. Use one "
            f"of: {', '.join(k for k in factors if k)}."
        )
    return factors[key]


def _use_alkalinity(out: pd.DataFrame, log: list[str]) -> None:
    """Take the bicarbonate from the alkalinity where it is absent."""
    computed = out["alkalinity"] / _CACO3 * EQUIVALENT["bicarbonate"]
    known = out.get("bicarbonate")
    if known is None:
        out["bicarbonate"] = computed
    elif known.isna().any():
        out["bicarbonate"] = known.fillna(computed)
    else:
        return
    log.append(
        "Bicarbonate was computed from the alkalinity, taken in mg/L "
        "of CaCO3."
    )


def _check_units(out: pd.DataFrame, log: list[str]) -> None:
    """Warn about values that look like another unit."""
    for name, high in (("arsenic", 5), ("lead", 5), ("cadmium", 1)):
        if name in out and out[name].max() > high:
            log.append(
                f"`{name}` reaches {out[name].max():g} mg/L, which is "
                "very unusual. If it is in µg/L, name the column "
                f"'{name} (µg/L)'."
            )
    if "conductivity" in out and out["conductivity"].median() < 10:
        log.append(
            "The conductivity is below 10 µS/cm, which is almost pure "
            "water. If it is in mS/cm, name the column "
            "'conductivity (mS/cm)'."
        )
    if "ph" in out and (out["ph"] > 14).any():
        raise SurveyError("`ph` must be between 0 and 14.")
