"""Steps for all the data: what a person changes by hand."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..exceptions import ValidationError
from ._work import KINDS, Option, Work, step

_ALL = tuple(KINDS)
_ROWS = Option("rows", "Rows", (), "rows")
#: Columns that a person can write in, and if they must be above 0.
EDITABLE = {
    "ab2": True,
    "mn2": True,
    "station": False,
    "resistivity": False,
    "resistance": False,
    "phase": False,
    "chargeability": False,
    "error": True,
    "phase_error": True,
    "chargeability_error": True,
}


def check_rows(work: Work, rows: Any) -> np.ndarray:
    """Return row numbers, and refuse one that does not exist."""
    rows = np.atleast_1d(np.asarray(rows, dtype=int))
    wrong = rows[(rows < 0) | (rows >= len(work.table))]
    if not rows.size or wrong.size:
        raise ValidationError(
            f"`rows` must be from 0 to {len(work.table) - 1}, got "
            f"{wrong[0] if wrong.size else 'nothing'}."
        )
    return rows


@step(
    "reject",
    "Reject by hand",
    group="Edit",
    kinds=_ALL,
    options=(_ROWS,),
    hidden=True,
)
def reject(work: Work, *, rows: Any) -> str:
    """Do not use some measurements. They stay in the table."""
    count = work.reject(check_rows(work, rows))
    return f"{count} measurement(s) rejected by hand."


@step(
    "restore",
    "Take back by hand",
    group="Edit",
    kinds=_ALL,
    options=(_ROWS,),
    hidden=True,
)
def restore(work: Work, *, rows: Any) -> str:
    """Use some rejected measurements again."""
    use, rows = work.use.copy(), check_rows(work, rows)
    count = int((~use[rows]).sum())
    use[rows] = True
    work.table["use"] = use
    return f"{count} measurement(s) taken back."


@step(
    "delete",
    "Delete by hand",
    group="Edit",
    kinds=("sounding", "profile"),
    options=(_ROWS,),
    hidden=True,
)
def delete(work: Work, *, rows: Any) -> str:
    """Take some rows out of the table."""
    rows = np.unique(check_rows(work, rows))
    work.table = work.table.drop(index=rows)
    return f"{len(rows)} row(s) deleted."


@step(
    "write",
    "Write a value",
    group="Edit",
    kinds=("sounding", "profile", "line"),
    options=(
        _ROWS,
        Option("column", "Column", "resistivity", "text"),
        Option("value", "Value", 0.0),
    ),
    hidden=True,
)
def write(work: Work, *, rows: Any, column: str, value: float) -> str:
    """Write another value in some rows of a column."""
    rows = check_rows(work, rows)
    if column not in work.table or column not in EDITABLE:
        known = [c for c in work.table if c in EDITABLE]
        raise ValidationError(
            f"`column` must be one of {known}, got {column!r}."
        )
    above = EDITABLE[column] or not work.is_line
    if above and column != "station" and not value > 0:
        raise ValidationError(f"{column} must be more than 0.")
    work.table[column] = work.table[column].astype(float)
    old = work.table.loc[rows[0], column]
    work.table.loc[rows, column] = float(value)
    where = f"row {rows[0] + 1}"
    if len(rows) > 1:
        return f"{column} of {len(rows)} rows is now {value:g}."
    return f"{column} of {where}: {old:g} is now {value:g}."


@step(
    "limits",
    "Limits of a value",
    group="Reject",
    kinds=_ALL,
    options=(
        Option(
            "column",
            "Value",
            "resistivity",
            "choice",
            choices={
                "resistivity": "Apparent resistivity (ohm.m)",
                "resistance": "Resistance (ohm)",
                "phase": "Phase (mrad)",
                "chargeability": "Chargeability (mV/V)",
                "error": "Error (part of the value)",
                "phase_error": "Error of the phase (mrad)",
                "chargeability_error": (
                    "Error of the chargeability (mV/V)"
                ),
            },
        ),
        Option("low", "Least", None, empty="no limit"),
        Option("high", "Most", None, empty="no limit"),
    ),
)
def limits(
    work: Work, *, column: str, low: float | None, high: float | None
) -> str:
    """Reject what is under or over the limits that you know."""
    if column not in work.table:
        raise ValidationError(f"These data have no {column}.")
    if low is None and high is None:
        raise ValidationError("Give at least one limit.")
    values = work.table[column].to_numpy(dtype=float)
    out = np.zeros(len(values), dtype=bool)
    if low is not None:
        out |= values < low
    if high is not None:
        out |= values > high
    return f"{work.reject(out)} value(s) outside of the limits."
