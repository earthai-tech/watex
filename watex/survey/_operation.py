"""What the instrument says about each measurement."""

from __future__ import annotations

import pandas as pd

#: Names of the columns, and their units.
OPERATION = {
    "current": "mA",
    "voltage": "mV",
    "sp": "mV",
    "deviation": "%",
    "stack": "",
    "contact": "kohm",
    "date": "",
}


def find_operation(table: pd.DataFrame) -> pd.DataFrame:
    """Return the columns of ``OPERATION`` that the table has.

    They do not change a result, they only tell the quality of the
    data. So a wrong cell is empty, and is never an error.
    """
    out = pd.DataFrame(index=table.index)
    for name in OPERATION:
        if name not in table:
            continue
        if name == "date":
            values = pd.to_datetime(table[name], errors="coerce")
        else:
            values = pd.to_numeric(table[name], errors="coerce")
            values = values.astype(float)
        if values.notna().any():
            out[name] = values
    return out
