"""What the instrument says about each measurement."""

from __future__ import annotations

import re

import pandas as pd

#: Names of the columns, and their units.
OPERATION = {
    "current": "mA",
    "voltage": "mV",
    "sp": "mV",
    "deviation": "%",
    "ip_deviation": "mV/V",
    "stack": "",
    "contact": "kohm",
    "date": "",
}
#: A window of the decay after the current stops: start and end (ms).
_WINDOW = re.compile(r"decay_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)")


def name_window(start: float, end: float) -> str:
    """Return the column of the chargeability of a window (ms)."""
    return f"decay_{start:g}_{end:g}"


def find_windows(table: pd.DataFrame) -> pd.DataFrame:
    """Return the windows of the decay, from the first to the last.

    One row for each column such as ``decay_60_100``, with its
    ``start`` and ``end`` (ms).
    """
    found = {}
    for name in table:
        match = _WINDOW.fullmatch(str(name))
        if match:
            start, end = map(float, match.groups())
            if start < end:
                found[name] = start, end
    out = pd.DataFrame.from_dict(
        found, orient="index", columns=["start", "end"], dtype=float
    )
    return out.sort_values(["start", "end"])


def find_operation(table: pd.DataFrame) -> pd.DataFrame:
    """Return the columns of ``OPERATION`` that the table has, and
    the windows of the decay.

    They do not change a result, they only tell the quality of the
    data. So a wrong cell is empty, and is never an error.
    """
    out = pd.DataFrame(index=table.index)
    for name in [*OPERATION, *find_windows(table).index]:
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
