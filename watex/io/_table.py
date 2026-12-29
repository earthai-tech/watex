"""Read a table from a file, whatever software wrote it."""

from __future__ import annotations

import csv
import re
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from ..api.typing import SurveyLike
from ..exceptions import SurveyError, WatexWarning
from ..utils.optional import import_optional
from . import _geosoft, _syscal, _waypoints
from ._winsev import read_winsev

_EXCEL = {".xlsx", ".xlsm", ".xls"}


def read_table(
    source: SurveyLike,
    *,
    sheet: str | int | None = None,
    wanted: str | None = None,
    line: str | float | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Return the table and a log of what was decided.

    ``wanted`` is ``"sounding"``, ``"profile"``, ``"map"`` or
    ``"line"``. The files of a Syscal have the places of the
    electrodes, and it says which columns to make from them. ``line``
    is the one to take there, if there are several sections.

    Text files may use a comma, semicolon, tab or spaces between
    columns, and a decimal comma. A title above the column names is
    skipped, and names written on two or three lines are joined. A
    DataFrame is copied.
    """
    log: list[str] = []
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
        if wanted is not None and _syscal.is_syscal(frame):
            log += frame.attrs["log"]
            frame = _syscal.arrange(frame, wanted, log, line)
    else:
        try:
            path = Path(source)
        except TypeError:
            raise SurveyError(
                "Give a file path or a DataFrame, "
                f"not an object of type {type(source).__name__}."
            ) from None
        if path.suffix.lower() in _EXCEL:
            frame = _read_excel(path, sheet, log)
        elif sheet is not None:
            raise SurveyError(
                f"`sheet` is for Excel files. {path.name!r} is not "
                "one."
            )
        else:
            frame = _read_instrument(path, wanted, log, line)
            if frame is None:
                frame = _read_text(path, log)

    unnamed = [c for c in frame if str(c).startswith("Unnamed:")]
    frame = frame.drop(
        columns=[c for c in unnamed if frame[c].isna().all()]
    )
    empty = frame.isna().all(axis=1)
    if empty.any():
        log.append(f"{empty.sum()} empty row(s) were removed.")
        frame = frame[~empty]
    if frame.empty:
        raise SurveyError("The table has no data rows.")
    return frame.reset_index(drop=True), log


def _read_instrument(
    path: Path,
    wanted: str | None,
    log: list[str],
    line: str | float | None = None,
) -> pd.DataFrame | None:
    """Read a file without usual columns. None for a usual table."""
    if path.suffix.lower() == ".ws3":
        return read_winsev(path, log)
    table = _geosoft.load(path)
    if table is not None:
        log += table.attrs["log"]
        return table
    points = _waypoints.load(path)
    if points is not None:
        log += points.attrs["log"]
        return points
    frame = _syscal.load(path)
    if frame is None:
        return None
    log.append("This is a file of a Syscal resistivity meter.")
    log += frame.attrs["log"]
    if wanted == "line":
        # What follows is about this line, not the others.
        frame = _syscal.choose_line(frame, line, log)
    for text in _syscal.find_doubts(frame):
        log.append(text)
        warnings.warn(text, WatexWarning, stacklevel=5)
    if wanted is None:
        return frame
    return _syscal.arrange(frame, wanted, log, line)


def _read_excel(
    path: Path, sheet: str | int | None, log: list[str]
) -> pd.DataFrame:
    if path.suffix.lower() == ".xls":
        import_optional(
            "xlrd", purpose="Reading an old Excel file (.xls)"
        )
    with pd.ExcelFile(path) as book:
        names = book.sheet_names
        if sheet is None:
            sheet = 0
            if len(names) > 1:
                log.append(
                    f"Sheet {names[0]!r} was read. The file also "
                    f"has: {', '.join(map(repr, names[1:]))}. Choose "
                    "with `sheet`."
                )
        elif sheet not in names and sheet not in range(len(names)):
            raise SurveyError(
                f"Sheet {sheet!r} not found. Sheets are: "
                f"{', '.join(map(repr, names))}."
            )
        top = pd.read_excel(
            book, sheet_name=sheet, header=None, nrows=12, dtype=object
        )
        rows = top.astype(object).where(top.notna(), "")
        first, last, names = _find_names(rows.to_numpy().tolist())
        if (first, last) == (0, 1):
            return pd.read_excel(book, sheet_name=sheet)
        _tell(first, last, log)
        frame = pd.read_excel(
            book, sheet_name=sheet, header=None, skiprows=last
        )
        # Empty columns at the right have no name in the first lines.
        names += [""] * (frame.shape[1] - len(names))
        frame.columns = _complete(names[: frame.shape[1]])
        return frame


# The units have their own line in some tables.
_UNIT = re.compile(r"|\(.*\)|\[.*\]")


def _find_names(
    rows: list[list[Any]], spaces: bool = False
) -> tuple[int, int, list[str]]:
    """Find the lines of the names: the first, the end, the names.

    In a table of a report, a title can stand above the names, and
    "Depth" can stand above "Total" and "Weathered". The lowest name
    of each column is the most precise one.
    """

    def filled(row: list[Any]) -> int:
        return sum(str(c).strip() != "" for c in row)

    def is_text(row: list[Any]) -> bool:
        return not any(_is_number(str(c).strip()) for c in row)

    first = 0
    while (
        first + 2 < len(rows)
        and is_text(rows[first])
        and is_text(rows[first + 1])
        and filled(rows[first]) < filled(rows[first + 1])
        and (spaces or filled(rows[first]) == 1)
    ):
        first += 1
    names = [str(c).strip() for c in rows[first]]
    last = first + 1
    while last < min(len(rows) - 1, first + 4) and is_text(rows[last]):
        below = [str(c).strip() for c in rows[last]]
        below += [""] * (len(names) - len(below))
        new = [
            j for j, name in enumerate(names) if not name and below[j]
        ]
        if not new:
            break
        names = [b or n for n, b in zip(names, below, strict=False)]
        last += 1
    if last < len(rows) - 1:
        units = [str(c).strip() for c in rows[last]]
        if any(units) and all(_UNIT.fullmatch(u) for u in units):
            units += [""] * (len(names) - len(units))
            names = [
                f"{n} {u}".strip()
                for n, u in zip(names, units, strict=False)
            ]
            last += 1
    return first, last, names


def _tell(first: int, last: int, log: list[str]) -> None:
    if first:
        log.append(
            f"{first} line(s) above the column names were skipped."
        )
    if last - first > 1:
        log.append(
            f"The column names were read from {last - first} lines."
        )


def _complete(names: list[str]) -> list[str]:
    """Name the empty columns, and number the repeated names."""
    out: list[str] = []
    for i, name in enumerate(names):
        name = name or f"Unnamed: {i}"
        n = names[:i].count(name)
        out.append(f"{name}.{n}" if n else name)
    return out


def _find_separator(rows: list[str]) -> str | None:
    found = next((s for s in ";\t," if s in rows[0]), None)
    if found is not None:
        return found
    # The first line can be a title.
    for row in rows[1:4]:
        if not re.search(r"[^\W\d_]{2}", row):
            break
        found = next((s for s in ";\t," if s in row), None)
        if found is not None:
            return found
    return None


def _read_text(path: Path, log: list[str]) -> pd.DataFrame:
    raw = path.read_bytes()
    encoding = (
        "utf-16"
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff")
        else "utf-8-sig"
    )
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")

    rows = [line.strip(" \r") for line in text.split("\n")]
    rows = [row for row in rows if row.strip()]
    if not rows:
        raise SurveyError(f"{path.name!r} is empty.")
    separator = _find_separator(rows)
    if separator is None:
        cells = [[c.strip('"') for c in row.split()] for row in rows]
    else:
        # A comma inside quotes does not separate two columns.
        cells = [
            [c.strip() for c in row]
            for row in csv.reader(
                rows, delimiter=separator, skipinitialspace=True
            )
        ]
    first, last, header = _find_names(cells[:12], separator is None)
    _tell(first, last, log)
    body = cells[last:]
    if all(_is_number(name) for name in header if name):
        raise SurveyError(
            f"{path.name!r} has no column names. "
            "Add a first line such as: station,resistivity"
        )
    width = len(header)
    for number, row in enumerate(body, start=1):
        if len(row) > width and any(row[width:]):
            raise SurveyError(
                f"Data row {number} of {path.name!r} has {len(row)} "
                f"values for {width} columns."
            )
    header = _complete(header)
    body = [(row + [""] * width)[:width] for row in body]
    frame = pd.DataFrame(body, columns=header, dtype=object)
    return frame.apply(_to_numbers)


def _is_number(cell: str) -> bool:
    return bool(
        re.fullmatch(
            r"[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?", cell
        )
    )


def _to_numbers(column: pd.Series) -> pd.Series:
    """Convert a text column if all its cells are numbers or empty."""
    if not all(
        _is_number(c) for c in column if c and c.lower() != "nan"
    ):
        return column.where(column != "")
    return pd.Series(
        [
            float(c.replace(",", "."))
            if c and c.lower() != "nan"
            else float("nan")
            for c in column
        ],
        index=column.index,
        dtype=float,
    )
