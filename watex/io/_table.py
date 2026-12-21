"""Read a table from a file, whatever software wrote it."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..api.typing import SurveyLike
from ..exceptions import SurveyError
from ..utils.optional import import_optional

_EXCEL = {".xlsx", ".xlsm", ".xls"}


def read_table(
    source: SurveyLike, *, sheet: str | int | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Return the table and a log of what was decided.

    Text files may use a comma, semicolon, tab or spaces between
    columns, and a decimal comma. The first line that is not empty
    holds the column names. A DataFrame is copied.
    """
    log: list[str] = []
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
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
            frame = _read_text(path)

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
        return pd.read_excel(book, sheet_name=sheet)


def _read_text(path: Path) -> pd.DataFrame:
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
    separator = next((s for s in ";\t," if s in rows[0]), None)
    cells = [
        [c.strip().strip('"') for c in row.split(separator)]
        for row in rows
    ]
    header, body = cells[0], cells[1:]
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
    header = [name or f"Unnamed: {i}" for i, name in enumerate(header)]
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
