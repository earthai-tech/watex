"""Read the tables of boreholes, and keep what is wrong in them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..exceptions import SurveyError, ValidationError
from ..interpretation._drillholes import _open, match_names
from ..utils.validation import find_columns

COLLAR = ["easting", "northing", "elevation"]
COLLAR += ["length", "azimuth", "dip"]
READING = ["hole", "depth", "azimuth", "dip"]
# At least this part of a column of numbers can be read as numbers.
_MOSTLY = 0.5
_EMPTY = ("", "nan", "none", "na", "n/a", "<na>", "-")


class Problem(NamedTuple):
    """One thing to look at in a table."""

    hole: str
    table: str
    depth: float
    level: str
    problem: str


def read_collars(
    given: Any,
    columns: Mapping[str, str],
    problems: list[Problem],
    log: list[str],
) -> pd.DataFrame:
    """Return the collars, with the names of WATex."""
    table = _open(given, "collars")
    out = _rename(table, "collars", ["hole"], COLLAR, columns, log)
    out = _name_holes(out, "collars", problems)
    level, found = find_columns(out, [], ["static_level"])
    out = out.rename(columns={c: n for n, c in level.items()})
    log += [f"collars: {text}" for text in found]
    for name in COLLAR:
        if name not in out:
            out[name] = np.nan
    numbers = [*COLLAR, *level]
    out = _read_values(out, "collars", numbers, problems, log)
    others = [c for c in out if c not in ("hole", *COLLAR)]
    return out[["hole", *COLLAR, *others]]


def read_directions(
    given: Any,
    columns: Mapping[str, str],
    problems: list[Problem],
    log: list[str],
) -> pd.DataFrame:
    """Return the directions that were measured down the boreholes."""
    table = _open(given, "directions")
    out = _rename(table, "directions", READING, [], columns, log)
    out = _name_holes(out[READING], "directions", problems)
    out = _read_values(out, "directions", READING[1:], problems, log)
    lost = out[READING[1:]].isna().any(axis=1)
    for row in out[lost].itertuples():
        text = "a depth, an azimuth or a dip is missing"
        problems.append(
            Problem(row.hole, "directions", row.depth, "error", text)
        )
    return _sort(out, "depth")


def read_table(
    given: Any,
    name: str,
    columns: Mapping[str, str],
    problems: list[Problem],
    log: list[str],
) -> pd.DataFrame:
    """Return a table of layers, or of readings at some depths."""
    table = _open(given, name)
    found = match_names(table, ["hole", "from", "to"], columns)
    depths = ["from", "to"]
    if not {"from", "to"} & set(found.values()):
        depths = ["depth"]
    out = _rename(table, name, ["hole", *depths], [], columns, log)
    out = _name_holes(out, name, problems)
    others = [c for c in out if c not in ("hole", *depths)]
    if not others:
        raise SurveyError(
            f"The table {name!r} has depths and nothing else. It "
            "needs a column such as a rock or a grade."
        )
    out = out[["hole", *depths, *others]]
    out = _read_values(out, name, depths, problems, log)
    lost = out[depths].isna().any(axis=1)
    for row in out[lost].itertuples(index=False):
        text = "the depth is missing"
        problems.append(Problem(row[0], name, row[1], "error", text))
    out = _read_values(out, name, others, problems, log)
    return _sort(out, depths[0])


def _sort(table: pd.DataFrame, depth: str) -> pd.DataFrame:
    """Sort the depths, and keep the boreholes in their order."""
    order = np.lexsort((table[depth], pd.factorize(table["hole"])[0]))
    return table.iloc[order].reset_index(drop=True)


def _rename(
    table: pd.DataFrame,
    name: str,
    needed: list[str],
    optional: list[str],
    columns: Mapping[str, str],
    log: list[str],
) -> pd.DataFrame:
    found = match_names(table, [*needed, *optional], columns)
    for one in needed:
        if one not in found.values():
            raise SurveyError(
                f"The table {name!r} needs a column {one!r}. Its "
                f"columns are: {', '.join(map(str, table.columns))}. "
                f"Name it with columns={{'your column': {one!r}}}."
            )
    for yours, ours in found.items():
        if yours != ours:
            log.append(f"{name}: {yours!r} was read as {ours!r}.")
    # Your names of the other columns, such as {"Lito": "rock"}.
    free = {
        yours: ours
        for yours, ours in columns.items()
        if yours in table.columns and yours not in found
    }
    names = {**free, **found}
    out = table.rename(columns=names)
    twice = out.columns[out.columns.duplicated()]
    if len(twice):
        raise SurveyError(
            f"The table {name!r} has two columns {twice[0]!r}. Name "
            "one of them with `columns`."
        )
    return out.reset_index(drop=True)


def _name_holes(
    table: pd.DataFrame, name: str, problems: list[Problem]
) -> pd.DataFrame:
    """Write the names of the boreholes in the same way everywhere."""
    names = table["hole"]
    if pd.api.types.is_float_dtype(names):
        # An empty cell turned the names 1, 2, 3 into 1.0, 2.0, 3.0.
        whole = names.dropna()
        if (whole == whole.round()).all():
            names = names.astype("Int64")
    text = names.astype(object).where(names.notna(), "")
    text = text.astype(str).str.strip()
    empty = text.isin(["", "nan", "None"])
    if empty.any():
        problems.append(
            Problem(
                "",
                name,
                np.nan,
                "error",
                f"{int(empty.sum())} row(s) have no borehole, and "
                "were left out",
            )
        )
    out = table.assign(hole=text)
    return out[~empty].reset_index(drop=True)


def _read_values(
    table: pd.DataFrame,
    name: str,
    columns: list[Any],
    problems: list[Problem],
    log: list[str],
) -> pd.DataFrame:
    """Turn the columns of numbers into numbers.

    A value under the limit of the laboratory, such as ``<0.01``,
    becomes half of it. The limit stays in a column of its own.
    """
    out = table.copy()
    needed = {"from", "to", "depth", "static_level", *COLLAR}
    for column in columns:
        values = table[column]
        if pd.api.types.is_bool_dtype(values):
            continue
        if pd.api.types.is_numeric_dtype(values):
            out[column] = values.astype(float)
            continue
        text = values.astype(object).where(values.notna(), "")
        text = text.astype(str).str.strip()
        empty = text.str.lower().isin(_EMPTY)
        plain = text.str.replace(",", ".", regex=False)
        under = plain.str.startswith("<")
        numbers = pd.to_numeric(
            plain.str.lstrip("< "), errors="coerce"
        )
        read = numbers.notna().sum() / max((~empty).sum(), 1)
        if column not in needed and (empty.all() or read < _MOSTLY):
            out[column] = text.mask(empty, None).astype(object)
            continue
        wrong = numbers.isna() & ~empty
        for i in np.flatnonzero(wrong):
            row = table.iloc[i]
            depth = row.get("from", row.get("depth", np.nan))
            depth = pd.to_numeric(depth, errors="coerce")
            problems.append(
                Problem(
                    row["hole"],
                    name,
                    float(depth),
                    "error",
                    f"{column}: {text.iloc[i]!r} is not a number",
                )
            )
        numbers = numbers.astype(float)
        if under.any():
            out[f"{column}_limit"] = numbers.where(under)
            log.append(
                f"{name}: {int(under.sum())} values of {column!r} "
                "under a limit, such as "
                f"{text[under].iloc[0]!r}, became half of it. The "
                f"limits are in {column + '_limit'!r}."
            )
            numbers = numbers.where(~under, numbers / 2)
        out[column] = numbers
    return out


def check_names(
    columns: Mapping[str, str], tables: Mapping[str, Any]
) -> None:
    """Refuse a name in ``columns`` that no table has."""
    known = {c for table in tables.values() for c in table.columns}
    for yours in columns:
        if yours not in known:
            raise ValidationError(
                f"`columns` names {yours!r}, but no table has it. "
                f"The columns are: {', '.join(map(str, known))}."
            )
