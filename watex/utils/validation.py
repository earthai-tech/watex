"""Checks on field data and parameters.

Generic array checks come from scikit-learn. This module adds what is specific
to surveys. Each message says how to fix the problem.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Collection, Hashable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike, NDArray
from ..exceptions import SurveyError, ValidationError

__all__ = ["check_option", "check_series", "match_columns"]

# WATex name: other spellings found in field files, already normalized.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "station": ("stations", "pk", "sta", "position", "pos"),
    "resistivity": (
        "rho",
        "rhoa",
        "res",
        "appres",
        "appresistivity",
        "apparentresistivity",
    ),
    "ab2": ("ab", "ab/2"),
    "mn2": ("mn", "mn/2"),
    "easting": ("east", "x", "utmx"),
    "northing": ("north", "y", "utmy"),
    "longitude": ("lon", "long"),
    "latitude": ("lat",),
}


def check_option(value: Any, options: Collection[Any], name: str) -> Any:
    """Return ``value`` if it is one of ``options``."""
    if isinstance(value, Hashable) and value in options:
        return value
    close = difflib.get_close_matches(str(value), map(str, options), n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    raise ValidationError(
        f"`{name}` must be one of {', '.join(map(repr, options))}, got {value!r}.{hint}"
    )


def check_series(
    values: ArrayLike,
    name: str,
    *,
    min_size: int = 1,
    positive: bool = False,
    increasing: bool = False,
) -> NDArray[np.float64]:
    """Return a new one-dimensional array of finite numbers.

    Parameters
    ----------
    values : array-like
        The input is never modified.
    name : str
        Name shown in error messages.
    min_size : int, default=1
        Smallest number of values accepted.
    positive : bool, default=False
        Require values greater than zero.
    increasing : bool, default=False
        Require each value to be greater than the previous one.
    """
    try:
        out = np.array(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise SurveyError(f"`{name}` must contain numbers only. {error}") from error
    if out.ndim != 1:
        raise SurveyError(f"`{name}` must have one dimension, got {out.ndim}.")
    if out.size < min_size:
        raise SurveyError(f"`{name}` needs at least {min_size} values, got {out.size}.")
    _reject(~np.isfinite(out), out, name, "missing or infinite")
    if positive:
        _reject(out <= 0, out, name, "zero or negative")
    if increasing:
        _reject(np.diff(out, prepend=-np.inf) <= 0, out, name, "not increasing")
    return out


def _reject(bad: NDArray, values: NDArray, name: str, problem: str) -> None:
    where = np.flatnonzero(bad)
    if where.size:
        i = where[0]
        raise SurveyError(
            f"`{name}` has {where.size} value(s) that are {problem}. "
            f"The first one is {values[i]:g}, at row {i + 1}."
        )


def _normalized(name: Any) -> str:
    text = re.sub(r"\(.*?\)|\[.*?\]", "", str(name)).lower()
    return re.sub(r"[\s_.\-\ufeff]", "", text)


def match_columns(
    frame: pd.DataFrame,
    required: Sequence[str],
    optional: Sequence[str] = (),
    *,
    columns: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Select the columns WATex needs and give them their WATex names.

    Parameters
    ----------
    frame : DataFrame
        Field data. It is not modified.
    required, optional : sequence of str
        WATex names to look for.
    columns : mapping, optional
        ``{your name: WATex name}``. It takes priority over detection.

    Returns
    -------
    selected : DataFrame
        A copy with the columns found.
    log : list of str
        One sentence for each column that was renamed automatically.
    """
    wanted = [*required, *optional]
    available = ", ".join(map(str, frame.columns)) or "none"
    found: dict[str, Any] = {}
    log: list[str] = []

    for given, name in (columns or {}).items():
        check_option(name, wanted, "columns")
        if given not in frame.columns:
            raise SurveyError(f"Column {given!r} not found. Columns are: {available}.")
        if name in found:
            raise SurveyError(f"Two columns are given for {name!r}.")
        found[name] = given

    used = set(found.values())
    for name in wanted:
        if name in found:
            continue
        if name in frame.columns:
            found[name] = name
            continue
        spellings = {_normalized(name), *COLUMN_ALIASES.get(name, ())}
        matches = [
            c for c in frame.columns if c not in used and _normalized(c) in spellings
        ]
        if len(matches) > 1:
            raise SurveyError(
                f"Several columns could be {name!r}: "
                f"{', '.join(map(str, matches))}. "
                f"Choose one with columns={{{matches[0]!r}: {name!r}}}."
            )
        if matches:
            found[name] = matches[0]
            log.append(f"Column {matches[0]!r} was read as {name!r}.")
        elif name in required:
            raise SurveyError(
                f"Column {name!r} not found. Columns are: {available}. "
                f"Name it with columns={{'your column': {name!r}}}."
            )

    selected = pd.DataFrame({n: frame[found[n]] for n in wanted if n in found})
    return selected.copy(), log
