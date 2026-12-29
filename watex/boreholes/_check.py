"""Find what is wrong in the tables of boreholes."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..utils.validation import normalize_name
from ._read import Problem

# Two layers that overlap by less than this are only rounded (m).
ROUNDED = 0.011
# A log can end a little under the length that was written (m).
OVER = 0.5
# A borehole that turns more than this in 30 m is unusual (degrees).
_BEND = 10.0
# Under this angle, two close readings say nothing (degrees).
_LEAST_BEND = 5.0
# Values that programs write when there is no measurement.
_CODES = (-999, -9999, -999.25, -99999)
# A place this many times farther from the others is unusual.
_FAR = 20.0


def find_problems(
    collars: pd.DataFrame,
    tables: Mapping[str, pd.DataFrame],
    directions: pd.DataFrame | None,
    given: bool,
) -> list[Problem]:
    """Return the problems of all the tables."""
    out: list[Problem] = []
    if given:
        _check_collars(collars, out)
    first = collars.drop_duplicates("hole").set_index("hole")
    if directions is not None:
        _check_directions(first, directions, out)
    measured = set()
    if directions is not None:
        measured = set(directions["hole"])
    leaning = first["dip"].abs().lt(89.5) & first["azimuth"].isna()
    for hole in first.index[leaning]:
        if hole not in measured:
            text = "it is inclined, and has no azimuth"
            out.append(_say(hole, "collars", "error", text))
    for name, table in tables.items():
        _check_holes(first, table, name, out)
        if "from" in table:
            _check_layers(first, table, name, out)
            _check_core(table, name, out)
        else:
            _check_readings(first, table, name, out)
        _check_codes(table, name, out)
        _check_words(table, name, out)
    return out


def _say(
    hole: str,
    table: str,
    level: str,
    problem: str,
    depth: float = np.nan,
) -> Problem:
    return Problem(hole, table, float(depth), level, problem)


def _check_collars(collars: pd.DataFrame, out: list) -> None:
    twice = collars["hole"].duplicated()
    for hole in collars["hole"][twice].unique():
        text = "it has several collars"
        out.append(_say(hole, "collars", "error", text))
    for hole in collars["hole"][collars["length"] <= 0]:
        text = "its length is not above 0"
        out.append(_say(hole, "collars", "error", text))
    for hole in collars["hole"][collars["dip"].abs() > 90]:
        text = "its dip is more than 90 degrees"
        out.append(_say(hole, "collars", "error", text))
    place = collars[["easting", "northing"]]
    some = place.notna().any(axis=1)
    lost = place.isna().any(axis=1) & some.any()
    for hole in collars["hole"][lost]:
        text = "it has no coordinates, and the others have"
        out.append(_say(hole, "collars", "warning", text))
    known = collars[~lost & some].drop_duplicates("hole")
    place = known[["easting", "northing"]]
    # Two boreholes can start at one place in two directions.
    ways = known[["easting", "northing", "azimuth", "dip"]]
    for hole in known["hole"][ways.duplicated()]:
        text = "another borehole has the same place and direction"
        out.append(_say(hole, "collars", "warning", text))
    if len(place) > 3:
        away = np.hypot(*(place - place.median()).to_numpy().T)
        usual = np.median(away)
        far = (away > _FAR * usual) & (usual > 0)
        for hole in known["hole"][far]:
            text = "it is very far from the others"
            out.append(_say(hole, "collars", "warning", text))


def _check_holes(
    first: pd.DataFrame, table: pd.DataFrame, name: str, out: list
) -> None:
    held = set(table["hole"])
    for hole in dict.fromkeys(table["hole"]):
        if hole not in first.index:
            text = "it is not in the collars"
            out.append(_say(hole, name, "error", text))
    for hole in first.index:
        if hole not in held:
            text = "it has no row in this table"
            out.append(_say(hole, name, "note", text))


def _check_layers(
    first: pd.DataFrame, table: pd.DataFrame, name: str, out: list
) -> None:
    start, end = table["from"], table["to"]
    # A narrow tube can be inside a wide one.
    key = [table["hole"]]
    if "diameter" in table:
        key.append(table["diameter"].astype(str))
    # The deepest end above each layer, not only that of the last one.
    above = end.groupby(key).cummax().groupby(key).shift()
    length = table["hole"].map(first["length"])
    tests = (
        (start < 0, "error", "a depth is under 0"),
        (end <= start, "error", "it ends at its start or above it"),
        (start < above - ROUNDED, "error", "it overlaps another one"),
        (end > length + OVER, "warning", "it is under the end"),
        (start > above + ROUNDED, "note", "nothing just above it"),
    )
    for wrong, level, text in tests:
        rows = table[wrong]
        for hole, depth in zip(
            rows["hole"], rows["from"], strict=True
        ):
            out.append(_say(hole, name, level, text, depth))


def _check_core(table: pd.DataFrame, name: str, out: list) -> None:
    """Compare the recovery with the RQD, which is a part of it."""
    found = {}
    for column in table.select_dtypes("number"):
        short = normalize_name(str(column))
        if short.startswith(("recovery", "tcr")):
            found.setdefault("recovery", table[column])
        elif short.startswith("rqd"):
            found.setdefault("rqd", table[column])
    if len(found) < 2:
        return
    # Drillers round each length to the centimetre.
    wrong = found["rqd"] > found["recovery"] * 1.01 + ROUNDED
    for row in table[wrong].index:
        hole, depth = table.loc[row, ["hole", "from"]]
        text = "the RQD is more than the core recovery"
        out.append(_say(hole, name, "warning", text, depth))


def _check_readings(
    first: pd.DataFrame, table: pd.DataFrame, name: str, out: list
) -> None:
    depth = table["depth"]
    length = table["hole"].map(first["length"])
    tests = (
        (depth < 0, "error", "a depth is under 0"),
        (depth > length + OVER, "warning", "it is under the end"),
        (
            table.duplicated(["hole", "depth"]) & depth.notna(),
            "warning",
            "two readings at the same depth",
        ),
    )
    for wrong, level, text in tests:
        rows = table[wrong]
        for hole, at in zip(rows["hole"], rows["depth"], strict=True):
            out.append(_say(hole, name, level, text, at))


def _check_codes(table: pd.DataFrame, name: str, out: list) -> None:
    top = "from" if "from" in table else "depth"
    for column in table.columns.drop(["hole", top]):
        if not pd.api.types.is_float_dtype(table[column]):
            continue
        for row in table[table[column].isin(_CODES)].index:
            hole, depth = table.loc[row, ["hole", top]]
            text = (
                f"{column}: {table.loc[row, column]:g} often means "
                "no measurement"
            )
            out.append(_say(hole, name, "warning", text, depth))


def _check_words(table: pd.DataFrame, name: str, out: list) -> None:
    """Find a word that is written in two ways."""
    for column in table.columns.drop("hole"):
        if pd.api.types.is_numeric_dtype(table[column]):
            continue
        ways: dict[str, str] = {}
        for word in table[column].dropna().unique():
            first = ways.setdefault(normalize_name(word), word)
            if first != word:
                text = (
                    f"{column}: {word!r} and {first!r} count as two "
                    "names. Join them with rename()"
                )
                hole = table["hole"][table[column] == word].iloc[0]
                out.append(_say(hole, name, "warning", text))


def _check_directions(
    first: pd.DataFrame, table: pd.DataFrame, out: list
) -> None:
    name = "directions"
    for hole in dict.fromkeys(table["hole"]):
        if hole not in first.index:
            text = "it is not in the collars"
            out.append(_say(hole, name, "error", text))
    dip = table["dip"]
    for hole, depth in zip(
        table["hole"][dip.abs() > 90],
        table["depth"][dip.abs() > 90],
        strict=True,
    ):
        text = "the dip is more than 90 degrees"
        out.append(_say(hole, name, "error", text, depth))
    for hole, rows in table.groupby("hole", sort=False)["dip"]:
        if (rows < 0).any() and (rows > 0).any():
            text = "some dips are above 0 and others under 0"
            out.append(_say(hole, name, "error", text))
    twice = table.duplicated(["hole", "depth"])
    for row in table[twice].itertuples():
        text = "two directions at the same depth"
        out.append(_say(row.hole, name, "error", text, row.depth))
    side, fall = np.radians(table["azimuth"]), np.radians(dip)
    way = pd.DataFrame(
        {
            "east": np.cos(fall) * np.sin(side),
            "north": np.cos(fall) * np.cos(side),
            "down": np.sin(fall),
        }
    )
    before = way.groupby(table["hole"]).shift()
    same = (way * before).sum(axis=1, min_count=3).clip(-1, 1)
    angle = np.degrees(np.arccos(same))
    step = table["depth"].groupby(table["hole"]).diff()
    bent = (angle > _LEAST_BEND) & (angle * 30 > _BEND * step)
    for row in table[bent & (step > 0)].itertuples():
        text = f"it turns {angle[row.Index]:.0f} degrees since the "
        text += f"reading {step[row.Index]:g} m above"
        out.append(_say(row.hole, name, "warning", text, row.depth))
