"""Geotechnical coring: the runs of core, and the sound rock."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ._check import ROUNDED
from ._core import name_quality
from ._tables import join_tables

# Strength of the intact rock (MPa): lowest of each class of the ISRM.
_STRENGTHS = (
    (250.0, "extremely strong"),
    (100.0, "very strong"),
    (50.0, "strong"),
    (25.0, "medium strong"),
    (5.0, "weak"),
    (1.0, "very weak"),
    (0.0, "extremely weak"),
)


def describe_runs(
    runs: pd.DataFrame, metres: bool, strength: NDArray | None
) -> pd.DataFrame:
    """Return the quality of each run of core."""
    out = runs[["hole", "from", "to"]].copy()
    long = (out["to"] - out["from"]).to_numpy()
    out["length"] = long
    for name in ("recovery", "solid", "rqd"):
        if name in runs:
            part = runs[name].astype(float)
            out[name] = part / long * 100 if metres else part
    if "rqd" in out:
        out["rqd_class"] = [name_quality(v) for v in out["rqd"]]
    if "fractures" in runs:
        out["fractures_per_m"] = runs["fractures"].astype(float) / long
    if strength is not None:
        out["strength"] = strength
        out["strength_class"] = [_name_strength(v) for v in strength]
    for name in runs.columns.difference([*out, "fractures"], False):
        out[name] = runs[name]
    return out.reset_index(drop=True)


def _name_strength(value: float) -> str | None:
    return next((n for low, n in _STRENGTHS if value >= low), None)


def put_on_runs(
    runs: pd.DataFrame, table: pd.DataFrame, column: str
) -> NDArray:
    """Return the mean of a column along each run."""
    some = table[table[column].notna()]
    if "depth" in some:
        low = high = some["depth"].to_numpy(float)
    else:
        low, high = some["from"].to_numpy(), some["to"].to_numpy()
    values = some[column].to_numpy(float)
    rows = some.groupby("hole").indices
    out = np.full(len(runs), np.nan)
    places = runs[["hole", "from", "to"]].itertuples(index=False)
    for i, (hole, start, end) in enumerate(places):
        if hole not in rows:
            continue
        at = rows[hole]
        if "depth" in some:
            weight = (low[at] >= start) & (low[at] < end)
        else:
            shared = np.minimum(high[at], end)
            shared = shared - np.maximum(low[at], start)
            weight = np.maximum(shared, 0)
        if weight.sum() > 0:
            out[i] = np.average(values[at], weights=weight)
    return out


def find_sound(
    tables: Mapping[str, pd.DataFrame],
    tests: Sequence[tuple[str, str, float, bool]],
    keep_missing: bool,
    max_gap: float,
    min_length: float,
) -> pd.DataFrame:
    """Return where the sound rock begins along each borehole."""
    # Short names, because two tables can have the same column.
    parts: dict[str, pd.DataFrame] = {}
    for i, (name, column, _, _) in enumerate(tests):
        table = tables[name]
        depths = ["from", "to"] if "from" in table else ["depth"]
        part = parts.setdefault(name, table[["hole", *depths]].copy())
        part[f"test{i}"] = table[column].astype(float)
    joined = join_tables(parts)
    sound = np.ones(len(joined), dtype=bool)
    for i, (_, _, limit, lowest) in enumerate(tests):
        values = joined[f"test{i}"].to_numpy(float)
        good = values >= limit if lowest else values <= limit
        if keep_missing:
            good |= np.isnan(values)
        sound &= good
    rows = []
    for hole, at in joined.groupby("hole", sort=False).indices.items():
        start = joined["from"].to_numpy()[at]
        end = joined["to"].to_numpy()[at]
        rows.append(
            (
                hole,
                *_follow(start, end, sound[at], max_gap, min_length),
            )
        )
    names = ["hole", "top", "bottom", "sound", "waste"]
    return pd.DataFrame(rows, columns=names)


def _follow(
    start: NDArray,
    end: NDArray,
    sound: NDArray,
    max_gap: float,
    min_length: float,
) -> tuple[float, float, float, float]:
    """Return the top and bottom, the sound metres and the waste."""
    bottom = end.max()
    low, high = start[sound], end[sound]
    if len(low):
        apart = low[1:] - high[:-1] > max_gap + ROUNDED
        first = np.flatnonzero(np.append(True, apart))
        last = np.append(first[1:], len(low)) - 1
        thick = high[last] - low[first]
        good = thick >= min_length - ROUNDED
        good |= high[last] >= bottom - ROUNDED
        if good.any():
            top = low[first][good][0]
            under = low >= top
            metres = (high - low)[under].sum()
            waste = 1 - metres / (bottom - top)
            return top, bottom, metres, max(waste, 0.0)
    return np.nan, bottom, 0.0, np.nan
