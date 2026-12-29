"""Join and compare the tables of boreholes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike, NDArray
from ..exceptions import ValidationError
from ._check import ROUNDED

_DEPTHS = ("hole", "from", "to", "depth")


def join_tables(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Return one table, cut at the limits of all the layers."""
    layers = {n: t for n, t in tables.items() if "from" in t}
    if not layers:
        raise ValidationError(
            "One of the tables must have layers, with `from` and `to`."
        )
    for name, table in layers.items():
        above = table["to"].groupby(table["hole"]).shift()
        if (table["from"] < above - ROUNDED).any():
            raise ValidationError(
                f"The table {name!r} has tubes inside others, so it "
                "can not be joined."
            )
    names = _name_columns(tables)
    holes = dict.fromkeys(
        hole for table in layers.values() for hole in table["hole"]
    )
    rows = {
        n: t.groupby("hole", sort=False).indices
        for n, t in tables.items()
    }
    out = []
    for hole in holes:
        some = {
            n: tables[n].iloc[found[hole]]
            for n, found in rows.items()
            if hole in found
        }
        out.append(_join_one(hole, some, names))
    joined = pd.concat(out, ignore_index=True)
    numbers = {
        new: float
        for name, columns in names.items()
        for column, new in columns.items()
        if new in joined
        and pd.api.types.is_float_dtype(tables[name][column])
    }
    return joined.astype(numbers)


def _name_columns(
    tables: Mapping[str, pd.DataFrame],
) -> dict[str, dict[str, str]]:
    count: dict[str, int] = {}
    for table in tables.values():
        for column in table.columns:
            count[column] = count.get(column, 0) + 1
    return {
        name: {
            c: c if count[c] == 1 else f"{name}.{c}"
            for c in table.columns
            if c not in _DEPTHS
        }
        for name, table in tables.items()
    }


def _join_one(
    hole: str,
    tables: Mapping[str, pd.DataFrame],
    names: Mapping[str, Mapping[str, str]],
) -> pd.DataFrame:
    layers = [t for t in tables.values() if "from" in t]
    cuts = np.unique(
        np.concatenate([t[["from", "to"]].to_numpy() for t in layers])
    )
    # Two limits this close are one limit that was rounded.
    cuts = cuts[np.diff(cuts, prepend=-np.inf) > ROUNDED]
    start, end = cuts[:-1], cuts[1:]
    middle = (start + end) / 2
    columns = {}
    covered = np.zeros(len(middle), dtype=bool)
    for name in names:
        table = tables.get(name)
        if table is not None and "from" in table:
            row = find_layer(table, middle)
            covered |= row >= 0
        for column, new in names[name].items():
            if table is None:
                columns[new] = np.full(len(middle), None, object)
            elif "from" in table:
                values = table[column].to_numpy()
                found = pd.Series(values).reindex(row)
                columns[new] = found.where(row >= 0).to_numpy()
            elif pd.api.types.is_numeric_dtype(table[column]):
                columns[new] = _average(table, column, start, end)
    # As objects, so that a borehole without a table joins the others.
    out = pd.DataFrame(columns, dtype=object, index=range(len(start)))
    for i, (name, values) in enumerate(
        (("hole", hole), ("from", start), ("to", end))
    ):
        out.insert(i, name, values)
    return out[covered]


def find_layer(table: pd.DataFrame, depth: NDArray) -> NDArray:
    """Return the row of the layer of each depth, or -1."""
    start, end = table["from"].to_numpy(), table["to"].to_numpy()
    row = np.searchsorted(start, depth, side="right") - 1
    inside = (row >= 0) & (depth <= end[np.maximum(row, 0)])
    return np.where(inside, row, -1)


def _average(
    table: pd.DataFrame, column: str, start: NDArray, end: NDArray
) -> NDArray:
    """Return the mean of the readings in each part."""
    good = table[column].notna().to_numpy()
    depth = table["depth"].to_numpy()[good]
    values = table[column].to_numpy(float)[good]
    total = np.append(0, np.cumsum(values))
    first = np.searchsorted(depth, start, side="left")
    last = np.searchsorted(depth, end, side="left")
    count = last - first
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            count > 0, (total[last] - total[first]) / count, np.nan
        )


def summarize(
    joined: pd.DataFrame, column: str, by: str
) -> pd.DataFrame:
    """Return the mean of a column for each word of another."""
    rows = []
    long = joined["to"] - joined["from"]
    values = joined[column].astype(float)
    for word, part in joined.groupby(by, sort=False):
        some, weight = values[part.index], long[part.index]
        good = some.notna()
        mean = low = high = np.nan
        if good.any():
            mean = np.average(some[good], weights=weight[good])
            low, high = some.min(), some.max()
        rows.append(
            (
                *(word, part["hole"].nunique(), weight.sum()),
                *(weight[good].sum(), mean, low, high),
            )
        )
    names = [by, "boreholes", "metres", "measured"]
    names += ["mean", "low", "high"]
    out = pd.DataFrame(rows, columns=names)
    return out.sort_values(
        "metres", ascending=False, ignore_index=True, kind="stable"
    )


def find_first(
    table: pd.DataFrame,
    column: str,
    rocks: Sequence[str],
    least: float,
) -> pd.DataFrame:
    """Return the first depth of some rocks, along each borehole."""
    rows = []
    for hole, part in table.groupby("hole", sort=False):
        bottom = part["to"].max()
        met = part[part[column].isin(rocks)]
        start, end = met["from"].to_numpy(), met["to"].to_numpy()
        top = np.nan
        if len(met):
            # Layers of the same rock that touch are one layer.
            new = np.append(True, start[1:] > end[:-1] + ROUNDED)
            first = np.flatnonzero(new)
            last = np.append(first[1:], len(met)) - 1
            thick = end[last] - start[first]
            good = (thick >= least) | (end[last] >= bottom - ROUNDED)
            if good.any():
                top = start[first][good][0]
        rows.append((hole, top, bottom))
    return pd.DataFrame(rows, columns=["hole", "top", "bottom"])


def put_on_line(
    found: pd.DataFrame, line: ArrayLike, far: float | None
) -> pd.DataFrame:
    """Add the distance along a line, and from it."""
    line = np.asarray(line, dtype=float)
    if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2:
        raise ValidationError(
            "`line` needs two points or more, as (easting, northing)."
        )
    step = np.diff(line, axis=0)
    long = np.hypot(*step.T)
    if not (np.isfinite(long).all() and (long > 0).all()):
        raise ValidationError("Two points of `line` are the same.")
    place = found[["easting", "northing"]].to_numpy()
    away = place[:, None] - line[:-1]
    along = (away * step).sum(axis=2) / long**2
    # Before the start and after the end, the line goes on straight.
    low = np.where(np.arange(len(long)) == 0, -np.inf, 0.0)
    high = np.where(np.arange(len(long)) == len(long) - 1, np.inf, 1.0)
    along = np.clip(along, low, high)
    off = np.linalg.norm(away - along[..., None] * step, axis=2)
    known = np.isfinite(off).all(axis=1)
    out, off, along = found[known].copy(), off[known], along[known]
    best = off.argmin(axis=1)
    rows = np.arange(len(best))
    start = np.append(0, np.cumsum(long))
    out["x"] = start[best] + along[rows, best] * long[best]
    out["distance"] = off[rows, best]
    out["rock_depth"] = out["top"]
    if far is not None:
        out = out[out["distance"] <= far]
    return out.reset_index(drop=True)
