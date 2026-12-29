"""Rich intervals and quality of the core of boreholes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ._check import ROUNDED

# Rock quality designation of Deere: lowest percent of each class.
_CLASSES = (
    (90, "excellent"),
    (75, "good"),
    (50, "fair"),
    (25, "poor"),
    (0, "very poor"),
)
# Fewer pieces than this do not show a correlation.
_FEW = 8


def find_intervals(
    table: pd.DataFrame, column: str, cutoff: float, max_gap: float
) -> pd.DataFrame:
    """Return the parts of the boreholes over a cut-off grade."""
    others = [
        c
        for c in table.columns
        if c not in ("hole", "from", "to", column)
        and pd.api.types.is_float_dtype(table[c])
        and not str(c).endswith("_limit")
    ]
    out = []
    for hole, rows in table.groupby("hole", sort=False):
        rich = rows[rows[column] >= cutoff]
        if rich.empty:
            continue
        start, end = rich["from"].to_numpy(), rich["to"].to_numpy()
        apart = start[1:] - end[:-1] > max_gap + 1e-9
        first = np.flatnonzero(np.append(True, apart))
        last = np.append(first[1:], len(rich)) - 1
        for low, high in zip(start[first], end[last], strict=True):
            inside = rows["from"] >= low - ROUNDED
            inside &= rows["to"] <= high + ROUNDED
            some = rows[inside]
            out.append(
                (hole, low, high, high - low)
                + _mean(some, column, high - low)
                + tuple(_mean(some, c, high - low)[1] for c in others)
            )
    names = ["hole", "from", "to", "metres", "assayed", column]
    return pd.DataFrame(out, columns=[*names, *others])


def _mean(
    rows: pd.DataFrame, column: str, metres: float
) -> tuple[float, float]:
    """Return the part with a value, and the mean over all of it."""
    long = (rows["to"] - rows["from"]).to_numpy()
    values = rows[column].to_numpy(float)
    good = np.isfinite(values)
    if not good.any():
        return 0.0, np.nan
    total = float(long[good] @ values[good])
    return min(long[good].sum() / metres, 1.0), total / metres


def measure_core(joined: pd.DataFrame, least: float) -> pd.DataFrame:
    """Return the quality of the core of each borehole, and of all."""
    joined = joined[joined["recovery"].notna()]
    parts = [
        (hole, rows)
        for hole, rows in joined.groupby("hole", sort=False)
    ]
    out = [_measure(h, r, least) for h, r in [*parts, ("all", joined)]]
    return pd.DataFrame(out)


def _measure(
    hole: str, rows: pd.DataFrame, least: float
) -> dict[str, object]:
    long = rows["to"] - rows["from"]
    poor = rows["recovery"] < least
    out: dict[str, object] = {
        "hole": hole,
        "metres": long.sum(),
        "recovery": _average(rows["recovery"], long),
        "poor": long[poor].sum() / long.sum(),
    }
    if "rqd" in rows:
        rqd = _average(rows["rqd"], long)
        out["rqd"] = rqd
        out["rock"] = name_quality(rqd) or ""
    if "grade" in rows:
        grade = rows["grade"].astype(float)
        out["grade_good"] = _average(grade[~poor], long[~poor])
        out["grade_poor"] = _average(grade[poor], long[poor])
        some = grade.notna()
        out["correlation"] = np.nan
        both = rows.loc[some, ["recovery"]].assign(g=grade[some])
        if len(both) >= _FEW and (both.nunique() > 1).all():
            found = spearmanr(both["recovery"], both["g"])
            out["correlation"] = float(found.statistic)
    return out


def name_quality(rqd: float) -> str | None:
    """Return the class of a rock quality designation."""
    return next((name for low, name in _CLASSES if rqd >= low), None)


def _average(values: pd.Series, long: pd.Series) -> float:
    good = values.notna()
    if not good.any():
        return np.nan
    return float(np.average(values[good], weights=long[good]))
