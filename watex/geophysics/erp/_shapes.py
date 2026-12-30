"""Shapes of the anomalies of several lines, and what continues."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...api.typing import NDArray

#: What each shape can be, and the letters that say it.
FAMILIES = {
    "narrow low": ("V", "W"),
    "wide low": ("U", "H"),
    "contact": ("C", "K"),
    "broken high": ("M",),
}
#: A low that the end of its line cuts: its shape is not known.
OPEN = "end of line"
_FAMILY = {s: name for name, all_ in FAMILIES.items() for s in all_}
# Stations that a contact needs on its low side.
_LOW_SIDE = 3
# How far the resistivity falls to make an anomaly, as in `interpret`.
_DROP = 0.2
# And how many times the noise between two stations.
_ABOVE = 4


def read_shapes(
    lines: list[tuple[float, NDArray, NDArray]],
    *,
    reach: float,
    min_lines: int,
    n_random: int,
    random: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return every anomaly of the lines, and those that continue.

    Each line is its name, its stations and its resistivities.
    """
    from ._profiling import ResistivityProfiling
    from ._reading import find_anomalies

    if not lines:
        names = ["line", "place", "family", "group"]
        anomalies = pd.DataFrame(columns=names)
        return anomalies, _describe(anomalies, {})
    model = ResistivityProfiling()
    tables = []
    for name, station, values in lines:
        found = find_anomalies(
            model, station, values, len(values), _find_drop(values)
        )
        found["place"] = [
            find_step(station, values, row.station, row.start, row.end)
            if row.shape in FAMILIES["contact"]
            else row.station
            for row in found.itertuples()
        ]
        found.insert(0, "line", name)
        family = found["shape"].map(_FAMILY)
        side = np.where(
            found["place"] < found["station"],
            station[-1] - found["place"],
            found["place"] - station[0],
        )
        short = side < _LOW_SIDE * np.median(np.diff(station))
        cut = (family == "contact") & short
        found["family"] = family.mask(cut, OPEN)
        tables.append(found)
    # An empty table can change the types of the others.
    filled = [t for t in tables if len(t)] or tables[:1]
    anomalies = pd.concat(filled, ignore_index=True)
    anomalies = anomalies.drop(columns="free")
    kind = anomalies["family"].replace(
        {"narrow low": "low", "wide low": "low"}
    )
    kind = kind.to_numpy(object)
    place = anomalies["place"].to_numpy(float)
    names = [name for name, *_ in lines]
    step = float(
        np.median([np.median(np.diff(s)) for _, s, _ in lines])
    )
    where = [
        np.flatnonzero(anomalies["line"] == name) for name in names
    ]
    parent = _join(kind, place, names, where, reach, step)
    size = np.bincount(parent, minlength=len(parent))
    groups = np.flatnonzero(size >= min_lines)
    groups = groups[np.argsort(-size[groups], kind="stable")]
    rank = np.full(len(parent), -1)
    rank[groups] = np.arange(len(groups))
    anomalies["group"] = rank[parent]

    # Each line slides along itself, so nothing continues.
    longest: dict[str, list[int]] = {k: [] for k in set(kind)}
    for _ in range(n_random if len(groups) else 0):
        moved = place.copy()
        for rows, (_, station, _) in zip(where, lines, strict=True):
            length = np.ptp(station)
            slide = random.uniform(0, length)
            moved[rows] = (
                station[0]
                + (place[rows] - station[0] + slide) % length
            )
        free = _join(kind, moved, names, where, reach, step)
        count = np.bincount(free, minlength=len(free))
        for k, sizes in longest.items():
            sizes.append(int(count[free[kind == k]].max()))
    chance = {
        i: (1 + sum(n >= size[g] for n in longest[kind[g]]))
        / (1 + n_random)
        for i, g in enumerate(groups)
    }
    return anomalies, _describe(anomalies, chance)


def _find_drop(values: NDArray) -> float:
    """Return the smallest fall of an anomaly, above the noise."""
    steps = np.abs(np.diff(np.log(values)))
    noise = 1.4826 * float(np.median(steps)) / np.sqrt(2)
    return max(_DROP, 1 - float(np.exp(-_ABOVE * noise)))


def find_step(
    station: NDArray,
    values: NDArray,
    low: float,
    start: float,
    end: float,
) -> float:
    """Return where a contact is: halfway up its high side."""
    logs = np.log(values)
    i, first, last = np.searchsorted(station, (low, start, end))
    if logs[first] >= logs[last]:
        side = np.arange(i, first - 1, -1)
    else:
        side = np.arange(i, last + 1)
    middle = (logs[i] + logs[side[-1]]) / 2
    # From the high side, the first station under the middle.
    under = np.flatnonzero(logs[side] <= middle)
    if len(under) == len(side):
        return float(station[i])
    a, b = side[under[-1]], side[under[-1] + 1]
    part = (middle - logs[a]) / (logs[b] - logs[a])
    return float(station[a] + part * (station[b] - station[a]))


def _join(
    kind: NDArray,
    place: NDArray,
    lines: list[float],
    where: list[NDArray],
    reach: float,
    step: float,
) -> NDArray:
    """Give each anomaly the first one of those that it follows.

    Lows join lows, and contacts join contacts. The nearest pairs are
    joined first, and each anomaly has one neighbor on each side.
    """
    parent = np.arange(len(place))
    for k in range(len(lines) - 1):
        a, b = where[k], where[k + 1]
        apart = np.abs(place[a][:, None] - place[b][None])
        same = kind[a][:, None] == kind[b][None]
        same &= kind[a][:, None] != OPEN
        apart = np.where(same, apart, np.inf)
        # The place of a low is known to about two stations.
        far = reach * abs(lines[k + 1] - lines[k]) + 2 * step
        while apart.size and apart.min() <= far:
            i, j = np.unravel_index(int(apart.argmin()), apart.shape)
            parent[b[j]] = parent[a[i]]
            apart[i, :] = apart[:, j] = np.inf
    return parent


def _describe(
    anomalies: pd.DataFrame, chance: dict[int, float]
) -> pd.DataFrame:
    """Return one row for each group of anomalies."""
    rows = []
    kept = anomalies[anomalies["group"] >= 0]
    for number, part in kept.groupby("group"):
        family, shape, kind = (
            part[name].value_counts() for name in _VOTED
        )
        rows.append(
            {
                "group": number,
                "family": family.index[0],
                "n_lines": len(part),
                "first_line": part["line"].iloc[0],
                "last_line": part["line"].iloc[-1],
                "agreement": family.iloc[0] / len(part),
                "shape": shape.index[0],
                "type": kind.index[0],
                "width": float(part["power"].median()),
                "contrast": float(part["contrast"].median()),
                "chance": chance[int(number)],
            }
        )
    names = [
        *("group", "family", "n_lines", "first_line", "last_line"),
        *("agreement", "shape", "type", "width", "contrast"),
        "chance",
    ]
    return pd.DataFrame(rows, columns=names).set_index("group")


_VOTED = ("family", "shape", "type")
