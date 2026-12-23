"""Recognize the usual arrays from the places of the electrodes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..api.typing import NDArray

# Part of a distance that a tape can miss.
_NEAR = 0.01
# An electrode this many times farther than the others are long
# changes the voltage by about one percent, or less.
_FAR = 10


def name_arrays(places: NDArray) -> NDArray:
    """Return the name of the array of each measurement.

    ``places`` has the columns a, b, m and n (m). NaN is far away.
    """
    places = np.asarray(places, dtype=float)
    out = np.array([_name(row) for row in places], dtype=object)
    # Some measurements belong to two arrays: the others decide.
    for special, usual in (
        ("Wenner beta", "dipole-dipole"),
        ("Wenner", "Schlumberger"),
    ):
        if (out == usual).any():
            out[out == special] = usual
    central = np.isin(out, ["Wenner", "Schlumberger"])
    if (out == "gradient").sum() > central.sum():
        # The dipole in the middle belongs to the gradient array.
        out[central] = "gradient"
    return out


def _name(row: NDArray) -> str:
    current = np.sort(row[:2][np.isfinite(row[:2])])
    voltage = np.sort(row[2:][np.isfinite(row[2:])])
    if len(current) + len(voltage) == 2:
        return "pole-pole"
    if len(current) + len(voltage) == 3:
        return "pole-dipole"
    gaps = np.diff(np.sort(row))
    equal = np.ptp(gaps) <= _NEAR * gaps.max()
    outer, inner = current, voltage
    if np.ptp(voltage) > np.ptp(current):
        # Current and voltage can be exchanged: the array is the same.
        outer, inner = voltage, current
    inside = (inner > outer[0]) & (inner < outer[1])
    if inside.all():
        if equal:
            return "Wenner"
        away = abs(inner.mean() - outer.mean())
        if away <= 0.1 * np.ptp(inner):
            return "Schlumberger"
        return "gradient"
    if not inside.any():
        return "Wenner beta" if equal else "dipole-dipole"
    return "Wenner gamma" if equal else "other"


def find_far(places: NDArray) -> NDArray:
    """Say which of a, b, m and n are far away in the whole file.

    ``places`` has the shape (measurement, pole, x or y). A far
    electrode never moves, and its partner is among the others.
    """
    out = np.zeros(4, dtype=bool)
    fixed = np.array(
        [np.ptp(places[:, i], axis=0).max() == 0 for i in range(4)]
    )
    for pair in ((0, 1), (2, 3)):
        for one, partner in (pair, pair[::-1]):
            if not fixed[one] or out[partner]:
                continue
            # An electrode that stays while its partner moves can be
            # far away too, so it does not count.
            near = [partner]
            near += [
                i
                for i, j in ((0, 1), (1, 0), (2, 3), (3, 2))
                if i not in pair and (not fixed[i] or fixed[j])
            ]
            others = places[:, near].reshape(-1, places.shape[-1])
            size = np.linalg.norm(np.ptp(others, axis=0))
            gap = np.linalg.norm(others - places[0, one], axis=1)
            if len(near) > 1 and gap.min() > _FAR * size > 0:
                out[one] = True
    return out


def leave_far(
    table: pd.DataFrame,
    log: list[str],
    far: NDArray | None = None,
) -> pd.DataFrame:
    """Empty the electrodes that are far away. a and m stay near."""
    if not {*"abmn"} <= set(table):
        return table
    places = table[[*"abmn"]].to_numpy(dtype=float)
    if not np.isfinite(places).all():
        return table
    if far is None:
        far = find_far(places[..., None])
    if not far.any():
        return table
    table = table.copy()
    for i, partner in ((0, "b"), (2, "n")):
        name = "abmn"[i]
        if far[i]:
            # Exchange them: the voltage changes its sign.
            table[name] = table[partner]
            if (
                "resistance" in table
                and (table["resistance"] < 0).any()
            ):
                table["resistance"] = -table["resistance"]
        if far[i] or far[i + 1]:
            table[partner] = np.nan
    names = " and ".join("ABMN"[i] for i in np.flatnonzero(far))
    log.append(
        f"{names} never moved and stayed very far from the line, so "
        "WATex takes the distance as infinite."
    )
    return table
