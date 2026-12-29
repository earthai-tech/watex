"""What the steps for lines share."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ._work import POLES, Work

LINES = ("line", "spectral", "recordings")
#: Polarization, and its sign for a polarized ground. IP reads the
#: first one that the data have.
IP_COLUMNS = {"chargeability": 1, "phase": -1}
#: Least number of reciprocal pairs to see how the error changes.
FEW_PAIRS = 20


def gaps(
    work: Work,
    rows: NDArray,
    values: NDArray,
    size: int,
    layers: bool = True,
) -> tuple[NDArray, NDArray]:
    """Compare each value with its neighbours on the pseudosection.

    It is a Hampel filter in two dimensions. A value is compared with
    the median of its neighbours, and with a robust plane through
    them, because the ground changes with the distance and the depth,
    and for ``layers`` with the nearest ones at the same depth. The
    smallest gap counts. Returns the gaps, and the usual one of
    each place, from the median of the absolute gaps.
    """
    if work.is_buried:
        raise ValidationError(
            "With electrodes in boreholes, two measurements at one "
            "place see different grounds, so they are not compared "
            "with their neighbours. Use the reciprocals, or "
            "hide_measurements() after an inversion."
        )
    survey = work.survey()
    place = survey.pseudo_position().to_numpy()[rows]
    unit = survey.spacing
    # The resolution of the ground is lost with the depth.
    place = np.column_stack(
        [place[:, 0] / unit, 3 * np.log(place[:, 1] / unit)]
    )
    near = _nearest(place, size)
    around = values[near]
    middle = np.median(around, axis=1)
    terms = np.ones((len(rows), size, 3))
    terms[..., 1:] = place[near] - place[:, None]
    left = around - middle[:, None]
    small = 1e-9 + 1e-6 * np.ptp(values)
    for _ in range(8):
        usual = spread(left, axis=1)[:, None] + small
        # Weights of Tukey: a wrong neighbour counts for nothing.
        part = np.clip(1 - (left / (4.685 * usual)) ** 2, 0, None)
        weighted = terms * (part**2 + 1e-6)[..., None]
        square = np.einsum("nki,nkj->nij", weighted, terms)
        square += np.diag([0, 1e-3, 1e-3])
        right = np.einsum("nki,nk->ni", weighted, around)
        plane = np.linalg.solve(square, right[..., None])
        left = around - (terms @ plane)[..., 0]
    tilted = values - plane[:, 0, 0]
    found = [values - middle, tilted]
    if layers:
        beside = _nearest(place * [1, 20], 4)
        found.append(values - np.median(values[beside], axis=1))
    all_gaps = np.array(found)
    least = np.abs(all_gaps).argmin(axis=0)
    gap = all_gaps[least, np.arange(len(rows))]
    usual = np.maximum(spread(tilted), spread(tilted[near], axis=1))
    return gap, usual


def _nearest(place: NDArray, size: int) -> NDArray:
    """Return the nearest points of each point, without itself."""
    _, near = cKDTree(place).query(place, size + 1)
    itself = near == np.arange(len(place))[:, None]
    itself[~itself.any(axis=1), -1] = True
    return near[~itself].reshape(len(place), size)


def spread(values: NDArray, axis: int | None = None) -> Any:
    """Return a standard deviation that ignores the wrong values."""
    return 1.4826 * np.median(np.abs(values), axis=axis)


def read_places(work: Work, text: str) -> list[float]:
    """Return the electrodes that a person wrote."""
    known = work.survey().electrodes["x"].to_numpy()
    try:
        given = [
            float(one) for one in text.replace(";", ",").split(",")
        ]
    except ValueError:
        raise ValidationError(
            "Write the distances of the electrodes with commas, such "
            f"as '10, 45', not {text!r}."
        ) from None
    out = []
    for one in given:
        nearest = known[np.argmin(np.abs(known - one))]
        if not abs(nearest - one) < 0.01:
            raise ValidationError(
                f"There is no electrode at {one:g} m. The nearest is "
                f"at {nearest:g} m."
            )
        out.append(float(nearest))
    return sorted(set(out))


def reciprocal_keys(work: Work, turned: bool = True) -> pd.Series:
    """Give the same number to the values that must be equal.

    Exchange A and B, or M and N, and only the sign of the resistance
    changes. ``turned`` also joins AB and MN when they are exchanged.
    """
    rows = work.survey().data[list(POLES)].to_numpy()
    # One number for AB, and one for MN, in any order.
    size = rows.max() + 2
    ends = np.sort(rows.reshape(-1, 2, 2), axis=2) + 1
    pairs = ends[..., 0] * size + ends[..., 1]
    if turned:
        pairs = np.sort(pairs, axis=1)
    return pd.Series(pairs[:, 0] * size**2 + pairs[:, 1])


def pair_reciprocals(work: Work) -> pd.DataFrame:
    """Return the mean value in each direction, and the factor."""
    rows = work.survey().data[list(POLES)].to_numpy()
    ends = np.sort(rows.reshape(-1, 2, 2), axis=2)
    after = (ends[:, 0, 0] > ends[:, 1, 0]) | (
        (ends[:, 0, 0] == ends[:, 1, 0])
        & (ends[:, 0, 1] > ends[:, 1, 1])
    )
    table = pd.DataFrame(
        {
            "key": reciprocal_keys(work),
            "side": np.where(after, "second", "first"),
            "resistivity": work.table["resistivity"].to_numpy(),
            "factor": np.abs(work.survey().geometric_factor),
        }
    )[work.use]
    if table["side"].nunique() < 2:
        return pd.DataFrame()
    out = table.pivot_table(
        index="key", columns="side", values="resistivity"
    ).dropna()
    return out.join(table.groupby("key")["factor"].first())


def fit_reciprocals(pairs: pd.DataFrame) -> tuple[float, float]:
    """Return the error of one value: a part of it, and ohms.

    The pairs are put in groups with a similar resistance, and a line
    goes through the usual gap of the groups.
    """
    one, two = (
        pairs[side] / pairs["factor"] for side in ("first", "second")
    )
    table = pd.DataFrame(
        {"size": np.abs(one + two) / 2, "gap": np.abs(one - two)}
    ).sort_values("size")
    count = min(len(table) // 10, 20)
    group = np.arange(len(table)) * count // len(table)
    middle = table.groupby(group).median()
    size = np.maximum(middle["size"].to_numpy(), 1e-12)
    # The gap has the noise of two values.
    noise = 1.4826 * middle["gap"].to_numpy() / np.sqrt(2)
    terms = np.column_stack([np.ones(count), 1 / size])
    part, floor = nnls(terms, noise / size)[0]
    return max(float(part), 0.001), float(floor)
