from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..compat.sklearn import (
    POSITIVE,
    YES_NO,
    StrOptions,
    validate_params,
    whole_from,
)
from ..exceptions import ValidationError
from ._arrays import _ARRAYS
from ._site import SiteSurvey
from ._survey import FAR, WEAK

__all__ = ["make_site_survey"]


@validate_params(
    {
        "array": [StrOptions(_ARRAYS)],
        "rows": [whole_from(2)],
        "columns": [whole_from(4)],
        "spacing": POSITIVE,
        "row_spacing": [*POSITIVE, None],
        "both": YES_NO,
    }
)
def make_site_survey(
    array: str = "dipole_dipole",
    *,
    rows: int = 8,
    columns: int = 12,
    spacing: float = 5.0,
    row_spacing: float | None = None,
    dipoles: Iterable[int] = (1, 2),
    separations: Iterable[int] = range(1, 7),
    offsets: Iterable[int] = (0, 1),
    both: bool = True,
) -> SiteSurvey:
    """Prepare the measurements of a grid of electrodes.

    Parameters
    ----------
    array : str, default="dipole_dipole"
        As in :func:`~watex.make_survey`.
    rows, columns : int, default=8 and 12
        Electrodes to the north, and to the east.
    spacing : float, default=5.0
        Distance between two electrodes of a row (m).
    row_spacing : float, optional
        Distance between two rows (m). By default, ``spacing``.
    dipoles, separations : iterable of int
        As in :func:`~watex.make_survey`.
    offsets : iterable of int, default=(0, 1)
        How many rows the voltage is from the current. 0 is a usual
        line. With 1, the current is in a row and the voltage in the
        next ones, on both sides: this sees between the rows.
    both : bool, default=True
        Measure along the columns too.

    Returns
    -------
    SiteSurvey
        Without values. A measurement with almost no voltage over a
        uniform ground is left out.

    See Also
    --------
    make_survey : One line.
    Ground3D : Calculate what this survey would measure.

    Examples
    --------
    >>> import watex as wx
    >>> wx.make_site_survey("pole_dipole", rows=5, columns=8)
    SiteSurvey(505 measurements, 40 electrodes, 35 x 20 m)
    """
    place = _ARRAYS[array]
    if array.startswith("wenner"):
        separations = [1]
    elif array == "pole_pole":
        dipoles = [1]
    steps = [(int(s), int(n)) for s in dipoles for n in separations]
    offsets = sorted({abs(int(o)) for o in offsets})
    if any(s < 1 or n < 1 for s, n in steps) or not offsets:
        raise ValidationError(
            "`dipoles` and `separations` must be 1 or more, and "
            "`offsets` 0 or more."
        )
    number = np.arange(rows * columns).reshape(rows, columns)
    found = [
        _measure(table, place, steps, offsets, array == "gradient")
        for table in ([number, number.T] if both else [number])
    ]
    data = np.vstack([part for part in found if len(part)] or [[]])
    if not data.size:
        raise ValidationError(
            f"{rows} rows of {columns} electrodes are not enough for "
            f"this {array} array. Use more, or shorter dipoles."
        )
    north, east = np.divmod(number.ravel(), columns)
    wide = spacing if row_spacing is None else row_spacing
    electrodes = pd.DataFrame(
        {"easting": east * spacing, "northing": north * wide}
    )
    data = pd.DataFrame(np.unique(data, axis=0), columns=list("abmn"))
    survey = SiteSurvey(electrodes, data)
    return survey.select(survey.signal > WEAK)


def _measure(
    number: NDArray,
    place: object,
    steps: list[tuple[int, int]],
    offsets: list[int],
    gradient: bool,
) -> NDArray:
    """Return the electrodes of an array along the rows of a table."""
    lines, count = number.shape
    out = []
    for s, n in steps:
        for k in range(n if gradient else 1):
            step = np.array(place(s, n)) + [0, 0, k * s, k * s]
            near = np.isfinite(step)
            step = np.where(near, step, 0).astype(int)
            first = np.arange(count - step[near].max())
            for gap in offsets:
                for side in {gap, -gap}:
                    line = np.arange(
                        max(0, -side), min(lines, lines - side)
                    )
                    i, j = np.meshgrid(line, first, indexing="ij")
                    some = [
                        number[i + (side if p > 1 else 0), j + step[p]]
                        if near[p]
                        else np.full(i.shape, FAR)
                        for p in range(4)
                    ]
                    out.append(np.stack(some, axis=-1).reshape(-1, 4))
    return np.vstack(out)
