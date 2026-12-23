from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from ..compat.sklearn import (
    COUNT,
    POSITIVE,
    StrOptions,
    validate_params,
)
from ..exceptions import ValidationError
from ..utils.validation import check_option
from ._survey import ElectricalSurvey

_NAN = float("nan")

# Positions of a, b, m and n for a dipole s and a separation n, both
# counted in electrodes.
_ARRAYS: dict[str, Callable[[int, int], tuple[float, ...]]] = {
    "gradient": lambda s, n: (0, (n + 2) * s, s, 2 * s),
    "wenner": lambda s, n: (0, 3 * s, s, 2 * s),
    "wenner_beta": lambda s, n: (s, 0, 2 * s, 3 * s),
    "wenner_gamma": lambda s, n: (0, 2 * s, s, 3 * s),
    "schlumberger": lambda s, n: (
        0,
        (2 * n + 1) * s,
        n * s,
        (n + 1) * s,
    ),
    "dipole_dipole": lambda s, n: (
        s,
        0,
        (n + 1) * s,
        (n + 2) * s,
    ),
    "pole_dipole": lambda s, n: (0, _NAN, n * s, (n + 1) * s),
    "pole_pole": lambda s, n: (0, _NAN, n * s, _NAN),
}


@validate_params(
    {
        "array": [StrOptions(_ARRAYS)],
        "n_electrodes": COUNT,
        "spacing": POSITIVE,
    }
)
def make_survey(
    array: str = "dipole_dipole",
    *,
    n_electrodes: int = 48,
    spacing: float = 5.0,
    dipoles: Iterable[int] = (1, 2, 3),
    separations: Iterable[int] = range(1, 7),
) -> ElectricalSurvey:
    """Prepare all the measurements of a usual array.

    Parameters
    ----------
    array : str, default="dipole_dipole"
        ``"dipole_dipole"``, ``"wenner"``, ``"wenner_beta"``,
        ``"wenner_gamma"``, ``"schlumberger"``, ``"gradient"``,
        ``"pole_dipole"`` or ``"pole_pole"``.
    n_electrodes : int, default=48
        Electrodes on the line.
    spacing : float, default=5.0
        Distance between two electrodes (m).
    dipoles : iterable of int, default=(1, 2, 3)
        Lengths of the dipole MN, in number of spacings. Longer ones
        see deeper with a stronger signal.
    separations : iterable of int, default=1 to 6
        Distances between current and potential electrodes, in number
        of dipoles. The Wenner arrays do not use them. For
        ``"gradient"``, it is the number of dipoles MN that are
        measured side by side between A and B.

    Returns
    -------
    ElectricalSurvey
        Without values. See :meth:`watex.forward.Ground2D.simulate`.

    Examples
    --------
    >>> import watex as wx
    >>> wx.make_survey("wenner", n_electrodes=10, dipoles=[1, 2])
    ElectricalSurvey(11 measurements, 10 electrodes from 0 to 45 m)
    """
    place = _ARRAYS[check_option(array, list(_ARRAYS), "array")]
    if not spacing > 0:
        raise ValidationError("`spacing` must be more than 0.")
    if array.startswith("wenner"):
        separations = [1]
    elif array == "pole_pole":
        dipoles = [1]
    steps = [(int(s), int(n)) for s in dipoles for n in separations]
    if any(s < 1 or n < 1 for s, n in steps):
        raise ValidationError(
            "`dipoles` and `separations` must be 1 or more."
        )
    rows = [
        np.array(place(s, n)) + start + [0, 0, k * s, k * s]
        for s, n in steps
        for k in range(n if array == "gradient" else 1)
        for start in range(n_electrodes - int(np.nanmax(place(s, n))))
    ]
    if not rows:
        raise ValidationError(
            f"{n_electrodes} electrodes are not enough for this "
            f"{array} array. Use more, or shorter dipoles."
        )
    table = pd.DataFrame(
        np.array(rows) * spacing, columns=list("abmn")
    )
    return ElectricalSurvey(table)
