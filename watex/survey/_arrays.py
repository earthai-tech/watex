from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike
from ..compat.sklearn import (
    COUNT,
    POSITIVE,
    StrOptions,
    validate_params,
)
from ..exceptions import ValidationError
from ..utils.validation import check_option, check_series
from ._survey import DEPTHS, POLES, WEAK, ElectricalSurvey, find_null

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


@validate_params({"separations": ["array-like"]})
def make_borehole_survey(
    boreholes: Mapping[float, ArrayLike],
    *,
    stations: ArrayLike = (),
    separations: Iterable[int] = range(1, 7),
) -> ElectricalSurvey:
    """Prepare measurements between boreholes, and with the ground.

    Two kinds of measurements complete each other. Dipole-dipole
    follows the cable: up a borehole, along the ground, and down the
    next one. The other kind has A and M in one borehole, and B and N
    in the next one at the same depths: its current crosses the ground
    between them, and its signal is strong.

    Parameters
    ----------
    boreholes : mapping of float to array-like
        For the distance of each borehole along the line (m), the
        depths of its electrodes (m).
    stations : array-like, optional
        Distances of the electrodes on the ground (m).
    separations : iterable of int, default=1 to 6
        For dipole-dipole, the distances between the two dipoles, in
        number of electrodes.

    Returns
    -------
    ElectricalSurvey
        Without values. See :meth:`watex.forward.Ground2D.simulate`.

    Notes
    -----
    A borehole must not have a metal casing where it has electrodes:
    the current would follow the metal. Two boreholes see the ground
    between them well if their distance is less than their depth.

    Examples
    --------
    >>> import watex as wx
    >>> depths = range(1, 11)
    >>> plan = wx.make_borehole_survey({0: depths, 6: depths})
    >>> plan.buried, plan.spacing
    (True, 1.0)
    """
    if not boreholes:
        raise ValidationError("`boreholes` is empty.")
    holes = {
        float(x): check_series(
            np.sort(np.asarray([*depths], dtype=float)), "boreholes"
        )
        for x, depths in sorted(boreholes.items())
    }
    if any(len(d) == 0 or d[0] <= 0 for d in holes.values()):
        raise ValidationError(
            "The depths of `boreholes` must be more than 0. Give the "
            "electrodes on the ground with `stations`."
        )
    ground = np.unique(np.asarray([*stations], dtype=float))
    steps = [int(n) for n in separations]
    if any(n < 1 for n in steps):
        raise ValidationError("`separations` must be 1 or more.")
    places = [*holes]
    cables = [[(x, 0.0) for x in ground]]
    for left, right in zip(places[:-1], places[1:], strict=True):
        cables.append(
            [(left, d) for d in holes[left][::-1]]
            + [(x, 0.0) for x in ground if left <= x <= right]
            + [(right, d) for d in holes[right]]
        )
    if len(places) == 1:
        (only,) = places
        up = [(only, d) for d in holes[only][::-1]]
        left = [(x, 0.0) for x in ground[ground <= only][::-1]]
        right = [(x, 0.0) for x in ground[ground >= only]]
        cables += [up + left, up + right]
    rows = [
        (line[i + 1], line[i], line[i + n + 1], line[i + n + 2])
        for line in cables
        for n in steps
        for i in range(len(line) - n - 2)
    ]
    for left, right in zip(places[:-1], places[1:], strict=True):
        pairs = [*zip(holes[left], holes[right], strict=False)]
        rows += [
            (
                *((left, pairs[i][0]), (right, pairs[i][1])),
                *((left, pairs[j][0]), (right, pairs[j][1])),
            )
            for i in range(len(pairs))
            for j in range(i + 1, len(pairs))
        ]
    if not rows:
        raise ValidationError(
            "These electrodes are not enough for a measurement."
        )
    table = pd.DataFrame(
        np.reshape(rows, (len(rows), 8)),
        columns=[
            name
            for pair in zip(POLES, DEPTHS, strict=True)
            for name in pair
        ],
    ).drop_duplicates(ignore_index=True)
    out = ElectricalSurvey(table[~find_null(table)])
    # Where the voltages cancel, the noise would be larger.
    return out.select(out.signal >= WEAK)
