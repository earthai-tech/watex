from __future__ import annotations

import numpy as np

from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import POSITIVE, validate_params
from ..exceptions import ValidationError


@validate_params({"ab": POSITIVE, "mn": POSITIVE})
def gradient_factor(
    station: ArrayLike,
    line: ArrayLike = 0.0,
    *,
    ab: float,
    mn: float,
) -> NDArray[np.float64]:
    """Return the geometric factor of the rectangle gradient array.

    The current electrodes A and B stay at the ends of the middle
    line, while M and N move on this line and on parallel ones.

    Parameters
    ----------
    station : array-like
        Middle of MN along the line (m). Zero is the middle of AB.
    line : array-like, default=0
        Distance between the line of M and N and the line of A and B
        (m).
    ab : float
        Distance between A and B (m).
    mn : float
        Distance between M and N (m).

    Returns
    -------
    ndarray
        Factor (m). The apparent resistivity is this factor times the
        voltage, divided by the current.

    Examples
    --------
    >>> from watex.survey import gradient_factor
    >>> k = gradient_factor([0, 400], line=[0, 200], ab=2000, mn=20)
    >>> k.round().tolist()
    [157064.0, 109572.0]
    """
    x, y = np.broadcast_arrays(
        np.asarray(station, dtype=float), np.asarray(line, dtype=float)
    )
    if (np.abs(x) + mn / 2 >= ab / 2).any():
        raise ValidationError(
            f"With `ab`={ab:g} m, A and B are at -{ab / 2:g} and "
            f"{ab / 2:g} m, and M and N must be between them. "
            f"The stations go from {x.min():g} to {x.max():g} m."
        )
    m, n = x - mn / 2, x + mn / 2
    near = 1 / np.hypot(m + ab / 2, y) - 1 / np.hypot(m - ab / 2, y)
    far = 1 / np.hypot(n + ab / 2, y) - 1 / np.hypot(n - ab / 2, y)
    return 2 * np.pi / (near - far)
