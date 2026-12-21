from __future__ import annotations

from typing import Any

import numpy as np

from ..api.typing import ArrayLike
from ..exceptions import SurveyError


def specific_capacity(
    flow: ArrayLike,
    static_level: ArrayLike,
    dynamic_level: ArrayLike,
) -> Any:
    """Return the flow for each metre of drawdown, ``Q / s``.

    Two boreholes with the same flow can be very different: the better
    one lowers the water less.

    Parameters
    ----------
    flow : float or array-like
        Pumping rate, in any unit.
    static_level, dynamic_level : float or array-like
        Depth of the water before pumping and at the end of the
        pumping (m).

    Returns
    -------
    float or ndarray
        In the unit of ``flow``, per metre.

    Notes
    -----
    The value falls when the pumping is longer or faster. Compare only
    tests of similar duration and rate.

    Examples
    --------
    Three boreholes give 5 m3/h, but they do not perform the same:

    >>> import watex as wx
    >>> wx.specific_capacity(5, 10, [12, 20, 35])
    array([2.5, 0.5, 0.2])
    """
    flow, static, dynamic = np.broadcast_arrays(
        *(
            np.asarray(v, dtype=float)
            for v in (flow, static_level, dynamic_level)
        )
    )
    drawdown = dynamic - static
    if (drawdown <= 0).any():
        i = int(np.argmax(np.ravel(drawdown <= 0)))
        raise SurveyError(
            "The dynamic level must be deeper than the static level. "
            f"Got {np.ravel(dynamic)[i]:g} m and "
            f"{np.ravel(static)[i]:g} m."
        )
    if (flow <= 0).any():
        raise SurveyError("`flow` must be greater than zero.")
    out = flow / drawdown
    return out.item() if out.ndim == 0 else out
