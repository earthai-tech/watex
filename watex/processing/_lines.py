"""Steps for lines of electrodes: resistivity and IP."""

from __future__ import annotations

import numpy as np

from ._work import Option, Work, step

_LINES = ("line", "spectral", "recordings")


@step(
    "geometry",
    "Large geometric factor",
    group="Reject",
    kinds=_LINES,
    options=(
        Option(
            "most",
            "Most",
            5000.0,
            low=1,
            unit="m",
            tip="The voltage is small when the factor is large, so "
            "the noise is large too.",
        ),
    ),
)
def geometry(work: Work, *, most: float) -> str:
    """Reject the measurements whose geometric factor is too large.
    Their voltage was too small for a good reading.
    """
    factor = np.abs(work.survey().geometric_factor)
    count = work.reject(factor > most)
    return f"{count} measurement(s) with a factor over {most:g} m."
