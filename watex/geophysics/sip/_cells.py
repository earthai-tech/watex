from __future__ import annotations

import numpy as np
import pandas as pd

from ...api.progress import current_tracker
from ...api.typing import NDArray
from ...forward import cole_cole

# Models with a misfit this close to the best one are as good (95%).
_AS_GOOD = 3.84
# A relaxation time is known if the good models are within this factor.
_KNOWN = 10.0
# Blocks compared at the same time, to save memory.
_TOGETHER = 400


def fit_cells(
    frequency: NDArray, phase: NDArray, error: NDArray
) -> pd.DataFrame:
    """Find the Cole-Cole parameters of many spectra.

    All the models of a grid are compared with each spectrum. It can
    not stop at a wrong solution, and it shows which other models
    explain the spectrum as well.

    Parameters
    ----------
    frequency : ndarray of shape (n_frequencies,)
        In Hz.
    phase, error : ndarray of shape (n_cells, n_frequencies)
        Phase, negative, and its usual error (mrad).

    Returns
    -------
    DataFrame
        One row for each cell: the three parameters, the ``low`` and
        ``high`` ends of the relaxation time, ``known`` if they are
        close enough, and the ``misfit`` in errors.
    """
    # Peaks a little outside of the band can still be seen.
    times = np.geomspace(
        0.03 / frequency.max(), 0.8 / frequency.min(), 45
    )
    grid = np.meshgrid(
        np.geomspace(0.001, 0.9, 60),
        times,
        np.linspace(0.1, 1, 19),
        indexing="ij",
    )
    m, time, c = (part.ravel() for part in grid)
    rho = cole_cole(frequency[:, None], 1.0, m, time, c)
    models = -1000 * np.angle(rho)
    squares = models**2

    rows = []
    with current_tracker().stage(
        "relaxation", len(phase), lines=False
    ) as progress:
        for start in range(0, len(phase), _TOGETHER):
            seen = -phase[start : start + _TOGETHER]
            trust = 1 / error[start : start + _TOGETHER] ** 2
            cost = (
                (trust * seen**2).sum(axis=1)[:, None]
                - 2 * (trust * seen) @ models
                + trust @ squares
            )
            best = cost.argmin(axis=1)
            least = cost[np.arange(len(cost)), best]
            # A bad fit means that the errors are larger than said.
            free = max(1, len(frequency) - 3)
            margin = _AS_GOOD * np.maximum(1, least / free)
            good = cost <= (least + margin)[:, None]
            low = np.where(good, time, np.inf).min(axis=1)
            high = np.where(good, time, 0).max(axis=1)
            rows.append(
                np.column_stack(
                    [
                        m[best],
                        time[best],
                        c[best],
                        low,
                        high,
                        np.sqrt(np.maximum(least, 0) / len(frequency)),
                    ]
                )
            )
            progress.step(len(seen))
    out = pd.DataFrame(
        np.concatenate(rows),
        columns=[
            "chargeability",
            "relaxation_time",
            "frequency_exponent",
            "low",
            "high",
            "misfit",
        ],
    )
    # At the end of the grid, the true value can be further away.
    inside = (out["low"] > times[0]) & (out["high"] < times[-1])
    out["known"] = inside & (out["high"] <= _KNOWN * out["low"])
    # The true value can be between two values of the grid.
    half = np.sqrt(times[1] / times[0])
    out["low"] /= half
    out["high"] *= half
    return out
