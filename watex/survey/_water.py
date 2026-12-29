from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike, NDArray
from ..exceptions import ValidationError

if TYPE_CHECKING:
    from ._survey import ElectricalSurvey


@dataclass(frozen=True)
class Water:
    """Water over the electrodes of a line.

    You normally get one from
    :meth:`~watex.ElectricalSurvey.with_water`.

    Parameters
    ----------
    resistivity : float
        Resistivity of the water (ohm.m).
    level : float
        Elevation of its surface (m), as in the topography.
    x : tuple of float, optional
        Left and right ends of the water (m). By default, all the
        ground below ``level`` is under water.
    """

    resistivity: float
    level: float
    x: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not 0 < self.resistivity < np.inf:
            raise ValidationError(
                "The resistivity of the water must be more than 0."
            )
        if not np.isfinite(self.level):
            raise ValidationError(
                "The level of the water must be a number."
            )
        if self.x is not None and not self.x[0] < self.x[1]:
            raise ValidationError(
                "`x` needs the left end of the water, then the right."
            )

    def depth(self, x: ArrayLike, elevation: ArrayLike) -> NDArray:
        """Return the depth of the water over points of the ground.

        Parameters
        ----------
        x, elevation : array-like
            Places of the points (m).

        Returns
        -------
        ndarray
            In metres, 0 on dry ground.
        """
        out = np.maximum(self.level - np.asarray(elevation), 0.0)
        if self.x is not None:
            x = np.asarray(x)
            out = np.where((x < self.x[0]) | (x > self.x[1]), 0.0, out)
        return out

    def shores(self, ground: pd.DataFrame) -> NDArray:
        """Return the distances where the water ends (m).

        Parameters
        ----------
        ground : DataFrame
            The topography, with ``x`` and ``elevation``.

        Returns
        -------
        ndarray
            In order. It is empty if all is under water.
        """
        x, z = ground[["x", "elevation"]].to_numpy(float).T
        over = z - self.level
        cross = np.flatnonzero(over[1:] * over[:-1] < 0)
        part = over[cross] / (over[cross] - over[cross + 1])
        out = [
            *(x[cross] + part * np.diff(x)[cross]),
            # The ground can have a point just there.
            *x[over == 0],
        ]
        if self.x is not None:
            out = [p for p in out if self.x[0] < p < self.x[1]]
            wet = self.depth(self.x, np.interp(self.x, x, z)) > 0
            out += [p for p, w in zip(self.x, wet, strict=True) if w]
        return np.unique(out)

    def geometric_factor(self, survey: ElectricalSurvey) -> NDArray:
        """Return the geometric factors when all is under water.

        The surface of the water acts like a mirror, because no
        current crosses it.

        Parameters
        ----------
        survey : ElectricalSurvey
            Its electrodes must all be under this water.

        Returns
        -------
        ndarray
            Apparent resistivity for a resistance of 1 ohm (m).
        """
        x, z = survey.electrodes[["x", "elevation"]].to_numpy().T
        under = np.append(self.depth(x, z), 0.0)
        x = np.append(x, np.nan)
        poles = {p: survey.data[p].to_numpy() for p in "abmn"}
        total = np.zeros(len(survey))
        for current, probe, sign in (
            ("a", "m", 1),
            ("a", "n", -1),
            ("b", "m", -1),
            ("b", "n", 1),
        ):
            i, j = poles[current], poles[probe]
            apart = x[i] - x[j]
            for gap in (under[i] - under[j], under[i] + under[j]):
                # A far electrode gives no voltage.
                total += sign * np.nan_to_num(1 / np.hypot(apart, gap))
        return 4 * np.pi / total
