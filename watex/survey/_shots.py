from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..compat.sklearn import YES_NO, validate_params
from ..exceptions import SurveyError
from ._ground import check_ground, flatten


@dataclass(frozen=True, eq=False)
class Shot:
    """Spectra recorded for one position of the current electrodes.

    Attributes
    ----------
    name : str
        Usually the name of the file.
    a, b : float
        Positions of the current electrodes (m), infinite when far.
    m, n : ndarray of shape (n_channels,)
        Positions of the potential electrodes (m).
    frequency : ndarray of shape (n_frequencies,)
        Frequencies of the current (Hz).
    current : ndarray of shape (n_repeats, n_frequencies)
        Complex spectrum of the current (A), once for each repeat of
        the signal.
    voltage : ndarray of shape (n_channels, n_repeats, n_frequencies)
        Complex spectrum of each channel (V).
    """

    name: str
    a: float
    b: float
    m: NDArray
    n: NDArray
    frequency: NDArray
    current: NDArray
    voltage: NDArray

    def __post_init__(self) -> None:
        repeats, count = self.current.shape
        if self.voltage.shape != (len(self.m), repeats, count) or (
            len(self.frequency) != count or len(self.n) != len(self.m)
        ):
            raise SurveyError(
                f"The spectra of {self.name!r} do not have the same "
                "channels, repeats and frequencies."
            )

    def __repr__(self) -> str:
        return (
            f"Shot({self.name!r}, a={self.a:g}, "
            f"{len(self.m)} channels, {len(self.current)} repeats, "
            f"{len(self.frequency)} frequencies)"
        )


class SpreadSpectrumSurvey:
    """Spectra of a line measured with a spread-spectrum current.

    You normally get one from :func:`~watex.read_srs`. Give it to
    :class:`~watex.processing.SpreadSpectrumProcessor` or directly to
    :class:`~watex.SSIP`.

    Parameters
    ----------
    shots : sequence of Shot
        One for each position of the current electrodes. A position
        can be measured several times.
    topography : DataFrame, optional
        ``x`` and ``elevation`` of points of the ground (m).

    Attributes
    ----------
    shots : list of Shot
    frequency : ndarray
        Frequencies of the current (Hz).
    topography : DataFrame or None
    log : list of str
        What WATex decided when it read the data.
    """

    def __init__(
        self,
        shots: Sequence[Shot],
        topography: pd.DataFrame | None = None,
    ) -> None:
        self.shots = list(shots)
        if not self.shots:
            raise SurveyError("There is no shot.")
        self.frequency = self.shots[0].frequency
        for shot in self.shots:
            if len(shot.frequency) != len(self.frequency) or not (
                np.allclose(shot.frequency, self.frequency)
            ):
                raise SurveyError(
                    f"{shot.name!r} does not have the frequencies of "
                    f"{self.shots[0].name!r}. Read them separately."
                )
        self.topography = topography
        self.log: list[str] = []

    def __len__(self) -> int:
        return len(self.shots)

    def __repr__(self) -> str:
        f = self.frequency
        count = sum(len(shot.m) for shot in self.shots)
        return (
            f"SpreadSpectrumSurvey({len(self)} shots, {count} "
            f"measurements, {len(f)} frequencies from {f[0]:g} to "
            f"{f[-1]:g} Hz)"
        )

    @validate_params(
        {
            "along_ground": YES_NO,
        }
    )
    def with_topography(
        self, topography: pd.DataFrame, *, along_ground: bool = False
    ) -> SpreadSpectrumSurvey:
        """Return the same recordings on another ground.

        Parameters
        ----------
        topography : DataFrame
            ``x`` and ``elevation`` of points of the ground (m).
        along_ground : bool, default=False
            True if the distances of the electrodes and of the points
            were measured on the slope, with a tape.
        """
        shots = self.shots
        if along_ground:
            topography, move = flatten(topography)
            shots = [
                replace(
                    shot,
                    a=float(move(shot.a)),
                    b=float(move(shot.b)),
                    m=move(shot.m),
                    n=move(shot.n),
                )
                for shot in shots
            ]
        new = SpreadSpectrumSurvey(shots, check_ground(topography))
        new.log = list(self.log)
        return new

    def summary(self) -> pd.DataFrame:
        """Return one row for each shot."""
        return pd.DataFrame(
            {
                "name": [s.name for s in self.shots],
                "a": [s.a for s in self.shots],
                "channels": [len(s.m) for s in self.shots],
                "repeats": [len(s.current) for s in self.shots],
                "current": [
                    float(np.abs(s.current).mean()) for s in self.shots
                ],
            }
        )
