from __future__ import annotations

from collections.abc import Mapping
from functools import reduce
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import POSITIVE, YES_NO, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ._survey import ASIDE, DEPTHS, POLES, ElectricalSurvey

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@with_docs(SHARED_DOCS)
class SpectralSurvey:
    """The same measurements at several frequencies.

    You normally get one from :func:`~watex.read_sip`.

    Parameters
    ----------
    surveys : mapping of float to ElectricalSurvey
        One survey with a ``phase`` for each frequency (Hz).
        Measurements that are not in all of them are left out.

    Attributes
    ----------
    frequency : ndarray
        Frequencies in increasing order (Hz).
    surveys : list of ElectricalSurvey
        One for each frequency, with the same rows.
    log : list of str
        What WATex decided when it read the data.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_survey("wenner", n_electrodes=8)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> ground = wx.SpectralGround2D(mesh, 100, 0.1, 1.0, 0.5)
    >>> line = ground.simulate(plan, [0.1, 1, 10], random_state=0)
    >>> line
    SpectralSurvey(7 measurements, 3 frequencies from 0.1 to 10 Hz)
    """

    def __init__(
        self, surveys: Mapping[float, ElectricalSurvey]
    ) -> None:
        if len(surveys) < 2:
            raise SurveyError(
                "A spectral survey needs at least 2 frequencies. For "
                "one frequency, use read_ert and IP."
            )
        order = sorted(surveys)
        if not (np.isfinite(order).all() and order[0] > 0):
            raise SurveyError("Frequencies must be more than 0 Hz.")
        for frequency in order:
            missing = {"phase", "resistance"} - set(
                surveys[frequency].data
            )
            if missing:
                raise SurveyError(
                    f"The survey at {frequency:g} Hz has no "
                    f"{sorted(missing)[0]}."
                )
        self.frequency = np.array(order, dtype=float)
        self.surveys = [surveys[f] for f in order]
        self.log = list(self.surveys[0].log)
        self._align()

    def _align(self) -> None:
        """Give the same rows to all the frequencies."""
        first = self.surveys[0]
        same = all(
            len(s) == len(first)
            and s.electrodes.equals(first.electrodes)
            and (s.data[list(POLES)] == first.data[list(POLES)]).all(
                axis=None
            )
            for s in self.surveys
        )
        if same:
            return
        keys = [_places(s) for s in self.surveys]
        shared = reduce(
            lambda a, b: a.intersection(b, sort=False), keys
        ).drop_duplicates()
        if shared.empty:
            raise SurveyError(
                "The frequencies have no measurement in common. "
                "Check that the files are of the same line."
            )
        rows = [
            pd.Series(np.arange(len(k)), index=k)
            .loc[~k.duplicated()]
            .loc[shared]
            .to_numpy()
            for k in keys
        ]
        lost = max(map(len, keys)) - len(shared)
        self.log.append(
            f"{lost} measurement(s) that are not at all the "
            "frequencies, or are repeated, were left out."
        )
        self.surveys = [
            ElectricalSurvey(
                s.select(row).to_frame(), first.topography
            )
            for s, row in zip(self.surveys, rows, strict=True)
        ]
        for survey in self.surveys:
            survey.known = first.known
            survey.coordinates = first.coordinates

    def __len__(self) -> int:
        return len(self.surveys[0])

    def __repr__(self) -> str:
        f = self.frequency
        return (
            f"SpectralSurvey({len(self)} measurements, {len(f)} "
            f"frequencies from {f[0]:g} to {f[-1]:g} Hz)"
        )

    @property
    def electrodes(self) -> pd.DataFrame:
        """``x`` and ``elevation`` of each electrode (m)."""
        return self.surveys[0].electrodes

    @property
    def phase(self) -> NDArray[np.float64]:
        """Phase of each measurement at each frequency (mrad)."""
        return np.column_stack([s.data["phase"] for s in self.surveys])

    @property
    def resistance(self) -> NDArray[np.float64]:
        """Resistance of each measurement at each frequency (ohm)."""
        return np.column_stack(
            [s.data["resistance"] for s in self.surveys]
        )

    @property
    def phase_error(self) -> NDArray[np.float64] | None:
        """Error of each phase (mrad), if the data give it."""
        if any("phase_error" not in s.data for s in self.surveys):
            return None
        return np.column_stack(
            [s.data["phase_error"] for s in self.surveys]
        )

    @validate_params(
        {
            "frequency": POSITIVE,
        }
    )
    def at(self, frequency: float) -> ElectricalSurvey:
        """Return the survey at the nearest frequency (Hz)."""
        return self.surveys[self.nearest(frequency)]

    @validate_params(
        {
            "frequency": POSITIVE,
        }
    )
    def nearest(self, frequency: float) -> int:
        """Return the number of the nearest frequency, from 0."""
        away = np.abs(np.log(self.frequency / float(frequency)))
        return int(away.argmin())

    def select(self, rows: ArrayLike) -> SpectralSurvey:
        """Return a survey with some of the measurements.

        Parameters
        ----------
        rows : array-like
            True for each measurement to keep, or their positions.
        """
        new = object.__new__(SpectralSurvey)
        new.frequency = self.frequency
        new.surveys = [s.select(rows) for s in self.surveys]
        new.log = list(self.log)
        return new

    @validate_params(
        {
            "along_ground": YES_NO,
        }
    )
    def with_topography(
        self, topography: pd.DataFrame, *, along_ground: bool = False
    ) -> SpectralSurvey:
        """Return the same measurements on another ground.

        See :meth:`ElectricalSurvey.with_topography`.
        """
        new = object.__new__(SpectralSurvey)
        new.frequency = self.frequency
        new.surveys = [
            s.with_topography(topography, along_ground=along_ground)
            for s in self.surveys
        ]
        new.log = list(self.log)
        return new

    def independent(self) -> SpectralSurvey:
        """Return a survey without measurements that repeat others.

        See :meth:`ElectricalSurvey.independent`.
        """
        return self.select(self.surveys[0]._independent_rows())

    def expected_phase(self) -> NDArray[np.float64]:
        """Return the phase that the amplitudes announce (mrad).

        In a ground without coupling between the cables, a phase
        always comes with an amplitude that decreases with the
        frequency (Kramers-Kronig). For a phase that changes slowly,
        it is a quarter turn times the slope of the logarithms. If
        the measured phase is different, it does not come from the
        polarization of the ground.
        """
        size = np.log(np.abs(self.resistance))
        band = np.log(self.frequency)
        band = band - band.mean()
        slope = (size - size.mean(axis=1)[:, None]) @ band
        return 1000 * np.pi / 2 * slope / (band @ band)

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "phase",
        ax: Axes | None = None,
        *,
        frequency: float | None = None,
        style: str = "contours",
        levels: ArrayLike | None = None,
    ) -> Axes:
        """Draw the pseudosection at one frequency.

        Parameters
        ----------
        kind : str, default="phase"
            Column of ``data`` to draw.
        %(ax)s
        frequency : float, optional
            The nearest frequency is drawn (Hz). The lowest one by
            default.
        style : {"contours", "points"}, default="contours"
            Colored zones, or one point for each measurement.
        %(levels)s

        Returns
        -------
        matplotlib Axes
        """
        i = 0 if frequency is None else self.nearest(frequency)
        ax = self.surveys[i].plot(kind, ax, style=style, levels=levels)
        ax.set_title(
            f"Measured pseudosection at {self.frequency[i]:.3g} Hz",
            loc="left",
            fontsize="medium",
        )
        return ax


def _places(survey: ElectricalSurvey) -> pd.MultiIndex:
    """Return the positions of the electrodes, to compare surveys."""
    table = survey.to_frame()
    names = [
        *POLES,
        *(DEPTHS if survey.buried else ()),
        *(ASIDE if survey.beside else ()),
    ]
    places = table[names].round(3)
    return pd.MultiIndex.from_frame(places.fillna(np.inf))
