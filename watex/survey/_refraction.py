from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..compat.sklearn import COUNT, POSITIVE, validate_params
from ..exceptions import SurveyError
from ..utils.validation import check_series

#: Two places that are closer than this are the same (m).
_SAME = 1e-3


class RefractionSurvey:
    """First arrivals of a seismic refraction line.

    You normally get one from :func:`~watex.read_refraction` or
    :func:`~watex.make_refraction`.

    Parameters
    ----------
    table : DataFrame
        One row for each arrival: ``shot`` and ``geophone``, their
        positions along the line (m), and ``time`` (ms), if it is
        measured. Optional columns: ``error`` of the time (ms) and
        ``shot_depth``, the depth of the shot under the ground (m).
    topography : DataFrame, optional
        ``x`` and ``elevation`` of points of the ground (m). It is
        flat by default.

    Attributes
    ----------
    data : DataFrame
        The arrivals.
    topography : DataFrame
        ``x`` and ``elevation`` of the ground.
    stations : ndarray
        Positions of all the shots and geophones, in order (m).
    spacing : float
        Usual distance between two geophones (m).
    offset : ndarray
        Distance between the shot and the geophone of each arrival
        (m).

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> times = pd.DataFrame(
    ...     {"shot": 0, "geophone": [5, 10, 15], "time": [12, 23, 30]}
    ... )
    >>> wx.RefractionSurvey(times)
    RefractionSurvey(3 arrivals, 1 shots, 3 geophones, 0 to 15 m)
    """

    def __init__(
        self,
        table: pd.DataFrame,
        topography: pd.DataFrame | None = None,
    ) -> None:
        missing = {"shot", "geophone"} - set(table)
        if missing:
            raise SurveyError(
                f"The arrivals need the column(s) {sorted(missing)}."
            )
        known = ("shot", "geophone", "time", "error", "shot_depth")
        self.log: list[str] = []
        self.data = pd.DataFrame(
            {n: check_series(table[n], n) for n in known if n in table}
        ).reset_index(drop=True)
        if not len(self.data):
            raise SurveyError("There is no arrival.")
        if "shot_depth" not in self.data:
            self.data["shot_depth"] = 0.0
        if (self.data["shot_depth"] < 0).any():
            raise SurveyError("`shot_depth` must be 0 or more.")
        if "time" in self.data and (self.data["time"] <= 0).any():
            raise SurveyError(
                "A time is 0 or less. Leave out the geophone that is "
                "at the shot, and correct the start of the records."
            )
        self.stations = _join(
            self.data[["shot", "geophone"]].to_numpy().ravel()
        )
        if topography is None:
            ends = self.stations[[0, -1]]
            topography = pd.DataFrame({"x": ends, "elevation": 0.0})
        ground = topography[["x", "elevation"]].astype(float)
        self.topography = ground.sort_values("x", ignore_index=True)

    @property
    def spacing(self) -> float:
        places = _join(self.data["geophone"].to_numpy())
        if len(places) < 2:
            return float(self.offset.min())
        return float(np.median(np.diff(places)))

    @property
    def offset(self) -> NDArray:
        away = self.data["shot"] - self.data["geophone"]
        return np.hypot(away, self.data["shot_depth"]).to_numpy()

    def with_data(self, **columns: NDArray) -> RefractionSurvey:
        """Return the same survey with other columns, as ``time``."""
        return RefractionSurvey(
            self.data.assign(**columns), self.topography
        )

    def keep(self, good: NDArray) -> RefractionSurvey:
        """Return a part of the arrivals, by their rows."""
        return RefractionSurvey(
            self.data.iloc[np.asarray(good)], self.topography
        )

    def to_frame(self) -> pd.DataFrame:
        """Return the arrivals, with their offset (m)."""
        return self.data.assign(offset=self.offset)

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        first, last = self.stations[[0, -1]]
        return (
            f"RefractionSurvey({len(self)} arrivals, "
            f"{self.data['shot'].nunique()} shots, "
            f"{self.data['geophone'].nunique()} geophones, "
            f"{first:g} to {last:g} m)"
        )


def _join(places: NDArray) -> NDArray:
    """Return the places in order, without those that repeat."""
    places = np.unique(places)
    return places[np.append(True, np.diff(places) > _SAME)]


@validate_params({"n_geophones": COUNT, "spacing": POSITIVE})
def make_refraction(
    n_geophones: int = 24,
    *,
    spacing: float = 5.0,
    shots: Sequence[float] | None = None,
) -> RefractionSurvey:
    """Prepare a refraction line, with its shots.

    Parameters
    ----------
    n_geophones : int, default=24
        Geophones on the line.
    spacing : float, default=5.0
        Distance between two geophones (m).
    shots : sequence of float, optional
        Positions of the shots (m). By default, one between every
        fourth pair of geophones, and one at a half spacing beyond
        each end.

    Returns
    -------
    RefractionSurvey
        Without times. See :func:`~watex.simulate_arrivals`.

    Examples
    --------
    >>> import watex as wx
    >>> wx.make_refraction(12, spacing=4)
    RefractionSurvey(48 arrivals, 4 shots, 12 geophones, -2 to 46 m)
    """
    places = np.arange(n_geophones) * float(spacing)
    if shots is None:
        # Between two geophones, no geophone is at the shot.
        shots = np.arange(-1, n_geophones, 4) + 0.5
        last = n_geophones - 0.5
        if shots[-1] != last:
            shots = np.append(shots, last)
        shots = np.array(shots) * spacing
    rows = [
        (shot, place)
        for shot in np.asarray(shots, dtype=float)
        for place in places
        if abs(shot - place) > _SAME
    ]
    return RefractionSurvey(
        pd.DataFrame(rows, columns=["shot", "geophone"])
    )
