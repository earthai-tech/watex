from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..api.docs import SHARED_DOCS
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import (
    NUMBER,
    POSITIVE,
    YES_NO,
    validate_params,
)
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import (
    check_option,
    check_series,
    find_columns,
)
from ._ground import check_ground, flatten, move_known
from ._names import name_arrays
from ._operation import find_operation
from ._water import Water

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Current goes in at A and out at B. The voltage is M minus N.
POLES = ("a", "b", "m", "n")
FAR = -1
#: Columns of a table with the depth of buried electrodes (m).
DEPTHS = tuple(f"{pole}_depth" for pole in POLES)
#: Columns with the distance of electrodes beside the line (m).
ASIDE = tuple(f"{pole}_aside" for pole in POLES)
#: What places an electrode, besides its distance along the line.
BEYOND = (*DEPTHS, *ASIDE)
# Under this part of the voltage of its nearest pair, a measurement
# in boreholes has almost no signal: all the parts cancel.
WEAK = 0.02
_VALUES = (
    "resistance",
    "resistivity",
    "phase",
    "chargeability",
    "error",
    "phase_error",
    "chargeability_error",
)
_LABELS = {
    "resistivity": "Apparent resistivity (ohm.m)",
    "phase": "Minus phase (mrad)",
    "chargeability": "Apparent chargeability (mV/V)",
    "error": "Error (part of the value)",
    "resistance": "Resistance (ohm)",
    "phase_error": "Error of the phase (mrad)",
    "chargeability_error": "Error of the chargeability (mV/V)",
}


@with_docs(SHARED_DOCS)
class ElectricalSurvey:
    """Measurements with four electrodes along a line.

    It is the common input of ERT, IP and SIP. You normally get one
    from :func:`~watex.read_ert` or :func:`~watex.make_survey`.

    Parameters
    ----------
    table : DataFrame
        One row for each measurement. ``a``, ``b``, ``m`` and ``n`` are
        the positions of the electrodes along the line (m). Leave an
        electrode empty (NaN), or its column out, when it is far away.
        Optional columns: ``resistance`` (ohm), ``resistivity``
        (apparent, ohm.m), ``phase`` of the resistivity (mrad,
        negative when the ground is polarized), ``chargeability``
        (mV/V) and ``error`` of the resistance (part of the value:
        0.03 is 3%%), ``phase_error`` (mrad) and
        ``chargeability_error`` (mV/V). What the instrument
        says is kept too: ``current`` (mA), ``voltage`` and ``sp``
        (mV), ``deviation`` of the repeats (%%), ``stack``,
        ``contact`` (kohm) and ``date``, and each window of the IP
        decay, such as ``decay_60_100`` from 60 to 100 ms (mV/V).
        For electrodes in boreholes, ``a_depth``, ``b_depth``,
        ``m_depth`` and ``n_depth`` are their depths under the ground
        (m). Without them, the electrodes are on the ground.
        For electrodes beside the line, ``a_aside``, ``b_aside``,
        ``m_aside`` and ``n_aside`` are their distances from it (m),
        negative on the other side.
    topography : DataFrame, optional
        ``x`` and ``elevation`` of points of the ground (m). It is
        flat by default.

    Attributes
    ----------
    electrodes : DataFrame
        ``x`` and ``elevation`` of each electrode, and its ``depth``
        under the ground if some are in boreholes, and its distance
        ``aside`` if some are beside the line.
    topography : DataFrame
        ``x`` and ``elevation`` of the ground, also between and around
        the electrodes.
    data : DataFrame
        The measurements. ``a``, ``b``, ``m`` and ``n`` are rows of
        ``electrodes``, or -1 for a far electrode.
    frequency : float or None
        Frequency of the current (Hz), if the file gives it.
    known : dict
        What a file of Res2dinv says of the ground: ``zones`` and
        ``borders``, as in :class:`~watex.SectionSettings`, and
        ``water`` over the electrodes. The inversion uses them. Empty
        it to leave them out.
    coordinates : DataFrame or None
        ``x`` along the line of some points, with their ``longitude``
        and ``latitude``, or ``easting`` and ``northing``, if the file
        gives them.
    water : Water or None
        The water over the electrodes, from :meth:`with_water` or from
        a file of Res2dinv.
    buried, beside : bool
        Whether some electrodes are in boreholes, or beside the line.
    depth, aside : ndarray
        Depth of each electrode under the ground, and its distance
        from the line (m).
    spacing : float
        Usual distance between two neighbors (m).
    log : list of str
        What WATex decided when it read the data.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.survey import ElectricalSurvey
    >>> table = pd.DataFrame(
    ...     {"a": [0], "m": [10], "n": [20], "resistance": [0.8]}
    ... )
    >>> survey = ElectricalSurvey(table)
    >>> survey.geometric_factor.round(1)
    array([125.7])
    >>> survey.data["resistivity"].round(1).tolist()
    [100.5]
    """

    # A survey that was stored before watex 2.3 has none of its own.
    known: dict[str, Any] = MappingProxyType({})
    coordinates: pd.DataFrame | None = None

    def __init__(
        self,
        table: pd.DataFrame,
        topography: pd.DataFrame | None = None,
    ) -> None:
        self.log: list[str] = []
        self.frequency: float | None = None
        self.known = {}
        self.coordinates = None
        self._place(table)
        for name in _VALUES:
            if name in table:
                self.data[name] = check_series(
                    table[name], name, positive=name.endswith("error")
                )
        for name, column in find_operation(_as_columns(table)).items():
            self.data[name] = column.to_numpy()
        self.topography = self.electrodes
        if self.buried or self.beside:
            self.topography = pd.DataFrame(
                {"x": self.stations, "elevation": 0.0}
            )
        if topography is not None:
            self._set_topography(topography)
        self._complete()

    def _place(self, table: pd.DataFrame) -> None:
        """Find the electrodes, and number them in the data."""
        places = _places(table)
        under = _depths(table)
        aside = _read_aside(table)
        _check_apart(places, under, aside)
        if under.any() or aside.any():
            self.electrodes, rows = _number(places, under, aside)
        else:
            x = np.unique(places[np.isfinite(places)])
            rows = np.searchsorted(x, places)
            rows[np.isnan(places)] = FAR
            self.electrodes = pd.DataFrame({"x": x, "elevation": 0.0})
        self.data = pd.DataFrame(rows, columns=list(POLES))

    def _set_topography(self, topography: pd.DataFrame) -> None:
        ground = check_ground(topography)
        x, z = ground["x"].to_numpy(), ground["elevation"].to_numpy()
        known = self.electrodes["x"]
        if known.min() < x[0] or known.max() > x[-1]:
            self.log.append(
                f"The topography goes from {x[0]:g} to {x[-1]:g} m "
                "and does not reach all the electrodes. Its ends "
                "were extended flat."
            )
        self.electrodes["elevation"] = np.interp(known, x, z)
        if self.buried:
            self.electrodes["elevation"] -= self.electrodes["depth"]
        self.topography = ground

    def _complete(self) -> None:
        """Add resistance or resistivity when only one is known."""
        factor = self.geometric_factor
        if not np.isfinite(factor).all():
            row = int(np.flatnonzero(~np.isfinite(factor))[0])
            raise SurveyError(
                f"Measurement {row} can not have a voltage: M and N "
                "are at the same distance from the current. Remove it."
            )
        if "resistance" in self.data:
            if "resistivity" not in self.data:
                self.data["resistivity"] = (
                    self.data["resistance"] * factor
                )
        elif "resistivity" in self.data:
            self.data["resistance"] = self.data["resistivity"] / factor

    @property
    def buried(self) -> bool:
        """Whether some electrodes are in boreholes."""
        return "depth" in self.electrodes

    @property
    def depth(self) -> NDArray[np.float64]:
        """Depth of each electrode under the ground (m)."""
        if self.buried:
            return self.electrodes["depth"].to_numpy()
        return np.zeros(len(self.electrodes))

    @property
    def beside(self) -> bool:
        """Whether some electrodes are beside the line."""
        return "aside" in self.electrodes

    @property
    def aside(self) -> NDArray[np.float64]:
        """Distance of each electrode from the line (m)."""
        if self.beside:
            return self.electrodes["aside"].to_numpy()
        return np.zeros(len(self.electrodes))

    @property
    def stations(self) -> NDArray[np.float64]:
        """Distances along the line that have electrodes (m).

        In increasing order. A borehole counts once.
        """
        x = self.electrodes["x"].to_numpy()
        return np.unique(x) if self.buried or self.beside else x

    @property
    def spacing(self) -> float:
        """Usual distance between two neighbors (m)."""
        if not self.buried:
            return float(np.median(np.diff(self.stations)))
        return float(np.median(self._nearest()))

    def _nearest(self) -> NDArray[np.float64]:
        """Return the distance of each electrode to the nearest.

        It is measured in the vertical plane of the line.
        """
        place = self.electrodes[["x", "elevation"]].to_numpy()
        place = np.unique(place, axis=0)
        return cKDTree(place).query(place, k=2)[0][:, 1]

    @property
    def water(self) -> Water | None:
        """Water over the electrodes, or None. See ``with_water``."""
        return self.known.get("water")

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        x = self.electrodes["x"]
        return (
            f"ElectricalSurvey({len(self)} measurements, {len(x)} "
            f"electrodes from {x.min():g} to {x.max():g} m)"
        )

    @property
    def arrays(self) -> dict[str, int]:
        """Names of the electrode arrays, with their measurements.

        They are recognized from the places of the electrodes, so
        nothing has to be declared.

        Examples
        --------
        >>> import watex as wx
        >>> wx.make_survey("wenner", n_electrodes=10).arrays
        {'Wenner': 12}
        """
        x = np.append(self.electrodes["x"].to_numpy(), np.nan)
        rows = self.data[list(POLES)].to_numpy()
        names = np.full(len(self), "borehole", dtype=object)
        under = np.append(self.depth, 0.0)[rows].any(axis=1)
        aside = np.append(self.aside, np.nan)[rows]
        aside = np.nanmax(aside, axis=1) > np.nanmin(aside, axis=1)
        names[aside & ~under] = "beside the line"
        usual = ~(under | aside)
        if usual.any():
            names[usual] = name_arrays(x[rows[usual]])
        return {
            str(name): int(count)
            for name, count in pd.Series(names).value_counts().items()
        }

    @property
    def geometric_factor(self) -> NDArray[np.float64]:
        """Apparent resistivity for a resistance of 1 ohm (m).

        It is exact on flat ground, also for electrodes in boreholes,
        because the surface acts like a mirror. With topography, it
        uses the straight distances between electrodes, and
        :class:`~watex.forward.Ground2D` corrects the rest.
        """
        total = np.zeros(len(self))
        for sign, _, distance in self._pairs():
            total += sign / distance
        with np.errstate(divide="ignore"):
            factor = 2 * np.pi / total
        nearest = np.min([d for *_, d in self._pairs()], axis=0)
        factor[np.abs(total) * nearest < 1e-9] = np.inf
        return factor

    @property
    def signal(self) -> NDArray[np.float64]:
        """Voltage over a uniform ground, against its nearest pair.

        About 1 for an array whose electrodes A and M are close, and 0
        where the voltages of the electrodes cancel each other. Such
        places are usual between two boreholes.
        """
        pairs = self._pairs()
        total = sum(sign / distance for sign, _, distance in pairs)
        nearest = np.min([d for *_, d in pairs], axis=0)
        return np.abs(total) * nearest

    def _points(self) -> NDArray[np.float64]:
        """Return the place of each electrode in three dimensions."""
        place = self.electrodes[["x", "elevation"]].to_numpy()
        return np.column_stack([place, self.aside])

    def _pairs(self) -> list[tuple[int, str, NDArray]]:
        """Return sign, names and distance of the four pairs.

        For electrodes in boreholes, it is the distance that gives the
        same voltage on the ground.
        """
        place = self._points()
        under = self.depth
        out = []
        for current, potential, sign in (
            ("a", "m", 1),
            ("a", "n", -1),
            ("b", "m", -1),
            ("b", "n", 1),
        ):
            i, j = self.data[current], self.data[potential]
            gap = np.linalg.norm(place[i] - place[j], axis=1)
            if self.buried:
                # The other one is seen in the mirror of the surface.
                image = np.sqrt(gap**2 + 4 * under[i] * under[j])
                gap = 2 * gap * image / (gap + image)
            far = (i == FAR) | (j == FAR)
            out.append((sign, current + potential, gap))
            gap[far] = np.inf
        return out

    def pseudo_position(self) -> pd.DataFrame:
        """Return where to draw each measurement.

        Returns
        -------
        DataFrame
            ``x``, between the current and the potential electrodes,
            and ``depth``: in a uniform ground, half of the signal
            comes from above it. With an electrode in a borehole, it
            is the mean depth of the electrodes.
        """
        x = np.append(self.electrodes["x"].to_numpy(), np.nan)
        rows = self.data[list(POLES)].to_numpy()
        place = x[rows]
        middle = (
            np.nanmean(place[:, :2], axis=1)
            + np.nanmean(place[:, 2:], axis=1)
        ) / 2
        depth = find_middle_depth(
            [(s, d) for s, _, d in self._pairs()],
            np.ptp(x[:-1]) + self.depth.max(),
        )
        if self.buried:
            deep = np.append(self.depth, np.nan)[rows]
            deep = np.nanmean(deep, axis=1)
            depth = np.where(deep > 0, deep, depth)
        return pd.DataFrame({"x": middle, "depth": depth})

    def select(self, rows: ArrayLike) -> ElectricalSurvey:
        """Return a survey with some of the measurements.

        Parameters
        ----------
        rows : array-like
            True for each measurement to keep, or their positions.
        """
        return self._with(self.data.iloc[np.asarray(rows)])

    def independent(self) -> ElectricalSurvey:
        """Return a survey without the measurements that repeat others.

        For the same current, the voltage between M1 and M3 is the sum
        of M1 to M2 and M2 to M3. Large files often hold all of them.
        The measurements that are kept have a dipole MN of about one
        sixth of its distance to the current, which is a good balance
        between detail and signal.
        """
        return self.select(self._independent_rows())

    def _independent_rows(self) -> NDArray[np.intp]:
        rows = self.data[list(POLES)].to_numpy()
        gaps = np.array([d for *_, d in self._pairs()])
        away = gaps.min(axis=0)
        place = np.vstack([self._points(), [np.inf, 0.0, 0.0]])
        dipole = place[rows[:, 2]] - place[rows[:, 3]]
        dipole = np.linalg.norm(dipole, axis=1)
        with np.errstate(divide="ignore"):
            rank = np.abs(np.log(6 * dipole / away))
        joined: dict[tuple[int, int, int], int] = {}

        def root(a: int, b: int, m: int) -> int:
            while joined.get((a, b, m), m) != m:
                m = joined[a, b, m]
            return m

        keep = []
        for i in np.argsort(rank, kind="stable"):
            a, b, m, n = rows[i]
            first, last = root(a, b, m), root(a, b, n)
            if first != last:
                joined[a, b, first] = last
                keep.append(i)
        return np.sort(keep)

    def with_data(self, **values: ArrayLike) -> ElectricalSurvey:
        """Return a survey with other values, such as ``phase``."""
        for name in values:
            check_option(name, _VALUES, "values")
        data = self.data
        if {"resistance", "resistivity"} & set(values):
            data = data.drop(
                columns=["resistance", "resistivity"], errors="ignore"
            )
        return self._with(data.assign(**values))

    @validate_params(
        {
            "along_ground": YES_NO,
        }
    )
    def with_topography(
        self, topography: pd.DataFrame, *, along_ground: bool = False
    ) -> ElectricalSurvey:
        """Return the same measurements on another ground.

        The voltages and the currents were measured, so the
        resistances do not change. The apparent resistivities do.

        Parameters
        ----------
        topography : DataFrame
            ``x`` and ``elevation`` of points of the ground (m).
        along_ground : bool, default=False
            True if the distances of the electrodes and of the points
            were measured on the slope, with a tape. They are changed
            into horizontal ones.

        Examples
        --------
        >>> import pandas as pd
        >>> import watex as wx
        >>> plan = wx.make_survey("wenner", n_electrodes=8)
        >>> hill = pd.DataFrame({"x": [0, 35], "elevation": [0, 21]})
        >>> plan.with_topography(hill, along_ground=True)
        ElectricalSurvey(7 measurements, 8 electrodes from 0 to 28 m)
        """
        table, known = self.to_frame(), self.known
        if along_ground:
            topography, move = flatten(topography)
            for name in POLES:
                table[name] = move(table[name])
            known = move_known(known, move)
        if "resistance" in table:
            table = table.drop(columns="resistivity", errors="ignore")
        new = ElectricalSurvey(table, topography)
        # What was said about the ground before is not true any more.
        new.log[:0] = [
            note
            for note in self.log
            if not note.startswith("The topography goes")
        ]
        new.frequency = self.frequency
        new.known, new.coordinates = known, self.coordinates
        return new

    @validate_params(
        {
            "resistivity": POSITIVE,
            "level": [*NUMBER, None],
            "depth": [*POSITIVE, None],
        }
    )
    def with_water(
        self,
        resistivity: float,
        *,
        level: float | None = None,
        depth: float | None = None,
        x: tuple[float, float] | None = None,
    ) -> ElectricalSurvey:
        """Return the same line with water over its electrodes.

        For electrodes that lie on the bottom of a river, a lake or
        the sea. The topography is then the bottom, and the electrodes
        above the level of the water are on dry ground, as on the two
        sides of a river. Electrodes that float are on the surface:
        do not use this for them.

        Parameters
        ----------
        resistivity : float
            Resistivity of the water (ohm.m). Measure it: a
            conductive water changes the section much.
        level : float, optional
            Elevation of the surface of the water (m), as in the
            topography.
        depth : float, optional
            Depth of the water (m) over a flat bottom, in the place of
            ``level``.
        x : tuple of float, optional
            Left and right ends of the water (m), where dry ground
            behind a dyke is lower than the water.

        Returns
        -------
        ElectricalSurvey
            :class:`~watex.ERT`, :class:`~watex.IP` and
            :class:`~watex.Ground2D` then count the water.

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_survey("wenner", n_electrodes=16)
        >>> lake = plan.with_water(20, depth=3)
        >>> lake.water
        Water(resistivity=20.0, level=3.0, x=None)
        """
        if (level is None) == (depth is None):
            raise SurveyError(
                "Give the `level` of the water, or its `depth`."
            )
        height = self.topography["elevation"]
        if depth is not None:
            if np.ptp(height):
                raise SurveyError(
                    "The bottom is not flat, so the water has no "
                    "single `depth`. Give its `level`."
                )
            level = float(height.iloc[0]) + depth
        if x is not None:
            x = float(x[0]), float(x[1])
        water = Water(float(resistivity), float(level), x)
        place = self.electrodes.assign(
            elevation=self.electrodes["elevation"] + self.depth
        )
        if not water.depth(place["x"], place["elevation"]).any():
            raise SurveyError(
                f"No electrode is below {level:g} m, the level of the "
                "water. The elevations go from "
                f"{place['elevation'].min():g} to "
                f"{place['elevation'].max():g} m."
            )
        new = self._with(self.data)
        new.known = {**self.known, "water": water}
        return new

    def with_electrodes(
        self, places: pd.DataFrame
    ) -> ElectricalSurvey:
        """Return the same measurements at the surveyed places.

        On a slope, the electrodes are never exactly at the distances
        of the instrument. The voltages and the currents were
        measured, so the resistances do not change. The apparent
        resistivities do.

        Parameters
        ----------
        places : DataFrame
            One row for each electrode, in the order of the line, with
            ``easting`` and ``northing``, or ``x`` along the line, and
            ``elevation`` (m) if it is known. With the coordinates,
            the distances are horizontal and follow the electrodes,
            and the first one is at 0 m.

        Examples
        --------
        >>> import pandas as pd
        >>> import watex as wx
        >>> plan = wx.make_survey("wenner", n_electrodes=5, spacing=2)
        >>> places = pd.DataFrame(
        ...     {
        ...         "easting": [0, 1.2, 2.4, 3.6, 4.8],
        ...         "northing": [0, 1.6, 3.2, 4.8, 6.4],
        ...         "elevation": [50, 51, 52, 52, 53],
        ...     }
        ... )
        >>> plan.with_electrodes(places).electrodes
             x  elevation
        0  0.0       50.0
        1  2.0       51.0
        2  4.0       52.0
        3  6.0       52.0
        4  8.0       53.0
        """
        if self.buried or self.beside:
            raise SurveyError(
                "Some electrodes are in boreholes or beside the "
                "line, so `places` can not give one row for each. "
                "Write the distances in the table of the survey."
            )
        names = ["x", "easting", "northing", "elevation"]
        found, _ = find_columns(places, [], names)
        count = len(self.electrodes)
        if len(places) != count:
            raise SurveyError(
                f"`places` has {len(places)} rows, and the line has "
                f"{count} electrodes. Give one row for each electrode "
                "that measured."
            )
        columns = {
            name: check_series(places[column], name)
            for name, column in found.items()
        }
        if {"easting", "northing"} <= set(columns):
            steps = np.hypot(
                np.diff(columns["easting"]),
                np.diff(columns["northing"]),
            )
            if (steps <= 0).any():
                i = int(np.flatnonzero(steps <= 0)[0])
                raise SurveyError(
                    f"Electrodes {i + 1} and {i + 2} are at the same "
                    "place."
                )
            x = np.append(0, np.cumsum(steps))
        elif "x" in columns:
            x = check_series(columns["x"], "x", increasing=True)
        else:
            raise SurveyError(
                "`places` needs `easting` and `northing`, or `x`."
            )
        table = self.to_frame()
        far = np.append(x, np.nan)
        for name in POLES:
            table[name] = far[self.data[name]]
        if "resistance" in table:
            table = table.drop(columns="resistivity", errors="ignore")
        height = columns.get("elevation", self.electrodes["elevation"])
        new = ElectricalSurvey(
            table, pd.DataFrame({"x": x, "elevation": height})
        )
        new.frequency = self.frequency
        before = self.electrodes["x"].to_numpy()

        def move(places: NDArray) -> NDArray:
            # The same way outside of the line as at its ends.
            return np.interp(places, before, x) + (
                places - np.clip(places, before[0], before[-1])
            )

        new.known = move_known(self.known, move)
        moved = np.abs(
            x - x[0] - self.electrodes["x"] + self.electrodes["x"][0]
        )
        new.log = [
            *self.log,
            f"The electrodes are at their surveyed places, up to "
            f"{moved.max():.1f} m from the distances of the file.",
        ]
        return new

    def _with(self, data: pd.DataFrame) -> ElectricalSurvey:
        new = object.__new__(ElectricalSurvey)
        new.electrodes = self.electrodes.copy()
        new.topography = self.topography.copy()
        new.data = data.reset_index(drop=True)
        new.log = list(self.log)
        new.frequency = self.frequency
        new.known, new.coordinates = self.known, self.coordinates
        new._complete()
        return new

    def to_frame(self) -> pd.DataFrame:
        """Return the measurements with positions in metres."""
        x = np.append(self.electrodes["x"].to_numpy(), np.nan)
        out = self.data.copy()
        for name in POLES:
            out[name] = x[self.data[name]]
        if self.buried:
            under = np.append(self.depth, np.nan)
            for name, column in zip(POLES, DEPTHS, strict=True):
                out[column] = under[self.data[name]]
        if self.beside:
            aside = np.append(self.aside, np.nan)
            for name, column in zip(POLES, ASIDE, strict=True):
                out[column] = aside[self.data[name]]
        return out

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "resistivity",
        ax: Axes | None = None,
        *,
        style: str = "contours",
        levels: ArrayLike | None = None,
    ) -> Axes:
        """Draw the pseudosection.

        It shows the measurements, not the true ground.

        Parameters
        ----------
        kind : str, default="resistivity"
            Column of ``data`` to draw.
        %(ax)s
        style : {"contours", "points"}, default="contours"
            Colored zones, or one point for each measurement.
        %(levels)s

        Returns
        -------
        matplotlib Axes
        """
        from ..plotting import new_axes, plot_section, section_levels

        check_option(
            kind, [n for n in _VALUES if n in self.data], "kind"
        )
        check_option(style, ("contours", "points"), "style")
        values = self.data[kind].to_numpy()
        if kind == "phase":
            values = -values
        if levels is None:
            levels = section_levels(
                values, log=kind not in ("phase", "chargeability")
            )
        place = self.pseudo_position()
        return plot_section(
            new_axes(ax, (10, 3.4)),
            place["x"].to_numpy(),
            place["depth"].to_numpy(),
            values,
            levels,
            label=_LABELS[kind],
            title="Measured pseudosection",
            electrodes=self.stations,
            depth_name="Pseudo-depth (m)",
            # Those of boreholes are too many at one place for zones.
            points=style == "points" or self.buried,
        )


def find_middle_depth(
    pairs: list[tuple[int, NDArray]], size: float
) -> NDArray[np.float64]:
    """Return the depth above which half of the signal comes.

    Parameters
    ----------
    pairs : list of (int, ndarray)
        Sign and distance of each pair of a current and a potential
        electrode, for all the measurements.
    size : float
        Length of the survey (m).
    """
    total = sum(s / d for s, d in pairs)

    def above(depth: NDArray) -> NDArray:
        deep = sum(s / np.sqrt(d**2 + 4 * depth**2) for s, d in pairs)
        return 1 - deep / total

    low = np.zeros(len(total))
    high = np.full(len(total), 2 * size)
    for _ in range(50):
        depth = (low + high) / 2
        less = above(depth) < 0.5
        low, high = (
            np.where(less, depth, low),
            np.where(less, high, depth),
        )
    return depth


def find_null(table: pd.DataFrame) -> NDArray[np.bool_]:
    """Tell which measurements can not have a voltage."""
    survey = object.__new__(ElectricalSurvey)
    survey._place(table)
    return survey.signal < 1e-6


def _places(table: pd.DataFrame) -> NDArray[np.float64]:
    """Return the positions of a, b, m and n, and check them."""
    table = _as_columns(table)
    missing = {"a", "m"} - set(table)
    if missing:
        raise SurveyError(
            f"Column {missing.pop()!r} not found. A survey needs the "
            "positions of a and m, and of b and n if they are near."
        )
    if table.empty:
        raise SurveyError("The survey has no measurement.")
    places = np.column_stack(
        [
            table[name].to_numpy(dtype=float)
            if name in table
            else np.full(len(table), np.nan)
            for name in POLES
        ]
    )
    if np.isnan(places[:, [0, 2]]).any():
        raise SurveyError(
            "Each measurement needs a and m. If only one current "
            "electrode is near, call it a."
        )
    return places


def _depths(table: pd.DataFrame) -> NDArray[np.float64]:
    """Return the depths of a, b, m and n, 0 on the ground."""
    table = _as_columns(table)
    out = np.zeros((len(table), 4))
    for i, name in enumerate(DEPTHS):
        if name in table:
            values = table[name].to_numpy(dtype=float)
            out[:, i] = np.where(np.isnan(values), 0.0, values)
    if (out < 0).any() or not np.isfinite(out).all():
        raise SurveyError(
            "The depths of the electrodes must be 0 on the ground, "
            "and more than 0 in a borehole."
        )
    return out


def _read_aside(table: pd.DataFrame) -> NDArray[np.float64]:
    """Return the distances of a, b, m and n from the line."""
    table = _as_columns(table)
    out = np.zeros((len(table), 4))
    for i, name in enumerate(ASIDE):
        if name in table:
            values = table[name].to_numpy(dtype=float)
            out[:, i] = np.where(np.isnan(values), 0.0, values)
    if not np.isfinite(out).all():
        raise SurveyError(
            "The distances of the electrodes from the line must be "
            "numbers."
        )
    return out


def _check_apart(
    places: NDArray, under: NDArray, aside: NDArray
) -> None:
    """Refuse two electrodes at one place."""
    for i in range(4):
        for j in range(i):
            same = places[:, i] == places[:, j]
            same &= under[:, i] == under[:, j]
            same &= aside[:, i] == aside[:, j]
            if same.any():
                row = int(np.flatnonzero(same)[0])
                deep = under[row, i]
                raise SurveyError(
                    f"Measurement {row} has two electrodes at "
                    f"{places[row, i]:g} m"
                    + (f", {deep:g} m deep." if deep else ".")
                )


def _number(
    places: NDArray, under: NDArray, aside: NDArray
) -> tuple[pd.DataFrame, NDArray]:
    """Return electrodes that are not all on a line on the ground."""
    near = np.isfinite(places)
    # A depth such as 0.1 + 0.2 is the one of 0.3.
    points = np.column_stack(
        [places[near], under[near], aside[near]]
    ).round(6)
    each, number = np.unique(points, axis=0, return_inverse=True)
    rows = np.full(places.shape, FAR)
    rows[near] = number.ravel()
    table = pd.DataFrame({"x": each[:, 0]})
    table["elevation"] = 0 - each[:, 1]
    if under.any():
        table["depth"] = each[:, 1]
    if aside.any():
        table["aside"] = each[:, 2]
    return table, rows


def _as_columns(table: Any) -> pd.DataFrame:
    if isinstance(table, Mapping):
        return pd.DataFrame(table)
    if not isinstance(table, pd.DataFrame):
        raise SurveyError(
            "Give a DataFrame with the columns a, b, m and n, not an "
            f"object of type {type(table).__name__}."
        )
    return table
