from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import YES_NO, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import check_option, check_series
from ._ground import check_ground, flatten
from ._names import name_arrays

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Current goes in at A and out at B. The voltage is M minus N.
POLES = ("a", "b", "m", "n")
FAR = -1
_VALUES = (
    "resistance",
    "resistivity",
    "phase",
    "chargeability",
    "error",
    "phase_error",
)
_LABELS = {
    "resistivity": "Apparent resistivity (ohm.m)",
    "phase": "Minus phase (mrad)",
    "chargeability": "Apparent chargeability (mV/V)",
    "error": "Error (part of the value)",
    "resistance": "Resistance (ohm)",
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
        0.03 is 3%%) and ``phase_error`` (mrad).
    topography : DataFrame, optional
        ``x`` and ``elevation`` of points of the ground (m). It is
        flat by default.

    Attributes
    ----------
    electrodes : DataFrame
        ``x`` and ``elevation`` of each electrode.
    topography : DataFrame
        ``x`` and ``elevation`` of the ground, also between and around
        the electrodes.
    data : DataFrame
        The measurements. ``a``, ``b``, ``m`` and ``n`` are rows of
        ``electrodes``, or -1 for a far electrode.
    frequency : float or None
        Frequency of the current (Hz), if the file gives it.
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

    def __init__(
        self,
        table: pd.DataFrame,
        topography: pd.DataFrame | None = None,
    ) -> None:
        self.log: list[str] = []
        self.frequency: float | None = None
        places = _places(table)
        x = np.unique(places[np.isfinite(places)])
        rows = np.searchsorted(x, places)
        rows[np.isnan(places)] = FAR
        self.electrodes = pd.DataFrame({"x": x, "elevation": 0.0})
        self.data = pd.DataFrame(rows, columns=list(POLES))
        for name in _VALUES:
            if name in table:
                self.data[name] = check_series(
                    table[name], name, positive=name.endswith("error")
                )
        self.topography = self.electrodes
        if topography is not None:
            self._set_topography(topography)
        self._complete()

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
        names = name_arrays(x[self.data[list(POLES)].to_numpy()])
        return {
            str(name): int(count)
            for name, count in pd.Series(names).value_counts().items()
        }

    @property
    def geometric_factor(self) -> NDArray[np.float64]:
        """Apparent resistivity for a resistance of 1 ohm (m).

        It is exact on flat ground. With topography, it uses the
        straight distances between electrodes, and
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

    def _pairs(self) -> list[tuple[int, str, NDArray]]:
        """Return sign, names and distance of the four pairs."""
        place = self.electrodes.to_numpy()
        out = []
        for current, potential, sign in (
            ("a", "m", 1),
            ("a", "n", -1),
            ("b", "m", -1),
            ("b", "n", 1),
        ):
            i, j = self.data[current], self.data[potential]
            gap = np.linalg.norm(place[i] - place[j], axis=1)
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
            comes from above it.
        """
        x = np.append(self.electrodes["x"].to_numpy(), np.nan)
        rows = self.data[list(POLES)].to_numpy()
        place = x[rows]
        middle = (
            np.nanmean(place[:, :2], axis=1)
            + np.nanmean(place[:, 2:], axis=1)
        ) / 2
        pairs = self._pairs()
        total = sum(s / d for s, _, d in pairs)

        def above(depth: NDArray) -> NDArray:
            deep = sum(
                s / np.sqrt(d**2 + 4 * depth**2) for s, _, d in pairs
            )
            return 1 - deep / total

        low = np.zeros(len(self))
        high = np.full(len(self), 2 * np.ptp(x[:-1]))
        for _ in range(50):
            depth = (low + high) / 2
            less = above(depth) < 0.5
            low, high = (
                np.where(less, depth, low),
                np.where(less, high, depth),
            )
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
        x = np.append(self.electrodes["x"].to_numpy(), np.inf)
        dipole = np.abs(x[rows[:, 2]] - x[rows[:, 3]])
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
        table = self.to_frame()
        if along_ground:
            topography, move = flatten(topography)
            for name in POLES:
                table[name] = move(table[name])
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
        return new

    def _with(self, data: pd.DataFrame) -> ElectricalSurvey:
        new = object.__new__(ElectricalSurvey)
        new.electrodes = self.electrodes.copy()
        new.topography = self.topography.copy()
        new.data = data.reset_index(drop=True)
        new.log = list(self.log)
        new.frequency = self.frequency
        new._complete()
        return new

    def to_frame(self) -> pd.DataFrame:
        """Return the measurements with positions in metres."""
        x = np.append(self.electrodes["x"].to_numpy(), np.nan)
        out = self.data.copy()
        for name in POLES:
            out[name] = x[self.data[name]]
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
            electrodes=self.electrodes["x"].to_numpy(),
            depth_name="Pseudo-depth (m)",
            points=style == "points",
        )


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
    for i in range(4):
        for j in range(i):
            same = np.flatnonzero(places[:, i] == places[:, j])
            if same.size:
                raise SurveyError(
                    f"Measurement {same[0]} has two electrodes at "
                    f"{places[same[0], i]:g} m."
                )
    return places


def _as_columns(table: Any) -> pd.DataFrame:
    if isinstance(table, Mapping):
        return pd.DataFrame(table)
    if not isinstance(table, pd.DataFrame):
        raise SurveyError(
            "Give a DataFrame with the columns a, b, m and n, not an "
            f"object of type {type(table).__name__}."
        )
    return table
