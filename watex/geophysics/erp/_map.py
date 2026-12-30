from __future__ import annotations

from collections.abc import Iterable, Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ...api.docs import SHARED_DOCS
from ...api.registry import register
from ...api.typing import SurveyLike
from ...base import BaseSurveyModel
from ...compat.sklearn import (
    COUNT,
    NOT_NEGATIVE,
    POSITIVE,
    SEED,
    Interval,
    whole_from,
)
from ...decorators import with_docs
from ...exceptions import SurveyError, ValidationError
from ...io import read_gradient
from ...utils.geo import bearing, to_utm
from ...utils.validation import check_option
from ._axes import find_axes, smooth_line
from ._shapes import read_shapes

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: Name of each kind of axis: the column, and -1 for its lows.
KINDS = {
    "conductive": ("resistivity", -1),
    "resistive": ("resistivity", 1),
    "polarizable": ("chargeability", 1),
    "weakly polarizable": ("chargeability", -1),
}
_BUFFER = 50.0
# Smoothing, in distances between two stations.
_SMOOTH = 2


@register(
    "erp.map",
    summary="Conductive axes and drilling points on a map of lines",
    status="experimental",
    assumptions=(
        "Parallel lines, named by their distance. An axis crosses "
        "each line once and continues on the next line. A conductive "
        "axis can be a fracture zone, but also clay or a valley."
    ),
)
@with_docs(SHARED_DOCS)
class ResistivityMap(BaseSurveyModel):
    """Find the axes of a map of parallel lines, and where to drill.

    A fracture zone crosses several lines, and a bad reading or a
    small pocket of clay does not. WATex finds the lows and the highs
    of each line, and joins those that continue on the next lines.

    Parameters
    ----------
    smooth : float, optional
        Smoothing along the lines, in metres. By default, twice the
        distance between two stations. A larger value keeps only the
        wide zones, and 0 keeps the readings.
    min_contrast : float, default=1.1
        Smallest ratio between an axis and its sides, on the smooth
        lines. The default leaves out changes below 10 percent.
    reach : float, default=1.0
        How far an axis may move along the lines, in metres for each
        metre between two lines. With 1, it can turn up to 45 degrees
        from the direction across the lines.
    min_lines : int, default=3
        Smallest number of lines that an axis crosses.
    constraints : sequence of (line, station) or dict, optional
        Places where drilling is not possible. A dict also gives the
        reason: ``{(100, 40): "cemetery"}``.
    buffer : float, optional
        Distance kept around each constraint, in metres. By default,
        50 m.
    n_random : int, default=300
        Number of random maps that give the chance of each axis.
    random_state : int, RandomState or None, default=0
        Seed of the random maps.
    %(verbose)s

    Attributes
    ----------
    line_, station_ : float
        First place to check: the best point of the strongest
        conductive axis. ``nan`` if there is no such axis.
    resistivity_ : float
        Smooth resistivity at this place (ohm.m).
    n_axes_ : int
        Number of conductive axes.
    axes_ : DataFrame
        One row for each axis, the strongest first in each kind:
        ``kind``, ``n_lines``, ``first_line``, ``last_line``,
        ``contrast``, ``chance``, ``length`` and ``direction``. The
        contrast is the usual ratio between the axis and its sides.
        The chance is the part of random maps with an axis as strong.
        The direction goes from 0 to 180 degrees, clockwise from the
        north, and needs coordinates.
    points_ : DataFrame
        The place where each axis crosses each line. ``at_end`` is
        True at the end of a line, where the axis can be larger
        outside the map.
    sites_ : DataFrame
        One place to drill for each conductive axis. With a
        chargeability, ``polarization`` is "low", "medium" or "high"
        in the range of the map, and a place with "high" is only taken
        when the axis has no other.
    anomalies_ : DataFrame
        Every conductive anomaly of every line, read as
        :meth:`ResistivityProfiling.interpret` does: ``shape``,
        ``type``, limits and contrast. ``place`` is the station of the
        low, or of the step for a contact. ``family`` says what the
        shape can be: "narrow low" (V, W), "wide low" (U, H),
        "contact" (C, K) or "broken high" (M), and "end of line" if
        the line stops too near to know. ``group`` is the number
        of the anomalies that continue together, -1 for one alone.
    shapes_ : DataFrame
        One row for each group: its usual family, shape and type,
        ``n_lines``, the ``agreement``, which is the part of its lines
        that have this family, and the ``chance``, the part of random
        maps where as many lines follow each other.
    data_ : DataFrame
        The survey, with the smooth values.
    fit_log_ : list of str
        What WATex decided, such as a renamed column.

    See Also
    --------
    ResistivityProfiling : The anomaly of one line.
    watex.io.read_gradient : Read the file of such a survey.

    Notes
    -----
    A chance of 0.05 means that 5 of 100 maps without any structure
    have an axis as strong. It says nothing about water. With a chance
    above 0.2, check the place with a sounding or a new line first.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> line, station = np.meshgrid(
    ...     np.arange(0, 600, 100), np.arange(0, 500, 20)
    ... )
    >>> survey = pd.DataFrame(
    ...     {"line": line.ravel(), "station": station.ravel()}
    ... )
    >>> middle = 200 + 0.2 * survey["line"]
    >>> away = (survey["station"] - middle) / 40
    >>> survey["resistivity"] = 2000 / (1 + 3 * np.exp(-(away**2)))
    >>> model = wx.ResistivityMap().fit(survey)
    >>> model.n_axes_
    1
    >>> model.axes_[["kind", "n_lines"]].head(1)
             kind  n_lines
    0  conductive        6
    """

    _kind = "Map of parallel lines"
    _reader = staticmethod(read_gradient)
    _results = {
        "line": "m",
        "station": "m",
        "resistivity": "ohm.m",
        "n_axes": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "smooth": [*NOT_NEGATIVE, None],
        "min_contrast": [Interval(Real, 1, None, closed="left")],
        "reach": POSITIVE,
        "min_lines": [whole_from(2)],
        "constraints": "no_validation",
        "buffer": [*NOT_NEGATIVE, None],
        "n_random": COUNT,
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        smooth: float | None = None,
        min_contrast: float = 1.1,
        reach: float = 1.0,
        min_lines: int = 3,
        constraints: Iterable[tuple[float, float]]
        | Mapping[tuple[float, float], str]
        | None = None,
        buffer: float | None = None,
        n_random: int = 300,
        random_state: int | np.random.RandomState | None = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.smooth = smooth
        self.min_contrast = min_contrast
        self.reach = reach
        self.min_lines = min_lines
        self.constraints = constraints
        self.buffer = buffer
        self.n_random = n_random
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        ab: float | None = None,
        mn: float | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> ResistivityMap:
        """Find the axes and the places to drill.

        Parameters
        ----------
        %(data_survey)s
            It needs ``line``, ``station`` and ``resistivity``, and
            can have ``chargeability`` and coordinates.
        ab, mn : float, optional
            Distances AB and MN of a gradient survey (m), to compute
            the resistivity from ``voltage`` and ``current``.
        %(columns)s
        %(sheet)s

        Returns
        -------
        ResistivityMap
            The fitted object.
        """
        frame = read_gradient(
            data, ab=ab, mn=mn, columns=columns, sheet=sheet
        )
        log = list(frame.attrs["log"])
        frame, groups = _split(frame, log)
        if len(groups) < self.min_lines:
            raise SurveyError(
                f"The map has {len(groups)} line(s) with enough "
                f"stations, and `min_lines` is {self.min_lines}. For "
                "one line, use ResistivityProfiling."
            )
        step = float(
            np.median(
                np.concatenate(
                    [
                        np.diff(frame["station"].to_numpy()[g])
                        for g in groups
                    ]
                )
            )
        )
        smooth = _SMOOTH * step if self.smooth is None else self.smooth
        position = frame["line"].to_numpy(float)
        names = [
            n for n in ("resistivity", "chargeability") if n in frame
        ]
        logs = {n: _to_log(frame, n, log) for n in names}
        names = [n for n in names if logs[n] is not None]
        station = frame["station"].to_numpy(float)
        for name in names:
            flat = np.concatenate(
                [
                    smooth_line(station[g], logs[name][g], smooth)
                    for g in groups
                ]
            )
            frame[f"{name}_smooth"] = np.exp(flat)

        rows, points = [], []
        random = np.random.default_rng(_seed(self.random_state))
        for kind, (name, sign) in KINDS.items():
            if name not in names:
                continue
            peaks, found = find_axes(
                [(station[g], sign * logs[name][g]) for g in groups],
                np.array([position[g[0]] for g in groups]),
                width=smooth,
                smallest=np.log(self.min_contrast),
                reach=self.reach,
                min_lines=self.min_lines,
                n_random=self.n_random,
                random=random,
            )
            for axis, chance in found:
                number = len(rows)
                places = [
                    groups[k][
                        np.searchsorted(
                            station[groups[k]], peaks[k].station[i]
                        )
                    ]
                    for k, i in axis.places
                ]
                strength = [
                    peaks[k].strength[i] for k, i in axis.places
                ]
                part = frame.iloc[places].copy()
                part.insert(0, "axis", number)
                part.insert(1, "kind", kind)
                part["contrast"] = np.exp(strength)
                part["at_end"] = [
                    bool(peaks[k].at_end[i]) for k, i in axis.places
                ]
                points.append(part)
                rows.append(
                    {
                        "kind": kind,
                        "n_lines": len(places),
                        "first_line": position[places[0]],
                        "last_line": position[places[-1]],
                        "contrast": float(np.exp(np.mean(strength))),
                        "chance": chance,
                        **_measure(part),
                    }
                )
        columns_ = [
            *("kind", "n_lines", "first_line", "last_line"),
            *("contrast", "chance", "length", "direction"),
        ]
        self.axes_ = pd.DataFrame(rows, columns=columns_)
        self.points_ = (
            pd.concat(points, ignore_index=True)
            if points
            else pd.DataFrame(columns=["axis", "kind", *frame])
        )
        self.data_ = frame
        self.anomalies_, self.shapes_ = read_shapes(
            [
                (
                    position[g[0]],
                    station[g],
                    np.exp(logs["resistivity"][g]),
                )
                for g in groups
            ]
            if "resistivity" in names
            else [],
            reach=self.reach,
            min_lines=self.min_lines,
            n_random=self.n_random,
            random=random,
        )
        self.sites_ = self._choose_sites(log)
        self.n_axes_ = int((self.axes_["kind"] == "conductive").sum())
        best = (
            self.sites_.iloc[0]
            if len(self.sites_)
            else dict.fromkeys(
                ("line", "station", "resistivity"), np.nan
            )
        )
        self.line_ = float(best["line"])
        self.station_ = float(best["station"])
        self.resistivity_ = float(best["resistivity"])
        return self._finish(log)

    def plot(
        self,
        ax: Axes | None = None,
        *,
        kind: str = "surface",
        color: str = "resistivity",
        kinds: Iterable[str] = ("conductive", "polarizable"),
        max_chance: float = 0.2,
        **options: Any,
    ) -> Axes:
        """Draw the map with its axes and the places to drill.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.
        kind : {"surface", "profiles", "shapes", "types"}
            ``"surface"`` fills the map with colors. ``"profiles"``
            draws the readings of each line at its place, as
            :func:`watex.plot_profiles`. ``"shapes"`` and ``"types"``
            write the letter of each anomaly, and join those that
            continue.
        color : {"resistivity", "chargeability"}
            Values to draw, smooth ones for the surface. The shapes
            are always those of the resistivity.
        kinds : sequence of str
            Kinds of axes to draw, among "conductive", "resistive",
            "polarizable" and "weakly polarizable".
        max_chance : float, default=0.2
            An axis, or a group of shapes, with a larger chance is
            drawn with dashes.
        **options
            Options of :func:`watex.plot_map`, such as ``cmap``,
            ``isolines``, or ``crs`` and ``background`` for a
            satellite image. The profiles also take those of
            :func:`watex.plot_profiles`.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_axes, plot_shapes

        self._check_fitted()
        check_option(
            kind, ["surface", "profiles", "shapes", "types"], "kind"
        )
        if kind in ("shapes", "types"):
            return plot_shapes(
                self, ax, kind[:-1], max_chance, options
            )
        return plot_axes(
            self, ax, color, kinds, max_chance, options, kind
        )

    def _choose_sites(self, log: list[str]) -> pd.DataFrame:
        """Take the best free place of each conductive axis."""
        value = (
            "chargeability_smooth"
            if "chargeability_smooth" in self.data_
            else None
        )
        forbidden, _ = _forbidden(self.constraints)
        buffer = _BUFFER if self.buffer is None else self.buffer
        rows = []
        lows = self.points_[self.points_["kind"] == "conductive"]
        for axis, points in lows.groupby("axis"):
            place = points[["line", "station"]].to_numpy(float)
            away = np.linalg.norm(
                place[:, None] - forbidden[None], axis=2
            )
            points = points[(away > buffer).all(axis=1)]
            if points.empty:
                log.append(
                    f"All of axis {axis} is within {buffer:g} m of a "
                    "constraint."
                )
                continue
            if value:
                level = _level(points[value], self.data_[value])
                points = points.assign(polarization=level)
                if (level != "high").any():
                    points = points[level != "high"]
            if points["at_end"].all():
                log.append(
                    f"Axis {axis} is at the end of its lines: extend "
                    "them before you drill."
                )
            else:
                points = points[~points["at_end"].astype(bool)]
            best = points.loc[points["contrast"].idxmax()].copy()
            best["resistivity"] = best["resistivity_smooth"]
            if value:
                best["chargeability"] = best[value]
            best["chance"] = self.axes_.loc[axis, "chance"]
            rows.append(best)
        wanted = [
            *("axis", "line", "station", "resistivity"),
            *("chargeability", "polarization", "contrast", "chance"),
            *("easting", "northing", "longitude", "latitude"),
        ]
        if not rows:
            log.append(
                "No conductive axis can be drilled. Study each line "
                "with ResistivityProfiling."
            )
            return pd.DataFrame(columns=wanted[:4])
        sites = pd.DataFrame(rows).reset_index(drop=True)
        return sites[[n for n in wanted if n in sites]].infer_objects()


def _split(
    frame: pd.DataFrame, log: list[str]
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Sort the survey, and return the rows of each line."""
    line = pd.to_numeric(frame["line"], errors="coerce")
    if line.isna().any():
        raise SurveyError(
            "The lines need numbers: the distance of each line from "
            "the first one, in metres. Replace names such as "
            f"{frame['line'][line.isna()].iloc[0]!r}."
        )
    frame = frame.assign(line=line.astype(float))
    size = frame.groupby("line")["station"].transform("size")
    for name in frame["line"][size < 5].unique():
        log.append(
            f"Line {name:g} was left out: it has fewer than 5 "
            "stations."
        )
    frame = (
        frame[size >= 5]
        .sort_values(["line", "station"])
        .reset_index(drop=True)
    )
    return frame, [
        np.asarray(rows)
        for rows in frame.groupby("line").indices.values()
    ]


def _to_log(
    frame: pd.DataFrame, name: str, log: list[str]
) -> np.ndarray | None:
    """Return the logarithm of a column, or None."""
    values = frame[name].to_numpy(float)
    bad = ~(values > 0)
    if not bad.any():
        return np.log(values)
    if bad.mean() > 0.1:
        log.append(
            f"The {name} was not used: {bad.sum()} of {len(bad)} "
            "readings are zero, negative or missing."
        )
        return None
    good = np.flatnonzero(~bad)
    out = np.interp(np.arange(len(bad)), good, np.log(values[good]))
    log.append(
        f"{bad.sum()} readings of {name} are zero, negative or "
        "missing: their neighbors were used."
    )
    return out


def _seed(state: Any) -> Any:
    if isinstance(state, np.random.RandomState):
        return state.randint(2**31)
    return state


def _measure(points: pd.DataFrame) -> dict[str, float]:
    """Return the length of an axis, and its direction."""
    if "easting" in points:
        x, y = (
            points[n].to_numpy(float) for n in ("easting", "northing")
        )
    elif {"longitude", "latitude"} <= set(points):
        x, y, _ = to_utm(points["latitude"], points["longitude"])
    else:
        x, y = (points[n].to_numpy(float) for n in ("line", "station"))
        length = np.hypot(np.diff(x), np.diff(y)).sum()
        return {"length": float(length), "direction": np.nan}
    return {
        "length": float(np.hypot(np.diff(x), np.diff(y)).sum()),
        "direction": float(bearing(x[[0, -1]], y[[0, -1]]) % 180),
    }


def _level(values: pd.Series, every: pd.Series) -> pd.Series:
    """Compare values with the range of the map, on a log scale."""
    low, middle, high = np.nanpercentile(every, [2, 50, 98])
    level = np.where(values > np.sqrt(middle * high), "high", "medium")
    return pd.Series(
        np.where(values < np.sqrt(low * middle), "low", level),
        index=values.index,
    )


def _forbidden(
    constraints: Any,
) -> tuple[np.ndarray, list[str]]:
    """Return the forbidden places and their reasons."""
    if constraints is None:
        return np.empty((0, 2)), []
    try:
        places = np.array([tuple(p) for p in constraints], float)
        if places.size and places.shape[1:] != (2,):
            raise ValueError
    except (TypeError, ValueError):
        raise ValidationError(
            "`constraints` must be a list of (line, station), such "
            f"as [(100, 40), (200, -60)], got {constraints!r}."
        ) from None
    reasons = (
        [str(r) for r in constraints.values()]
        if isinstance(constraints, Mapping)
        else [""] * len(places)
    )
    return places.reshape(-1, 2), reasons
