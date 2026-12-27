"""How far a map is from the GPS, at marks seen on both."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy import stats

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, NOT_NEGATIVE, POSITIVE
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ._shapes import to_lines

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_GPS, _MAP = ["easting", "northing"], ["map_easting", "map_northing"]
_LEAST = 3  # marks
# A wrong datum moves the points by about 100 m or more.
_OTHER_SYSTEM = 50.0
# Two shifts are both possible when the squares of their errors differ
# by less than this (1 chance in 100, two numbers).
_CLOSE_CALL = 9.2


@register(
    "blasting.map_shift",
    summary="Shift between a map and the GPS",
    status="experimental",
    assumptions=(
        "The map is moved, without a turn or a stretch, and the "
        "errors of the marks do not depend on each other."
    ),
)
@with_docs(SHARED_DOCS)
class MapShift(BaseSurveyModel):
    """Compare a map with a GPS, and correct the map.

    A satellite image, and the houses drawn on it, can be some metres
    from their real place. Go with a GPS to three marks or more that
    the map shows, such as crossings of roads. WATex finds the shift
    of the map with its error, and the marks to measure again.

    Parameters
    ----------
    gps_error : float, default=5.0
        Usual error of the GPS at a mark, in each direction (m).
    point_error : float, default=3.0
        Usual error of a mark on the map once its shift is removed, in
        each direction (m).
    chance : float, default=0.05
        Chance to refuse one mark when all of them are good.
    reach : float, default=60.0
        How far to look for a crossing around a mark (m), when you do
        not give its place on the map.
    %(verbose)s

    Attributes
    ----------
    shift_ : ndarray of shape (2,)
        What to add to the easting and the northing of the map (m).
    shift_error_ : float
        Usual error of the shift, in each direction (m).
    map_error_ : float
        Usual error of a place of the map after the correction (m).
    is_shifted_ : bool
        Whether the shift is larger than what the errors explain, 95
        times in 100.
    marks_ : DataFrame
        The marks, with their place on the map, ``left`` (m), the
        distance that stays after the correction, and ``status``:
        ``"good"`` or ``"measure again"``.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    load_places : Read the roads and the houses from a free map.
    BlastSurroundings : Distances to the places of the map.

    Notes
    -----
    A mark is refused when its difference with the shift of all the
    marks is too large for the errors (chi-square test). The worst one
    goes out, and the test starts again.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> marks = pd.DataFrame(
    ...     {
    ...         "name": ["crossing", "bridge", "school", "church"],
    ...         "easting": [512, 1009, 311, 860],
    ...         "northing": [408, 712, 1006, 180],
    ...         "map_easting": [500, 1000, 300, 800],
    ...         "map_northing": [400, 700, 1000, 180],
    ...     }
    ... )
    >>> found = wx.MapShift().fit(marks)
    >>> found.shift_.round(1).tolist()
    [10.7, 8.7]
    >>> found.marks_[["name", "left", "status"]].round(1)
           name  left         status
    0  crossing   1.5           good
    1    bridge   3.7           good
    2    school   2.7           good
    3    church  50.1  measure again
    """

    _kind = "Shift of a map"
    _results: ClassVar[dict[str, str]] = {
        "shift_error": "m",
        "map_error": "m",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "gps_error": POSITIVE,
        "point_error": NOT_NEGATIVE,
        "chance": FRACTION,
        "reach": POSITIVE,
    }

    def __init__(
        self,
        *,
        gps_error: float = 5.0,
        point_error: float = 3.0,
        chance: float = 0.05,
        reach: float = 60.0,
        verbose: int | bool | None = None,
    ) -> None:
        self.gps_error = gps_error
        self.point_error = point_error
        self.chance = chance
        self.reach = reach
        self.verbose = verbose

    def fit(
        self, marks: pd.DataFrame, places: pd.DataFrame | None = None
    ) -> MapShift:
        """Find the shift.

        Parameters
        ----------
        marks : DataFrame
            The marks: ``easting`` and ``northing`` of the GPS (m),
            and ``map_easting`` and ``map_northing``, the same mark
            read on the map. The ``name`` is optional.
        places : DataFrame, optional
            The table of :func:`~watex.load_places`. The marks must
            then be crossings of roads, and WATex finds them on the
            map, so ``map_easting`` and ``map_northing`` are not
            needed.

        Returns
        -------
        MapShift
            The fitted object.
        """
        log: list[str] = []
        table = _read_marks(marks)
        # The errors of the GPS and of the map do not know each other.
        size = float(np.hypot(self.gps_error, self.point_error))
        gps = table[_GPS].to_numpy(float)
        self._source: str | None = None
        if places is None:
            if not set(_MAP) <= set(table):
                raise ValidationError(
                    "`marks` needs map_easting and map_northing, the "
                    "place of each mark on the map. For crossings of "
                    "roads, give `places` instead."
                )
            on_map = _read_numbers(table, _MAP)
        else:
            crossings, self._source = find_crossings(places)
            on_map = self._match(gps, crossings, size)
            log.append(
                "The marks were found on the map as crossings of "
                "roads. Check one of them on the image."
            )
        gap = gps - on_map
        good = self._refuse(gap, size)
        if good.sum() < _LEAST:
            raise SurveyError(
                "The marks do not agree with each other. Measure "
                "again, with four marks or more: "
                f"{', '.join(table.loc[~good, 'name'])}."
            )
        count = int(good.sum())
        shift = gap[good].mean(axis=0)
        left = gap - shift
        # The marks can show that the errors are larger than said.
        seen = (left[good] ** 2).sum() / (2 * count - 2)
        if seen > size**2:
            size = float(np.sqrt(seen))
        self.shift_ = shift
        self.shift_error_ = size / np.sqrt(count)
        self.map_error_ = float(
            np.hypot(self.shift_error_, self.point_error)
        )
        far = (shift**2).sum() / self.shift_error_**2
        self.is_shifted_ = bool(far > stats.chi2.isf(0.05, 2))
        table[_MAP] = on_map
        table["left"] = np.linalg.norm(left, axis=1)
        table["status"] = np.where(good, "good", "measure again")
        self.marks_ = table[
            ["name", *_GPS, *_MAP, "left", "status"]
        ].reset_index(drop=True)
        self._explain(log)
        return self._finish(log)

    def _refuse(self, gap: NDArray, size: float) -> NDArray:
        """Return the marks to keep, without the wrong ones."""
        good = np.ones(len(gap), bool)
        limit = stats.chi2.isf(self.chance / len(gap), 2)
        while (count := good.sum()) >= _LEAST:
            left = gap - gap[good].mean(axis=0)
            # A mark also moves the mean, so it seems a little closer.
            far = (left**2).sum(axis=1) / (size**2 * (1 - 1 / count))
            worst = np.argmax(np.where(good, far, -1))
            if far[worst] <= limit:
                break
            good[worst] = False
        return good

    def _match(
        self, gps: NDArray, crossings: NDArray, size: float
    ) -> NDArray:
        """Return the crossing of each mark, with one same shift."""
        from scipy.spatial import cKDTree

        tree = cKDTree(crossings)
        near = tree.query_ball_point(gps, self.reach)
        shifts = [
            gps[i] - crossings[j]
            for i, some in enumerate(near)
            for j in some
        ]
        if sum(map(bool, near)) < _LEAST:
            raise SurveyError(
                f"Fewer than {_LEAST} marks have a crossing of the "
                f"map at {self.reach:g} m. Check the coordinate "
                "system, or give map_easting and map_northing."
            )
        limit = stats.chi2.isf(self.chance / len(gps), 2)
        tried = []
        for shift in shifts:
            for _ in range(5):
                away, which = tree.query(gps - shift)
                far = away**2 / size**2
                good = far <= limit
                if not good.any():
                    break
                shift = (gps - crossings[which])[good].mean(axis=0)
            # A mark that does not fit costs what the limit allows.
            cost = np.minimum(far, limit).sum()
            tried.append((cost, int(good.sum()), shift, which))
        tried.sort(key=lambda one: one[0])
        cost, count, shift, which = tried[0]
        others = [
            one[0]
            for one in tried
            if np.linalg.norm(one[2] - shift) > 2 * size
        ]
        if count < _LEAST or (
            others and min(others) - cost < _CLOSE_CALL
        ):
            raise SurveyError(
                "More than one shift fits the crossings of the map. "
                "Measure more marks, or give map_easting and "
                "map_northing."
            )
        return crossings[which]

    def _explain(self, log: list[str]) -> None:
        east, north = self.shift_
        away = float(np.hypot(east, north))
        if self.is_shifted_:
            log.append(
                f"The map is {away:.0f} m from the GPS. Correct it "
                "with `correct`."
            )
        else:
            log.append(
                f"The shift of {away:.0f} m is not larger than the "
                "errors of the marks."
            )
        if away > _OTHER_SYSTEM:
            log.append(
                "This is much for an image. The GPS or the map may "
                "use another datum, such as Clarke 1880. Check it "
                "first."
            )
        bad = self.marks_.loc[self.marks_["status"] != "good", "name"]
        if len(bad):
            log.append(f"Measure again: {', '.join(bad)}.")

    def correct(
        self, places: pd.DataFrame, *, source: str | None = None
    ) -> pd.DataFrame:
        """Move the places of the map to their real place.

        Parameters
        ----------
        places : DataFrame
            The table of :func:`~watex.load_places`, or your own one
            with ``easting`` and ``northing``.
        source : str, optional
            Move only the places of this ``source``. Each source was
            drawn on another image, with another shift. By default,
            the source of the crossings, or all the places when you
            gave the marks of the map.

        Returns
        -------
        DataFrame
            A copy of the table. The ``error`` of the places that were
            moved is ``map_error_``.
        """
        self._check_fitted()
        source = source or self._source
        out = places.copy()
        out.attrs = dict(places.attrs)
        moved = pd.Series(True, out.index)
        if source is not None and "source" in out:
            moved = out["source"] == source
            if not moved.any():
                raise ValidationError(
                    f"No place comes from {source!r}."
                )
        if "outline" in out:
            out["outline"] = [
                [part + self.shift_ for part in parts] if m else parts
                for parts, m in zip(out["outline"], moved, strict=True)
            ]
        for name, step in zip(_GPS, self.shift_, strict=True):
            if name in out:
                out[name] = out[name] + step * moved
        if "error" not in out:
            out["error"] = np.nan
        out.loc[moved, "error"] = self.map_error_
        return out

    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the difference of each mark, and the shift.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Where to draw.

        Returns
        -------
        matplotlib Axes
            The figure.
        """
        from ._draw_plant import draw_shift

        self._check_fitted()
        return draw_shift(self, ax)


def _read_marks(marks: Any) -> pd.DataFrame:
    if not isinstance(marks, pd.DataFrame):
        raise ValidationError(
            f"`marks` must be a table. Got {type(marks).__name__}."
        )
    table = marks.reset_index(drop=True).copy()
    if not set(_GPS) <= set(table):
        raise ValidationError(
            "`marks` needs the columns easting and northing (m)."
        )
    table[_GPS] = _read_numbers(table, _GPS)
    if len(table) < _LEAST:
        raise SurveyError(
            f"{_LEAST} marks or more are needed to see a wrong one. "
            f"Got {len(table)}."
        )
    numbers = [f"mark {i + 1}" for i in range(len(table))]
    if "name" not in table:
        table["name"] = numbers
    table["name"] = (
        table["name"].fillna(pd.Series(numbers)).astype(str)
    )
    return table


def _read_numbers(table: pd.DataFrame, names: list[str]) -> NDArray:
    values = (
        table[names].apply(pd.to_numeric, errors="coerce").to_numpy()
    )
    if not np.isfinite(values).all():
        raise ValidationError("A mark has no coordinates in `marks`.")
    return values


def find_crossings(places: pd.DataFrame) -> tuple[NDArray, str]:
    """Return where three ways or more meet, and who drew them."""
    if not {"kind", "outline", "source"} <= set(places):
        raise ValidationError(
            "`places` must be the table of load_places."
        )
    ways = places[places["kind"].isin(["road", "path"])]
    if not len(ways):
        raise SurveyError("The map has no road here.")
    # Two sources can have two shifts.
    source = ways["source"].value_counts().index[0]
    ways = ways[ways["source"] == source]
    lines = to_lines(list(ways["outline"]))
    ends = np.concatenate([lines.start, lines.end])
    # The same point has the same digits, but for the rounding.
    _, first, arms = np.unique(
        ends.round(1), axis=0, return_index=True, return_counts=True
    )
    found = ends[first[arms >= 3]]
    if not len(found):
        raise SurveyError("The map has no crossing of roads here.")
    return found, source
