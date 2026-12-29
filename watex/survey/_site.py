from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import NUMBER, POSITIVE, validate_params
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import check_series, find_columns
from ._operation import find_operation
from ._surface import Surface, make_surface, read_points
from ._survey import _LABELS, _VALUES, FAR, POLES, find_middle_depth

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["SiteSurvey", "join_sites"]

# An electrode alone, or with one other, this many spacings from the
# rest and outside of them, is a remote one.
_REMOTE, _ALONE = 5.0, 2
# Two electrodes nearer than this part of the spacing are the same.
_SAME = 1e-4
_MORE = ("elevation", "depth", "casing")

# Largest change (logarithm) of the geometric factor of a measurement,
# when its electrodes are joined with others.
_MOVED = 0.3


class SiteSurvey:
    """Measurements with electrodes anywhere on a site.

    The four electrodes of a measurement can be on different lines, on
    a grid, on a crooked path or in boreholes. You normally get one
    from :func:`~watex.read_ert3d`, :func:`~watex.make_site_survey` or
    :meth:`from_lines`, and give it to :class:`~watex.ERT3D`.

    Parameters
    ----------
    electrodes : DataFrame
        One row for each electrode: ``easting`` and ``northing`` (m).
        Optional columns: ``elevation`` of the ground at this place
        (m), ``depth`` of an electrode in a borehole under the ground
        (m), ``casing``, the length of the metal casing that is a part
        of the electrode (m), ``line``, the name of its line, and
        ``x``, the distance along it (m).
    data : DataFrame
        One row for each measurement. ``a``, ``b``, ``m`` and ``n``
        are positions of rows of ``electrodes``, from 0. -1, NaN or no
        column is an electrode that is infinitely far. The values have
        the names of :class:`~watex.ElectricalSurvey`:
        ``resistance``, ``resistivity``, ``chargeability``, ``phase``
        and ``error``.
    topography : DataFrame, optional
        ``easting``, ``northing`` and ``elevation`` of other points of
        the ground (m). Without elevations of the electrodes, they
        take that of this ground.

    Attributes
    ----------
    electrodes, data : DataFrame
        As above, with all the columns ``easting``, ``northing``,
        ``elevation`` and ``depth``, and both the ``resistance`` and
        the apparent ``resistivity``.
    topography : DataFrame
        All the points where the ground is known.
    known : dict
        What a file says of the ground: ``zones``, ``borders`` and
        ``water``. The inversion uses them. Empty it to leave them
        out.
    log : list of str
        What WATex decided when it read the data.

    See Also
    --------
    ElectricalSurvey : Electrodes along one line.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> electrodes = pd.DataFrame(
    ...     {"easting": [0, 5, 0, 5], "northing": [0, 0, 5, 5]}
    ... )
    >>> data = pd.DataFrame(
    ...     {"a": [0], "b": [1], "m": [2], "n": [3]}
    ... )
    >>> survey = wx.SiteSurvey(electrodes, data)
    >>> survey
    SiteSurvey(1 measurements, 4 electrodes, 5 x 5 m)
    >>> survey.geometric_factor.round(1)
    array([53.6])
    """

    def __init__(
        self,
        electrodes: pd.DataFrame,
        data: pd.DataFrame,
        topography: pd.DataFrame | None = None,
    ) -> None:
        self.log: list[str] = []
        self.known: dict[str, Any] = {}
        self._hills = None
        if topography is not None:
            self._hills = read_points(
                topography, "elevation", "topography"
            )
        self.electrodes = self._place(electrodes)
        self.data = _read_rows(data, len(self.electrodes))
        self._drop_unused()
        for name in _VALUES:
            if name in data:
                self.data[name] = check_series(
                    data[name], name, positive=name.endswith("error")
                )
        for name, column in find_operation(data).items():
            self.data[name] = column.to_numpy()
        self._complete()

    def _place(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return the places, with the elevation and the depth."""
        if not isinstance(table, pd.DataFrame):
            raise SurveyError(
                "`electrodes` must be a DataFrame with easting and "
                "northing."
            )
        found, _ = find_columns(
            table,
            ["easting", "northing"],
            ["elevation", "depth", "casing"],
        )
        out = pd.DataFrame(
            {n: table[c].to_numpy(float) for n, c in found.items()}
        )
        if "depth" not in out:
            out["depth"] = 0.0
        if "elevation" not in out:
            out["elevation"] = 0.0
            if self._hills is not None:
                place = out[["easting", "northing"]].to_numpy()
                out["elevation"] = make_surface(self._hills)(place)
        names = ["easting", "northing", "elevation", "depth"]
        if "casing" in out and out["casing"].any():
            names.append("casing")
            if (out["casing"] < 0).any():
                raise SurveyError(
                    "The length of a casing must be 0 or more."
                )
        out = out[names]
        if not np.isfinite(out.to_numpy()).all():
            raise SurveyError(
                "The places of the electrodes must be numbers. Leave "
                "out an electrode that is infinitely far, and write "
                "-1 for it in the measurements."
            )
        if (out["depth"] < 0).any():
            raise SurveyError(
                "The depths of the electrodes must be 0 on the "
                "ground, and more than 0 in a borehole."
            )
        for name in ("line", "x"):
            if name in table:
                out[name] = table[name].to_numpy()
        return out

    def _drop_unused(self) -> None:
        """Leave out the electrodes without a measurement."""
        rows = self.data[list(POLES)].to_numpy()
        used = np.unique(rows[rows >= 0])
        if len(used) == len(self.electrodes):
            return
        # Their elevation is still good to know.
        if np.ptp(self.electrodes["elevation"]):
            hills = [self.electrodes.iloc[:, :3].to_numpy(float)]
            if self._hills is not None:
                hills.append(self._hills)
            self._hills = np.vstack(hills)
        new = np.full(len(self.electrodes) + 1, FAR)
        new[used] = np.arange(len(used))
        self.data[list(POLES)] = new[rows]
        self.electrodes = self.electrodes.iloc[used].reset_index(
            drop=True
        )

    def _complete(self) -> None:
        """Add resistance or resistivity when only one is known."""
        rows = self.data[list(POLES)].to_numpy()
        place = self.points
        for i in range(4):
            for j in range(i):
                near = (rows[:, i] >= 0) & (rows[:, j] >= 0)
                gap = place[rows[near, i]] - place[rows[near, j]]
                same = np.linalg.norm(gap, axis=1) < 1e-9
                if same.any():
                    row = int(np.flatnonzero(near)[same][0])
                    raise SurveyError(
                        f"Measurement {row} has two electrodes at "
                        "the same place."
                    )
        factor = self.geometric_factor
        flat = ~np.isfinite(factor)
        given = "resistivity" in self.data
        if flat.any() and given and "resistance" not in self.data:
            raise SurveyError(
                f"Measurement {int(np.flatnonzero(flat)[0])} can not "
                "have a voltage over a uniform ground: M and N are "
                "at the same distance from the current. Remove it, "
                "or give resistances."
            )
        if "resistance" in self.data:
            if "resistivity" not in self.data:
                self.data["resistivity"] = (
                    self.data["resistance"] * factor
                )
        elif "resistivity" in self.data:
            self.data["resistance"] = self.data["resistivity"] / factor

    @classmethod
    def from_lines(
        cls, lines: Mapping[str, tuple[Any, ArrayLike]]
    ) -> SiteSurvey:
        """Put several lines at their places on the map.

        Parameters
        ----------
        lines : mapping
            For each name, an :class:`~watex.ElectricalSurvey` and
            its path: ``(survey, path)``. The path has the points
            (easting, northing) from the first electrode to the last
            one (m). Two are enough for a straight line.

        Returns
        -------
        SiteSurvey

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_survey("wenner", n_electrodes=10)
        >>> lines = {
        ...     "L1": (plan, [(0, 0), (45, 0)]),
        ...     "L2": (plan, [(0, 10), (45, 10)]),
        ... }
        >>> wx.SiteSurvey.from_lines(lines)
        SiteSurvey(24 measurements, 20 electrodes, 45 x 10 m)
        """
        electrodes, data, hills, zones = [], [], [], {}
        count = 0
        for name, (survey, path) in lines.items():
            walk = _Walk(survey, path)
            table = survey.electrodes
            place = walk.locate(table["x"].to_numpy(), survey.aside)
            deep = survey.depth
            electrodes.append(
                pd.DataFrame(
                    {
                        "easting": place[:, 0],
                        "northing": place[:, 1],
                        "elevation": table["elevation"].to_numpy()
                        + deep,
                        "depth": deep,
                        "line": str(name),
                        "x": table["x"].to_numpy(),
                    }
                )
            )
            some = survey.data.copy()
            rows = some[list(POLES)].to_numpy()
            some[list(POLES)] = np.where(rows < 0, FAR, rows + count)
            data.append(some)
            count += len(table)
            ground = survey.topography
            hills.append(
                np.column_stack(
                    [
                        walk.locate(ground["x"].to_numpy()),
                        ground["elevation"],
                    ]
                )
            )
            if survey.water is not None:
                zones[str(name)] = survey.water
        # Only what all the lines have.
        table = pd.concat(data, ignore_index=True, join="inner")
        # The resistances are what was measured.
        if "resistance" in table:
            table = table.drop(columns="resistivity")
        hills = np.vstack(hills)
        out = cls(
            pd.concat(electrodes, ignore_index=True),
            table,
            pd.DataFrame(
                hills, columns=["easting", "northing", "elevation"]
            )
            if np.ptp(hills[:, 2])
            else None,
        )
        if zones:
            out.known["water"] = _same_water(zones, len(lines))
        return out

    @property
    def points(self) -> NDArray[np.float64]:
        """Place of each electrode: easting, northing, elevation."""
        table = self.electrodes
        return np.column_stack(
            [
                table["easting"],
                table["northing"],
                table["elevation"] - table["depth"],
            ]
        )

    @property
    def topography(self) -> pd.DataFrame:
        """Points where the elevation of the ground is known."""
        names = ["easting", "northing", "elevation"]
        points = self.electrodes[names].to_numpy()
        if self._hills is not None:
            points = np.vstack([points, self._hills])
        return pd.DataFrame(points, columns=names)

    @property
    def ground(self) -> Surface:
        """A function that gives the elevation of places."""
        return make_surface(self.topography.to_numpy())

    @property
    def buried(self) -> bool:
        """Whether some electrodes are in boreholes."""
        return bool((self.electrodes["depth"] > 0).any())

    @property
    def casing(self) -> NDArray[np.float64]:
        """Length of the metal casing of each electrode (m)."""
        if "casing" in self.electrodes:
            return self.electrodes["casing"].to_numpy(float)
        return np.zeros(len(self.electrodes))

    @property
    def water(self) -> Any:
        """Water over the electrodes, or None. See ``with_water``."""
        return self.known.get("water")

    @property
    def tank(self) -> Any:
        """Tank around the ground, or None. See ``with_tank``."""
        return self.known.get("tank")

    @property
    def spacing(self) -> float:
        """Usual distance between two neighbors (m)."""
        place = np.unique(self.points.round(9), axis=0)
        return float(
            np.median(cKDTree(place).query(place, k=2)[0][:, 1])
        )

    @property
    def remote(self) -> NDArray[np.bool_]:
        """Tell which electrodes are far from all the others.

        Their exact places are counted, but the volume does not go to
        them.
        """
        place = self.points[:, :2]
        out = np.zeros(len(place), dtype=bool)
        unit = self.spacing
        near = cKDTree(place).sparse_distance_matrix(
            cKDTree(place), _REMOTE * unit, output_type="coo_matrix"
        )
        near.data[:] = 1
        _, part = connected_components(near, directed=False)
        size = np.bincount(part)
        if size.max() <= _ALONE:
            return out
        alone = size[part] <= _ALONE
        rest = place[~alone]
        low, high = rest.min(axis=0), rest.max(axis=0)
        gap = np.maximum(low - place, place - high).max(axis=1)
        return alone & (gap > _REMOTE * unit)

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        near = self.points[~self.remote, :2]
        east, north = np.ptp(near, axis=0)
        return (
            f"SiteSurvey({len(self)} measurements, "
            f"{len(self.electrodes)} electrodes, "
            f"{east:.4g} x {north:.4g} m)"
        )

    @property
    def geometric_factor(self) -> NDArray[np.float64]:
        """Apparent resistivity for a resistance of 1 ohm (m).

        It is exact on flat ground, also for electrodes in boreholes
        and for remote electrodes, whose places are used.
        """
        pairs = self._pairs()
        total = sum(sign / gap for sign, gap in pairs)
        nearest = np.min([gap for _, gap in pairs], axis=0)
        with np.errstate(divide="ignore"):
            factor = 2 * np.pi / total
        factor[np.abs(total) * nearest < 1e-9] = np.inf
        return factor

    def _pairs(
        self, place: NDArray | None = None
    ) -> list[tuple[int, NDArray]]:
        """Return the sign and the distance of the four pairs."""
        place = self.points if place is None else place
        place = np.vstack([place, np.full(3, np.inf)])
        under = np.append(self.electrodes["depth"], 0.0)
        a, b, m, n = self.data[list(POLES)].to_numpy().T
        out = []
        for i, j, sign in (
            (a, m, 1),
            (a, n, -1),
            (b, m, -1),
            (b, n, 1),
        ):
            far = (i == FAR) | (j == FAR)
            with np.errstate(invalid="ignore"):
                gap = np.linalg.norm(place[i] - place[j], axis=1)
            deep = under[i] * under[j]
            gap[far], deep[far] = 1.0, 0.0
            # The other one is seen in the mirror of the surface.
            image = np.sqrt(gap**2 + 4 * deep)
            gap = 2 * gap * image / (gap + image)
            gap[far] = np.inf
            long = np.append(self.casing, 0.0)
            pipe = ~far & ((long[i] > 0) | (long[j] > 0))
            if pipe.any():
                gap[pipe] = _from_casings(
                    place, under, long, i[pipe], j[pipe]
                )
            out.append((sign, gap))
        return out

    @property
    def signal(self) -> NDArray[np.float64]:
        """Voltage over a uniform ground, against its nearest pair.

        About 1 when the current and the voltage are close, and 0
        where the voltages of the electrodes cancel each other. Such
        measurements are usual when the electrodes are not on one
        line, and small errors change them much.
        """
        pairs = self._pairs()
        total = sum(sign / gap for sign, gap in pairs)
        return np.abs(total) * np.min(
            [gap for _, gap in pairs], axis=0
        )

    @validate_params({"shift": [*POSITIVE, None]})
    def position_error(
        self, shift: float | None = None
    ) -> NDArray[np.float64]:
        """Return the error that badly known places give.

        Parameters
        ----------
        shift : float, optional
            Usual error of the place of an electrode (m). By default,
            1 percent of the spacing.

        Returns
        -------
        ndarray
            For each measurement, as a part of its value. Leave out
            the ones above 0.1, for instance.

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_site_survey(rows=4, columns=6, spacing=5)
        >>> bool(plan.position_error(0.05).max() < 0.05)
        True
        """
        shift = 0.01 * self.spacing if shift is None else shift
        total = sum(sign / gap for sign, gap in self._pairs())
        place, rows = self.points, self.data[list(POLES)].to_numpy()
        far = np.vstack([place, np.full(3, np.nan)])[rows]
        out = np.zeros(len(self))
        # Each electrode has two partners of the other kind.
        for i, partners in (
            (0, (2, 3)),
            (1, (3, 2)),
            (2, (0, 1)),
            (3, (1, 0)),
        ):
            slope = np.zeros((len(self), 2))
            for j, sign in zip(partners, (1, -1), strict=True):
                gap = far[:, i] - far[:, j]
                size = np.linalg.norm(gap, axis=1)
                slope += np.nan_to_num(
                    -sign * gap[:, :2] / size[:, None] ** 3
                )
            out += (slope**2).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return shift * np.sqrt(out) / np.abs(total)

    def pseudo_position(self) -> pd.DataFrame:
        """Return where each measurement looks.

        Returns
        -------
        DataFrame
            ``easting``, ``northing`` and ``depth``. In a uniform
            ground, half of the signal comes from above this depth.
        """
        near = ~self.remote
        rows = self.data[list(POLES)].to_numpy()
        place = np.where(near[:, None], self.points, np.nan)
        place = np.vstack([place, np.full(3, np.nan)])[rows]
        middle = np.column_stack(
            [_mean(place[:, :2]), _mean(place[:, 2:])]
        ).reshape(len(rows), 2, 3)
        pairs = self._pairs()
        size = np.ptp(self.points[near], axis=0).max()
        depth = find_middle_depth(pairs, size)
        # Unusual arrays can look deeper than any of their pairs.
        gaps = np.array([gap for _, gap in pairs])
        largest = np.where(np.isfinite(gaps), gaps, 0).max(axis=0)
        depth = np.minimum(depth, 0.9 * largest)
        under = np.append(self.electrodes["depth"], np.nan)[rows]
        if self.buried:
            deep = _mean(under)
            depth = np.where(deep > 0, deep, depth)
        out = _mean(middle)
        return pd.DataFrame(
            {
                "easting": out[:, 0],
                "northing": out[:, 1],
                "depth": depth,
            }
        )

    def select(self, rows: ArrayLike) -> SiteSurvey:
        """Return a survey with some of the measurements.

        Parameters
        ----------
        rows : array-like
            True for each measurement to keep, or their positions.
        """
        return self._with(data=self.data.iloc[np.asarray(rows)])

    @validate_params({"distance": POSITIVE})
    def merge_electrodes(self, distance: float) -> SiteSurvey:
        """Return a survey where near electrodes are one.

        A cable that is pulled, or lines placed with a GPS, give
        thousands of electrodes nearly at the same places. With fewer
        of them the inversion is faster and needs less memory. The
        resistances are corrected for the new places, so the apparent
        resistivities do not change. Measurements that become the same
        are replaced by their mean.

        Parameters
        ----------
        distance : float
            Side of the squares whose electrodes are joined (m). A
            quarter of the electrode spacing changes little.

        Returns
        -------
        SiteSurvey

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_site_survey(rows=3, columns=8, spacing=2)
        >>> site = wx.Ground3D(100).simulate(plan, random_state=0)
        >>> away = wx.join_sites([site, site], [(0, 0), (0.3, 0.2)])
        >>> away
        SiteSurvey(238 measurements, 48 electrodes, 14.3 x 4.2 m)
        >>> away.merge_electrodes(0.8)
        SiteSurvey(119 measurements, 24 electrodes, 14 x 4 m)
        """
        table = self.electrodes
        place = table[["easting", "northing", "depth"]].to_numpy()
        cell = np.floor((place - place.min(axis=0)) / distance + 0.5)
        names = [n for n in ("line", "casing") if n in table]
        keys = pd.DataFrame(cell).assign(
            **{n: table[n] for n in names}
        )
        group = keys.groupby(list(keys), sort=False).ngroup()
        grouped = table.groupby(group.to_numpy(), sort=True)
        some = grouped.mean(numeric_only=True)
        for name in names:
            some[name] = grouped[name].first()
        new = np.append(group.to_numpy(), np.int64(FAR))
        rows = new[self.data[list(POLES)].to_numpy()]
        data = self.data.copy()
        data[list(POLES)] = rows
        both = np.sort(rows, axis=1)
        same = (both[:, 1:] == both[:, :-1]) & (both[:, 1:] >= 0)
        good = ~same.any(axis=1)
        plan = SiteSurvey(some[table.columns], data.loc[good, POLES])
        if self._hills is not None:
            plan._hills = self._hills
        # Measurements whose electrodes moved too much are not kept.
        ratio = self.geometric_factor[good] / plan.geometric_factor
        with np.errstate(invalid="ignore", divide="ignore"):
            keep = np.abs(np.log(ratio)) < _MOVED
        kept = data[good][keep]
        lost = len(data) - len(kept)
        if "resistance" in kept:
            kept = kept.assign(
                resistance=kept["resistance"] * ratio[keep]
            ).drop(columns="resistivity")
        kept = kept.groupby(list(POLES), sort=False, as_index=False)
        out = self._with(some[table.columns], kept.mean())
        if lost:
            out.log.append(
                f"{lost} measurement(s) changed too much when the "
                f"electrodes within {distance:g} m were joined, and "
                "were left out."
            )
        return out

    def with_data(self, **values: ArrayLike) -> SiteSurvey:
        """Return a survey with other values, such as ``phase``."""
        wrong = sorted(set(values) - set(_VALUES))
        if wrong:
            raise ValidationError(
                f"Unknown value {wrong[0]!r}. Values are: "
                f"{', '.join(_VALUES)}."
            )
        data = self.data
        if {"resistance", "resistivity"} & set(values):
            data = data.drop(
                columns=["resistance", "resistivity"], errors="ignore"
            )
        return self._with(data=data.assign(**values))

    def with_topography(self, topography: pd.DataFrame) -> SiteSurvey:
        """Return the same measurements on another ground.

        The resistances were measured, so they do not change. The
        apparent resistivities do.

        Parameters
        ----------
        topography : DataFrame
            ``easting``, ``northing`` and ``elevation`` of points of
            the ground (m).
        """
        data = self.data
        if "resistance" in data:
            data = data.drop(columns="resistivity", errors="ignore")
        return self._with(
            electrodes=self.electrodes.drop(columns="elevation"),
            data=data,
            hills=read_points(topography, "elevation", "topography"),
        )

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
    ) -> SiteSurvey:
        """Return the same site with water over its electrodes.

        For electrodes that lie on the bottom of a river, a lake or
        the sea. The topography is then the bottom, and the electrodes
        above the level of the water are on dry ground. Electrodes
        that float are on the surface: use a known zone for the water.

        Parameters
        ----------
        resistivity : float
            Resistivity of the water (ohm.m).
        level : float, optional
            Elevation of the surface of the water (m), as in the
            topography.
        depth : float, optional
            Depth of the water (m) over a flat bottom, in the place of
            ``level``.

        Returns
        -------
        SiteSurvey

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_site_survey(rows=4, columns=8, spacing=2)
        >>> plan.with_water(20, depth=1.5).water.level
        1.5
        """
        from ._water import Water

        if (level is None) == (depth is None):
            raise ValidationError(
                "Give `level` or `depth` of the water, not both."
            )
        height = self.electrodes["elevation"].to_numpy()
        if level is None:
            if np.ptp(height) > 1e-6:
                raise ValidationError(
                    "The bottom is not flat. Give the `level` of the "
                    "water."
                )
            level = float(height[0]) + depth
        if (height >= level).all():
            raise ValidationError(
                f"All the electrodes are above a level of {level:g} "
                "m. Check the topography."
            )
        out = self._with()
        out.known["water"] = Water(resistivity, float(level))
        return out

    def with_casings(
        self, casings: Mapping[int, float] | ArrayLike
    ) -> SiteSurvey:
        """Return a survey where metal casings are electrodes.

        The casing of a well that is linked to the instrument lets the
        current out over all its length, so it sees deeper than an
        electrode at the surface.

        Parameters
        ----------
        casings : mapping or array-like
            Length of the casing (m), for each electrode that has
            one: ``{12: 30.0}`` for the electrode 12. Or one length
            for each electrode, 0 without a casing.

        Returns
        -------
        SiteSurvey

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_site_survey(rows=4, columns=8, spacing=5)
        >>> plan.with_casings({0: 20.0}).casing[:3]
        array([20.,  0.,  0.])
        """
        count = len(self.electrodes)
        if isinstance(casings, Mapping):
            length = np.zeros(count)
            for number, value in casings.items():
                if not 0 <= int(number) < count:
                    raise ValidationError(
                        f"There is no electrode {number}. They are "
                        f"from 0 to {count - 1}."
                    )
                length[int(number)] = value
        else:
            length = check_series(casings, "casings")
            if len(length) != count:
                raise ValidationError(
                    f"{count} electrodes need as many lengths, got "
                    f"{len(length)}."
                )
        data = self.data
        if "resistance" in data:
            data = data.drop(columns="resistivity", errors="ignore")
        return self._with(
            electrodes=self.electrodes.assign(casing=length), data=data
        )

    def with_tank(
        self,
        easting: tuple[float, float],
        northing: tuple[float, float],
        depth: float,
    ) -> SiteSurvey:
        """Return the same survey in a tank whose walls insulate.

        For the models of a laboratory. No current crosses the walls
        and the bottom, which changes the voltages much. The surface
        is flat.

        Parameters
        ----------
        easting, northing : (float, float)
            Inner sides of the walls (m).
        depth : float
            Depth of the bottom (m).

        Returns
        -------
        SiteSurvey

        Examples
        --------
        >>> import watex as wx
        >>> plan = wx.make_site_survey(rows=4, columns=8, spacing=0.1)
        >>> model = plan.with_tank((-0.2, 0.9), (-0.2, 0.5), 0.6)
        >>> model.tank.depth
        0.6
        """
        out = self._with()
        tank = Tank(easting, northing, depth)
        tank.check(out)
        out.known["tank"] = tank
        return out

    def _with(
        self,
        electrodes: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        hills: NDArray | None = None,
    ) -> SiteSurvey:
        """Return a survey with some parts changed."""
        hills = self._hills if hills is None else hills
        if hills is not None:
            hills = pd.DataFrame(
                hills, columns=["easting", "northing", "elevation"]
            )
        out = SiteSurvey(
            self.electrodes if electrodes is None else electrodes,
            (self.data if data is None else data).reset_index(
                drop=True
            ),
            hills,
        )
        out.log = list(self.log)
        out.known = dict(self.known)
        return out

    def to_frame(self) -> pd.DataFrame:
        """Return one row for each measurement, with all the places.

        The columns such as ``a_easting``, ``a_northing``,
        ``a_elevation`` and ``a_depth`` are what
        :func:`~watex.read_ert3d` reads.
        """
        rows = self.data[list(POLES)].to_numpy()
        out = {}
        for i, pole in enumerate(POLES):
            if (rows[:, i] < 0).all():
                continue
            for name in ("easting", "northing", *_MORE):
                if name not in self.electrodes:
                    continue
                values = self.electrodes[name].to_numpy()
                if name in _MORE and not values.any():
                    continue
                values = np.append(values, np.nan)
                out[f"{pole}_{name}"] = values[rows[:, i]]
        rest = self.data.drop(columns=list(POLES))
        return pd.concat([pd.DataFrame(out), rest], axis=1)

    def plot(
        self,
        value: str = "resistivity",
        ax: Axes | None = None,
        *,
        depth: tuple[float, float] | None = None,
    ) -> Axes:
        """Draw the measurements and the electrodes on a map.

        Parameters
        ----------
        value : str, default="resistivity"
            What to color, such as ``"chargeability"``. Without
            measurements, only the electrodes are drawn.
        ax : matplotlib Axes, optional
            Axes to draw on.
        depth : (float, float), optional
            Only the measurements that look between these depths (m).

        Returns
        -------
        matplotlib Axes
        """
        from ..plotting import draw_site

        where = self.pseudo_position()
        shown = np.ones(len(self), dtype=bool)
        if depth is not None:
            shown = where["depth"].between(*depth).to_numpy()
        values = None
        if value in self.data:
            values = self.data[value].to_numpy()[shown]
            if value == "phase":
                values = -values
        elif value != "resistivity":
            raise ValidationError(f"This survey has no {value!r}.")
        near = ~self.remote
        return draw_site(
            self.points[near],
            where[shown],
            values,
            label=_LABELS.get(value, value),
            log=value in ("resistivity", "resistance"),
            ax=ax,
        )


class Tank:
    """Walls that no current crosses. See ``SiteSurvey.with_tank``.

    Parameters
    ----------
    easting, northing : (float, float)
        Inner sides of the walls (m).
    depth : float
        Depth of the bottom (m).
    """

    def __init__(
        self,
        easting: tuple[float, float],
        northing: tuple[float, float],
        depth: float,
    ) -> None:
        for name, pair in (
            ("easting", easting),
            ("northing", northing),
        ):
            try:
                low, high = (float(v) for v in pair)
            except (TypeError, ValueError):
                low = high = 0.0
            if not low < high:
                raise ValidationError(
                    f"`{name}` needs the two walls, the lowest "
                    f"first, got {pair!r}."
                )
            setattr(self, name, (low, high))
        if not depth > 0:
            raise ValidationError(
                "`depth` of the tank must be more than 0."
            )
        self.depth = float(depth)

    def check(self, survey: SiteSurvey) -> None:
        """Refuse electrodes outside of the tank, or far ones."""
        x, y, _ = survey.points.T
        inside = (
            (x >= self.easting[0])
            & (x <= self.easting[1])
            & (y >= self.northing[0])
            & (y <= self.northing[1])
            & (survey.electrodes["depth"] < self.depth)
        )
        if not inside.all():
            raise SurveyError(
                f"{(~inside).sum()} electrode(s) are outside of the "
                "tank. Check the places of its walls."
            )
        if (survey.data[list(POLES)] < 0).any(axis=None):
            raise SurveyError(
                "In a tank, no electrode can be infinitely far. Give "
                "the places of the four electrodes."
            )
        if np.ptp(survey.electrodes["elevation"]) > 1e-9:
            raise SurveyError("The surface of a tank must be flat.")


def join_sites(
    surveys: Sequence[SiteSurvey] | Mapping[str, SiteSurvey],
    shifts: Sequence[ArrayLike] | None = None,
) -> SiteSurvey:
    """Join parts of a site that were measured one after the other.

    Parameters
    ----------
    surveys : sequence or mapping of SiteSurvey
        The parts. An electrode that is in several of them is used
        once.
    shifts : sequence, optional
        For each part, what to add to its places (m): ``(easting,
        northing)`` or ``(easting, northing, elevation)``. For parts
        that each begin at 0.

    Returns
    -------
    SiteSurvey

    Examples
    --------
    >>> import watex as wx
    >>> part = wx.make_site_survey(rows=3, columns=8, spacing=2)
    >>> wx.join_sites([part, part], shifts=[(0, 0), (0, 6)])
    SiteSurvey(238 measurements, 48 electrodes, 14 x 10 m)
    """
    if isinstance(surveys, Mapping):
        surveys = list(surveys.values())
    surveys = list(surveys)
    if not surveys or not all(
        isinstance(s, SiteSurvey) for s in surveys
    ):
        raise ValidationError(
            "`surveys` must be a list of SiteSurvey."
        )
    if shifts is None:
        shifts = [(0.0, 0.0, 0.0)] * len(surveys)
    if len(shifts) != len(surveys):
        raise ValidationError(
            f"{len(surveys)} surveys need as many shifts, got "
            f"{len(shifts)}."
        )
    names = ["easting", "northing", "elevation"]
    parts, data, hills, count = [], [], [], 0
    for survey, given in zip(surveys, shifts, strict=True):
        shift = np.zeros(3)
        given = np.asarray(given, dtype=float).ravel()
        if given.size not in (2, 3) or not np.isfinite(given).all():
            raise ValidationError(
                "A shift is (easting, northing) or (easting, "
                "northing, elevation), in metres."
            )
        shift[: given.size] = given
        some = survey.electrodes.copy()
        some[names] += shift
        parts.append(some)
        rows = survey.data.copy()
        poles = rows[list(POLES)].to_numpy()
        rows[list(POLES)] = np.where(poles < 0, FAR, poles + count)
        data.append(rows)
        count += len(some)
        if survey._hills is not None:
            hills.append(survey._hills + shift)
    electrodes = pd.concat(parts, ignore_index=True)
    electrodes, new = _merge(
        electrodes, min(s.spacing for s in surveys)
    )
    table = pd.concat(data, ignore_index=True)
    poles = table[list(POLES)].to_numpy()
    table[list(POLES)] = np.append(new, np.int64(FAR))[poles]
    if "resistance" in table and table["resistance"].notna().all():
        table = table.drop(columns="resistivity", errors="ignore")
    out = SiteSurvey(
        electrodes,
        table.dropna(axis=1, how="any"),
        pd.DataFrame(np.vstack(hills), columns=names)
        if hills
        else None,
    )
    for survey in surveys:
        out.log += [t for t in survey.log if t not in out.log]
    lost = set(table) - set(out.data)
    if lost:
        out.log.append(
            f"{', '.join(sorted(lost))}: not in all the parts, left "
            "out."
        )
    if any(s.known for s in surveys):
        out.log.append(
            "What the parts say of the ground, such as water or known "
            "zones, was left out. Give it to the inversion."
        )
    return out


def _merge(
    electrodes: pd.DataFrame, unit: float
) -> tuple[pd.DataFrame, NDArray]:
    """Return each electrode once, and its new number."""
    place = electrodes[["easting", "northing", "depth"]].to_numpy()
    near = cKDTree(place).sparse_distance_matrix(
        cKDTree(place), _SAME * unit, output_type="coo_matrix"
    )
    # Two at exactly one place have a distance of 0, which a sparse
    # matrix does not keep.
    near.data[:] = 1
    _, part = connected_components(near, directed=False)
    _, first, new = np.unique(
        part, return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    kept = electrodes.iloc[first[order]].reset_index(drop=True)
    return kept, rank[new.ravel()]


def _from_casings(
    place: NDArray, under: NDArray, long: NDArray, i: Any, j: Any
) -> NDArray:
    """Return the distance that would give the same voltage.

    The current leaves a casing evenly over its length, in a uniform
    ground. Of two casings, the voltage of the second one is the mean
    over its length.
    """
    swap = long[i] == 0
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    away = np.hypot(*(place[i] - place[j])[:, :2].T)
    top, length = under[i], long[i]
    total = 0.0
    points, weights = np.polynomial.legendre.leggauss(12)
    for point, weight in zip(points, weights, strict=True):
        z = under[j] + long[j] * (1 + point) / 2
        # The casing, and its image over the ground.
        for one in (z - top, z + top + length):
            total = total + weight / 2 * (
                np.arcsinh(one / away)
                - np.arcsinh((one - length) / away)
            )
    return 2 * length / total


class _Walk:
    """The way of a line on the map."""

    def __init__(self, survey: Any, path: ArrayLike) -> None:
        path = np.asarray(path, dtype=float)
        parts = np.linalg.norm(np.diff(path, axis=0), axis=1)
        x = survey.electrodes["x"].to_numpy()
        self.start = x.min()
        along = np.append(0, np.cumsum(parts))
        # The map and the tape can differ a little.
        self.along = along * (np.ptp(x) / along[-1])
        self.path = path

    def locate(
        self, x: NDArray, aside: NDArray | None = None
    ) -> NDArray:
        """Return the places of distances along the line."""
        away = x - self.start
        out = np.column_stack(
            [
                np.interp(away, self.along, self.path[:, i])
                for i in (0, 1)
            ]
        )
        if aside is not None and np.any(aside):
            part = np.clip(
                np.searchsorted(self.along, away, "right") - 1,
                0,
                len(self.along) - 2,
            )
            way = np.diff(self.path, axis=0)[part]
            way = way / np.linalg.norm(way, axis=1)[:, None]
            # Positive is on the left of the line.
            left = np.column_stack([-way[:, 1], way[:, 0]])
            out = out + aside[:, None] * left
        return out


def _same_water(waters: dict[str, Any], count: int) -> Any:
    one, *others = waters.values()
    if (
        len(waters) < count
        or any(w != one for w in others)
        or one.x is not None
    ):
        raise SurveyError(
            "The lines do not have the same water. Put them on the "
            "map without it, then use `with_water` of the site."
        )
    return one


def _read_rows(data: pd.DataFrame, count: int) -> pd.DataFrame:
    """Return the numbers of a, b, m and n, with -1 for a far one."""
    if not isinstance(data, pd.DataFrame):
        raise SurveyError(
            "`data` must be a DataFrame with a, b, m and n."
        )
    if data.empty:
        raise SurveyError("The survey has no measurement.")
    missing = {"a", "m"} - set(data)
    if missing:
        raise SurveyError(
            f"Column {missing.pop()!r} not found. A survey needs the "
            "electrodes a and m, and b and n if they are near."
        )
    out = np.full((len(data), 4), FAR)
    for i, pole in enumerate(POLES):
        if pole in data:
            some = data[pole].to_numpy(dtype=float)
            some = np.where(np.isnan(some), FAR, some)
            if (some != np.round(some)).any():
                raise SurveyError(
                    f"`{pole}` must be the numbers of electrodes, "
                    "from 0."
                )
            out[:, i] = some
    if out.max() >= count or out.min() < FAR:
        raise SurveyError(
            f"The measurements use the electrode {out.max()}, and "
            f"there are {count}, numbered from 0."
        )
    if (out[:, [0, 2]] < 0).any():
        raise SurveyError(
            "Each measurement needs a and m. If only one current "
            "electrode is near, call it a."
        )
    return pd.DataFrame(out, columns=list(POLES))


def _mean(values: NDArray) -> NDArray:
    """Return the mean over the second axis, without the empty."""
    good = np.isfinite(values)
    count = np.maximum(good.sum(axis=1), 1)
    out = np.where(good, values, 0).sum(axis=1) / count
    return np.where(good.any(axis=1), out, np.nan)
