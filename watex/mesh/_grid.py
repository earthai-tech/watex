from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import (
    COUNT,
    POSITIVE,
    StrOptions,
    validate_params,
)
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..utils.validation import check_series

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..survey import ElectricalSurvey

# Cells grow by this factor with depth, and outside of the survey.
_DEEPER = 1.12
_OUTSIDE = 1.5
# The grid goes this many times the length of the line around it.
_MARGIN = 5.0
# Electrode spacings to study on the other side of a borehole.
_BESIDE = 4
# A column thinner than this part of its neighbor is not made.
_THIN = 0.05
# The margin is this many times larger for pole-pole measurements.
_LONE = 10.0
# How the rows go under the hills.
TERRAINS = ("follow", "flatten", "slope")


class Mesh2D:
    """A section of the ground cut in cells, under the topography.

    Cells are counted from left to right, then down. The properties of
    the ground are arrays with one value for each cell.

    Parameters
    ----------
    x : array-like
        Limits of the columns (m).
    depth : array-like
        Limits of the rows under the ground surface (m), from 0.
    elevation : array-like, optional
        Elevation of the ground at each ``x`` (m). Flat by default.
    deep : array-like, optional
        The surface that the rows follow far below, at each ``x`` (m).
        By default, all the rows are parallel to the ground.
    fade : float, optional
        Depth over which the rows leave the shape of the ground for
        that of ``deep`` (m).

    Attributes
    ----------
    n_cells : int
        Number of cells.
    shape : tuple of int
        Rows and columns.
    centers : DataFrame
        ``x``, ``depth`` and ``elevation`` of the center of each cell.
    inside : ndarray of bool
        Cells under the survey. The others are there so that the
        current can flow around.

    Examples
    --------
    >>> import watex as wx
    >>> survey = wx.make_survey(n_electrodes=24, spacing=5)
    >>> mesh = wx.Mesh2D.from_survey(survey)
    >>> ground = mesh.fill(100)
    >>> ground[mesh.box(x=(40, 60), depth=(4, 12))] = 10
    """

    def __init__(
        self,
        x: ArrayLike,
        depth: ArrayLike,
        *,
        elevation: ArrayLike | None = None,
        deep: ArrayLike | None = None,
        fade: float | None = None,
    ) -> None:
        self.x = check_series(x, "x", min_size=2, increasing=True)
        self.depth = check_series(
            depth, "depth", min_size=2, increasing=True
        )
        if self.depth[0] != 0:
            raise ValidationError(
                "`depth` must start at 0, the ground surface."
            )
        self.elevation = (
            np.zeros(len(self.x))
            if elevation is None
            else check_series(elevation, "elevation")
        )
        if len(self.elevation) != len(self.x):
            raise ValidationError(
                f"`elevation` needs {len(self.x)} values, one for "
                f"each `x`. Got {len(self.elevation)}."
            )
        self.deep, self.fade = None, fade
        if deep is not None:
            self.deep = check_series(deep, "deep")
            relief = self.elevation - self.deep
            if not fade or fade <= -relief.min():
                raise ValidationError(
                    "`fade` must be more than the depth of the "
                    "valleys, or the rows would cross each other."
                )
        self.shape = len(self.depth) - 1, len(self.x) - 1
        self.n_cells = self.shape[0] * self.shape[1]
        self.inside = np.ones(self.n_cells, dtype=bool)

    @classmethod
    @validate_params(
        {
            "cells": COUNT,
            "depth": [*POSITIVE, None],
            "terrain": [StrOptions(TERRAINS)],
        }
    )
    def from_survey(
        cls,
        survey: ElectricalSurvey,
        *,
        cells: int = 4,
        depth: float | None = None,
        terrain: str = "follow",
        rows: ArrayLike = (),
    ) -> Mesh2D:
        """Make a mesh that suits a survey.

        Parameters
        ----------
        survey : ElectricalSurvey
            Its electrodes and topography are used.
        cells : int, default=4
            Cells between two electrodes. More cells are more precise
            and slower.
        depth : float, optional
            Depth of the part to study (m). By default, 1.5 times the
            deepest measurement.
        terrain, rows
            As in :meth:`from_stations`.

        Returns
        -------
        Mesh2D

        Notes
        -----
        With electrodes in boreholes, the cells have the same size
        down to the deepest one, and the part to study goes some
        electrode spacings beyond the first and the last borehole.
        """
        ground = survey.topography
        line = ground["x"], ground["elevation"]
        if survey.buried:
            mesh = cls._around_boreholes(
                survey, cells, depth, terrain, rows
            )
        else:
            if depth is None:
                depth = 1.5 * survey.pseudo_position()["depth"].max()
            mesh = cls.from_stations(
                survey.stations,
                depth=depth,
                topography=line,
                cells=cells,
                terrain=terrain,
                rows=rows,
            )
        if survey.water is None:
            return mesh
        # Without a column just there, the water would end too soon
        # or too far.
        return mesh._with_columns(
            survey.water.shores(ground), survey.stations, line
        )

    @classmethod
    def _around_boreholes(
        cls,
        survey: ElectricalSurvey,
        cells: int,
        depth: float | None,
        terrain: str,
        rows: ArrayLike,
    ) -> Mesh2D:
        """Make a mesh with a node at each electrode."""
        if cells < 1:
            raise ValidationError("`cells` must be 1 or more.")
        if terrain != "follow":
            raise ValidationError(
                f"`terrain`={terrain!r} is not for electrodes in "
                "boreholes: the rows must meet them. Use 'follow'."
            )
        place, under = survey.stations, np.unique(survey.depth)
        if len(place) < 2:
            raise ValidationError(
                "All the electrodes are in one borehole, so nothing "
                "tells the left from the right. Add electrodes on "
                "the ground or in another borehole."
            )
        deepest, step = under[-1], survey.spacing / cells
        if depth is None:
            depth = 1.25 * deepest
            up = (survey.depth[survey.data[[*"abmn"]]] == 0).all(
                axis=1
            )
            if up.any():
                seen = survey.pseudo_position()["depth"][up].max()
                depth = max(depth, 1.5 * seen)
        depth = max(depth, deepest + survey.spacing)
        # Two poles alone depend on the ground very far away.
        lone = (survey.data[["b", "n"]] == -1).all(axis=1).any()
        far = max(np.ptp(place), deepest)
        far *= _MARGIN * (_LONE if lone else 1)
        # An electrode of a borehole sees both sides of it.
        more = min(_BESIDE * survey.spacing, np.ptp(place) / 2)
        holes = survey.electrodes["x"][survey.depth > 0].to_numpy()
        ends = [
            place[0] - more * (holes.min() == place[0]),
            place[-1] + more * (holes.max() == place[-1]),
        ]
        inner = _between(np.unique([ends[0], *place, ends[1]]), step)
        side = _growing(step, _OUTSIDE, far)[1:]
        x = np.concatenate(
            [inner[0] - side[::-1], inner, inner[-1] + side]
        )
        levels = _between(np.unique([0.0, *under]), step)
        more = _growing(step, _DEEPER, depth - levels[-1])[1:]
        levels = np.append(levels, levels[-1] + more)
        bottom = levels[-1]
        last = levels[-1] - levels[-2]
        under_all = _growing(last, _OUTSIDE, far)[1:]
        levels = np.append(levels, bottom + under_all)
        levels = through(levels, rows, fixed=under)
        wanted = depth if np.isin(depth, rows) else bottom
        bottom = levels[np.abs(levels - wanted).argmin()]
        ground = survey.topography
        height = np.interp(x, ground["x"], ground["elevation"])
        mesh = cls(x, levels, elevation=height)
        middle = (x[1:] + x[:-1]) / 2
        across = (middle > ends[0]) & (middle < ends[1])
        mesh.inside = np.outer(levels[1:] <= bottom, across).ravel()
        return mesh

    @classmethod
    @validate_params(
        {
            "depth": POSITIVE,
            "cells": COUNT,
            "terrain": [StrOptions(TERRAINS)],
        }
    )
    def from_stations(
        cls,
        stations: ArrayLike,
        *,
        depth: float,
        topography: tuple[ArrayLike, ArrayLike] | None = None,
        cells: int = 4,
        terrain: str = "follow",
        rows: ArrayLike = (),
    ) -> Mesh2D:
        """Make a mesh with a node at each station of a line.

        Parameters
        ----------
        stations : array-like
            Positions on the line (m), in order.
        depth : float
            Depth of the part to study (m).
        topography : tuple of array-like, optional
            Positions and elevations of the ground (m). Flat by
            default.
        cells : int, default=4
            Cells between two stations.
        terrain : {"follow", "flatten", "slope"}, default="follow"
            Under a hill, the rows are parallel to the ground; or they
            become horizontal with depth; or parallel to the general
            slope of the line.
        rows : array-like, optional
            Depths where the mesh must have a limit (m).

        Returns
        -------
        Mesh2D
        """
        if cells < 1:
            raise ValidationError("`cells` must be 1 or more.")
        place = check_series(
            stations, "stations", min_size=2, increasing=True
        )
        gaps = np.diff(place)
        unit = float(np.median(gaps))
        # Large gaps get more cells, and small ones not fewer.
        parts = np.maximum(np.ceil(gaps / unit - 0.25), 1) * cells
        inner = [
            np.linspace(left, right, int(n), endpoint=False)
            for left, right, n in zip(
                place[:-1], place[1:], parts, strict=True
            )
        ]
        far = _MARGIN * np.ptp(place)
        step = unit / cells
        side = _growing(step, _OUTSIDE, far)[1:]
        x = np.concatenate(
            [
                place[0] - side[::-1],
                *inner,
                place[-1:],
                place[-1] + side,
            ]
        )
        # The potential changes fast under the electrodes.
        down = _growing(step / 2, _DEEPER, depth)
        under = _growing(down[-1] - down[-2], _OUTSIDE, far)[1:]
        levels = np.concatenate([down, down[-1] + under])
        levels = through(levels, rows)
        # A last row that was asked is the end of the part to study.
        end = depth if np.isin(depth, rows) else down[-1]
        bottom = levels[np.abs(levels - end).argmin()]
        height, deep, fade = None, None, None
        if topography is not None:
            height = np.interp(x, *topography)
            if terrain != "follow":
                deep = _deep_shape(x, height, place, terrain)
                relief = np.abs(height - deep).max()
                fade = max(bottom / 3, 1.3 * relief)
        mesh = cls(x, levels, elevation=height, deep=deep, fade=fade)
        # By rows, whose true depth changes when they do not follow
        # the ground.
        middle = (x[1:] + x[:-1]) / 2
        across = (middle > place[0]) & (middle < place[-1])
        mesh.inside = np.outer(levels[1:] <= bottom, across).ravel()
        return mesh

    def _with_columns(
        self,
        places: NDArray,
        fixed: NDArray,
        ground: tuple[ArrayLike, ArrayLike],
    ) -> Mesh2D:
        """Return the mesh with a limit of columns at each place.

        A limit that is very close moves there, if it is not one of
        the ``fixed`` ones: very thin cells are not exact.
        """
        x = self.x.copy()
        for place in places:
            if not x[0] < place < x[-1]:
                continue
            right = int(np.searchsorted(x, place))
            thin = _THIN * (x[right] - x[right - 1])
            near = int(np.abs(x - place).argmin())
            if abs(x[near] - place) > thin:
                x = np.insert(x, right, place)
            elif not np.isclose(x[near], fixed).any():
                x[near] = place
        return self._on_columns(x, np.interp(x, *ground))

    def _on_columns(self, x: NDArray, elevation: NDArray) -> Mesh2D:
        """Return the same rows, with other columns."""
        deep = None
        if self.deep is not None:
            deep = np.interp(x, self.x, self.deep)
        mesh = Mesh2D(
            x,
            self.depth,
            elevation=elevation,
            deep=deep,
            fade=self.fade,
        )
        middle = (x[1:] + x[:-1]) / 2
        old = np.searchsorted(self.x[1:-1], middle)
        inside = self.inside.reshape(self.shape)[:, old]
        mesh.inside = inside.ravel()
        return mesh

    def halved(self) -> Mesh2D:
        """Return the same ground with four cells in each one."""
        x, depth = (
            np.sort(np.append(v, (v[1:] + v[:-1]) / 2))
            for v in (self.x, self.depth)
        )
        mesh = self._on_columns(
            x, np.interp(x, self.x, self.elevation)
        )
        out = Mesh2D(
            x,
            depth,
            elevation=mesh.elevation,
            deep=mesh.deep,
            fade=mesh.fade,
        )
        inside = mesh.inside.reshape(mesh.shape)
        out.inside = np.repeat(inside, 2, axis=0).ravel()
        return out

    def __repr__(self) -> str:
        rows, columns = self.shape
        return f"Mesh2D({rows} rows, {columns} columns)"

    @property
    def centers(self) -> pd.DataFrame:
        """Center of each cell."""
        x = (self.x[1:] + self.x[:-1]) / 2
        depth = (self.depth[1:] + self.depth[:-1]) / 2
        ground = (self.elevation[1:] + self.elevation[:-1]) / 2
        columns, rows = np.meshgrid(x, depth)
        if self.deep is not None:
            # A row is not everywhere at the same depth.
            rows = np.interp(x, self.x, self.elevation) - self.height(
                columns, rows
            )
        return pd.DataFrame(
            {
                "x": columns.ravel(),
                "depth": rows.ravel(),
                "elevation": (ground - rows).ravel(),
            }
        )

    @property
    def nodes(self) -> NDArray[np.float64]:
        """Position ``x`` and elevation of the corners of the cells."""
        x = np.broadcast_to(self.x, (len(self.depth), len(self.x)))
        height = self.height(x, self.depth[:, None])
        return np.column_stack([x.ravel(), height.ravel()])

    def height(self, x: ArrayLike, row: ArrayLike) -> NDArray:
        """Return the elevation of points of the rows.

        ``row`` is the depth of the row where the rows are parallel to
        the ground.
        """
        ground = np.interp(x, self.x, self.elevation)
        if self.deep is None:
            return ground - row
        deep = np.interp(x, self.x, self.deep)
        near = np.exp(-np.asarray(row) / self.fade)
        return deep + (ground - deep) * near - row

    def fill(self, value: complex) -> NDArray:
        """Return an array with the same value in each cell."""
        return np.full(self.n_cells, value, dtype=type(value * 1.0))

    def box(
        self,
        *,
        x: tuple[float, float] = (-np.inf, np.inf),
        depth: tuple[float, float] = (0, np.inf),
    ) -> NDArray[np.bool_]:
        """Return True for the cells whose center is in a rectangle.

        Parameters
        ----------
        x : tuple of float, optional
            Left and right limits (m). All the line by default.
        depth : tuple of float, optional
            Upper and lower limits under the ground surface (m).
        """
        place = self.centers
        return (
            place["x"].between(*x) & place["depth"].between(*depth)
        ).to_numpy()

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        values: ArrayLike,
        ax: Axes | None = None,
        *,
        label: str = "Resistivity (ohm.m)",
        levels: ArrayLike | None = None,
    ) -> Axes:
        """Draw a property of the ground under the survey.

        Parameters
        ----------
        values : array-like
            One value for each cell.
        %(ax)s
        label : str, default="Resistivity (ohm.m)"
            Name of the property.
        %(levels)s

        Returns
        -------
        matplotlib Axes
        """
        from ..plotting import (
            draw_scale,
            new_axes,
            section_colors,
            section_levels,
        )

        values = np.asarray(values)
        if values.shape != (self.n_cells,):
            raise ValidationError(
                f"`values` needs {self.n_cells} values, one for each "
                f"cell. Got an array of shape {values.shape}."
            )
        ax = new_axes(ax, (9, 3.6))
        shown = self.inside.reshape(self.shape)
        rows = np.flatnonzero(shown.any(axis=1))
        columns = np.flatnonzero(shown.any(axis=0))
        part = (
            slice(rows[0], rows[-1] + 2),
            slice(columns[0], columns[-1] + 2),
        )
        grid = self.nodes.reshape(len(self.depth), len(self.x), 2)[
            part
        ]
        shown = values.reshape(self.shape)[
            rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1
        ]
        if levels is None:
            levels = section_levels(shown, log=bool(shown.min() > 0))
        colors, norm = section_colors(levels)
        ax.pcolormesh(
            grid[..., 0], grid[..., 1], shown, cmap=colors, norm=norm
        )
        draw_scale(ax, levels, label)
        ax.plot(grid[0, :, 0], grid[0, :, 1], color="#333333", lw=1)
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Elevation (m)")
        return ax


def _growing(step: float, factor: float, end: float) -> NDArray:
    """Return limits from 0 to ``end`` or more, further and further."""
    out = [0.0]
    while out[-1] < end:
        out.append(out[-1] + step)
        step *= factor
    return np.array(out)


def _between(places: NDArray, step: float) -> NDArray:
    """Cut the gaps in two parts or more, of ``step`` at most."""
    parts = [
        np.linspace(
            left,
            right,
            max(2, int(np.ceil((right - left) / step - 0.01))),
            endpoint=False,
        )
        for left, right in zip(places[:-1], places[1:], strict=True)
    ]
    return np.concatenate([*parts, places[-1:]])


def through(
    levels: NDArray, wanted: ArrayLike, *, fixed: ArrayLike = (0.0,)
) -> NDArray:
    """Move the nearest limits to the depths that are wanted.

    The limits at the depths ``fixed`` stay where they are.
    """
    out = levels.copy()
    kept = [0.0, *np.asarray(fixed, dtype=float)]
    for depth in np.unique(np.asarray(wanted, dtype=float)):
        if not 0 < depth < levels[-1]:
            continue
        near = int(np.abs(out - depth).argmin())
        if out[near] == depth:
            kept.append(depth)
            continue
        if np.isin(out[near], kept):
            near = int(np.searchsorted(out, depth))
            out = np.insert(out, near, depth)
        out[near] = depth
        kept.append(depth)
    return out


def _deep_shape(
    x: NDArray, height: NDArray, place: NDArray, terrain: str
) -> NDArray:
    """Return the surface that the deep rows follow."""
    inside = (x >= place[0]) & (x <= place[-1])
    line = np.linspace(place[0], place[-1], 200)
    ground = np.interp(line, x[inside], height[inside])
    if terrain == "flatten":
        return np.full(len(x), ground.mean())
    slope = np.polyfit(line, ground, 1)
    return np.polyval(slope, np.clip(x, place[0], place[-1]))
