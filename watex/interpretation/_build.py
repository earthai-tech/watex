from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay, QhullError, cKDTree

from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import NOT_NEGATIVE, POSITIVE, validate_params
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import find_columns
from . import _kriging
from ._block import GroundBlock, Known, Sheet

# Resistivity changes by factors, so its logarithm is used.
_LOG = ("resistivity",)
_PROPERTIES = ("resistivity", "chargeability", "phase")
# Cells from one side of the block to the other, and from the top.
_CELLS, _LAYERS = 40, 20
_MOST = 3000
_LONG = 0.05


@validate_params(
    {
        "cell": [*POSITIVE, None],
        "step": [*POSITIVE, None],
        "depth": [*POSITIVE, None],
        "margin": NOT_NEGATIVE,
    }
)
def make_block(
    lines: Mapping[str, tuple[Any, ArrayLike]],
    *,
    soundings: Mapping[str, tuple[Any, ArrayLike]] | None = None,
    topography: pd.DataFrame | None = None,
    cell: float | None = None,
    step: float | None = None,
    depth: float | None = None,
    margin: float = 0.0,
) -> GroundBlock:
    """Join lines and soundings into one block of the ground.

    Each line is hidden in turn and found from the others. This tells
    how fast the ground changes between the lines, and how large the
    errors are there, so that each cell has its own uncertainty.

    Parameters
    ----------
    lines : mapping
        For each name, a fitted :class:`~watex.ERT` or
        :class:`~watex.IP` and its path: ``(ert, path)``. The path has
        the points (easting, northing) from the first electrode to
        the last one, in metres. Two are enough for a straight line.
        A table with ``easting`` and ``northing`` is accepted too.
    soundings : mapping, optional
        For each name, ``(sounding, (easting, northing))``. The
        sounding is a fitted :class:`~watex.VerticalSounding`, or a
        table with ``top``, ``bottom`` (m) and ``resistivity``, such
        as the electrical log of a borehole.
    topography : DataFrame, optional
        ``easting``, ``northing`` and ``elevation`` of points of the
        ground (m). By default, that of the lines.
    cell : float, optional
        Side of the cells (m). By default, 40 cells on the longest
        side of the block.
    step : float, optional
        Height of the cells (m). By default, 20 cells to the bottom.
    depth : float, optional
        Bottom of the block (m). By default, where half of the lines
        still have measurements.
    margin : float, default=0.0
        How far the block goes outside of the lines (m).

    Returns
    -------
    GroundBlock
        The values, their uncertainty and the drawings.

    See Also
    --------
    TargetBodies : Find rock, water or ore in the block.

    Notes
    -----
    Each line is inverted alone, in two dimensions, and the block
    joins the results. It is not an inversion in three dimensions: a
    body beside a line can appear under it. Where two lines cross,
    ``crossings`` compares them.

    Examples
    --------
    >>> import numpy as np
    >>> import watex as wx
    >>> plan = wx.make_survey(n_electrodes=16, spacing=5)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> rock = mesh.box(depth=(6, np.inf))
    >>> line = wx.Ground2D(mesh, np.where(rock, 900, 90)).simulate(
    ...     plan, random_state=0
    ... )
    >>> ert = wx.ERT().fit(line)
    >>> block = wx.make_block(
    ...     {
    ...         "P1": (ert, [(0, 0), (75, 0)]),
    ...         "P2": (ert, [(0, 50), (75, 50)]),
    ...         "P3": (ert, [(37, -10), (37, 65)]),
    ...     },
    ...     cell=5,
    ... )
    >>> block.shape
    (20, 16, 16)
    >>> block.crossings[["line", "other"]].to_numpy().tolist()
    [['P1', 'P3'], ['P2', 'P3']]
    """
    log: list[str] = []
    tracks = {
        str(name): _read_line(str(name), *_pair(name, item), log)
        for name, item in lines.items()
    }
    points = {
        str(name): _read_sounding(str(name), *_pair(name, item))
        for name, item in (soundings or {}).items()
    }
    if set(tracks) & set(points):
        raise ValidationError(
            "A line and a sounding have the same name: "
            f"{(set(tracks) & set(points)).pop()!r}."
        )
    if not tracks or len(tracks) + len(points) < 2:
        raise SurveyError(
            "A block needs two lines, or a line and soundings. One "
            "line is a section."
        )
    if depth is None:
        depth = float(np.median([t.deepest for t in tracks.values()]))
    step = depth / _LAYERS if step is None else step
    levels = np.arange(step / 2, depth, step)
    paths = np.vstack(
        [t.path for t in tracks.values()]
        + [place for place, _ in points.values()]
    )
    low, high = paths.min(axis=0) - margin, paths.max(axis=0) + margin
    if cell is None:
        cell = _round(np.max(high - low) / _CELLS)
    count = np.maximum(np.ceil((high - low) / cell), 1).astype(int) + 1
    if count.prod() > 4 * _MOST:
        raise ValidationError(
            f"cell={cell:g} makes {count.prod()} cells in each layer. "
            "Use larger cells."
        )
    first = (low + high) / 2 - (count - 1) / 2 * cell
    x, y = (first[i] + cell * np.arange(count[i]) for i in (0, 1))
    grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)

    sheets = {n: t.cut(cell, levels) for n, t in tracks.items()}
    names = [
        p
        for p in _PROPERTIES
        if all(p in s.values for s in sheets.values())
    ]
    places = [s.place for s in sheets.values()]
    group = np.repeat(range(len(sheets)), [len(p) for p in places])
    logs = {
        name: _layers_at(table, levels)
        for name, (_, table) in points.items()
    }
    inside = _find_inside(
        np.vstack([*places, *(p for p, _ in points.values())]),
        grid,
        max(margin, 0.75 * cell),
    )
    known, values, error = {}, {}, {}
    shape = (len(levels), len(y), len(x))
    for name in names:
        rows = np.vstack([s.values[name] for s in sheets.values()])
        where, which = np.vstack(places), group
        if name == "resistivity" and points:
            rows = np.vstack([rows, *(v[None] for v in logs.values())])
            where = np.vstack(
                [where, *(p for p, _ in points.values())]
            )
            more = len(sheets) + np.arange(len(points))
            which = np.append(group, more)
        if name in _LOG:
            rows = np.log(rows)
        where, rows, which = _thin(where, rows, which)
        fit = _kriging.learn(where, rows, which)
        found = np.full((len(grid), len(levels)), np.nan)
        size = np.full_like(found, np.nan)
        for good, depths in _kriging.same_rows(rows):
            if good.sum() < 3:
                continue
            some, left = _kriging.predict(
                where[good],
                rows[np.ix_(good, depths)],
                grid[inside],
                fit.reach,
            )
            place = np.ix_(inside, depths)
            # No value is outside of those that were measured.
            low_, high_ = np.nanmin(rows), np.nanmax(rows)
            found[place] = np.clip(some, low_, high_)
            size[place] = np.sqrt(left * fit.variance)[:, None]
        values[name] = found.T.reshape(shape)
        error[name] = size.T.reshape(shape)
        known[name] = Known(where, rows, fit)
    away = cKDTree(np.vstack([k.place for k in known.values()]))
    distance = away.query(grid)[0]
    distance[~inside] = np.nan
    ground = _find_ground(tracks, topography)
    if topography is not None:
        # The lines stand on the same ground as the block.
        sheets = {
            n: s._replace(elevation=ground(s.place))
            for n, s in sheets.items()
        }
    return GroundBlock(
        x,
        y,
        levels,
        {n: np.exp(v) if n in _LOG else v for n, v in values.items()},
        error,
        elevation=ground(grid).reshape(shape[1:]),
        distance=distance.reshape(shape[1:]),
        sheets=sheets,
        soundings={
            n: (np.asarray(p, float).ravel(), logs[n])
            for n, (p, _) in points.items()
        },
        known=known,
        crossings=_compare(tracks, sheets, levels),
        log=log,
    )


def _pair(name: Any, item: Any) -> tuple[Any, Any]:
    try:
        model, place = item
    except (TypeError, ValueError):
        raise ValidationError(
            f"{name!r} needs two things: the fitted object and its "
            "place, such as (ert, [(0, 0), (155, 0)])."
        ) from None
    return model, place


class _Track:
    """A section and its path on the map."""

    def __init__(self, model: Any, path: NDArray) -> None:
        self.model, self.path = model, path
        table = model.section_
        where = model.survey_.pseudo_position()
        self.zone = np.column_stack([where["x"], where["depth"]])
        self.deepest = float(where["depth"].max())
        x = np.unique(table["x"])
        depth = np.unique(table["depth"])
        self.grids = {}
        for name in _PROPERTIES:
            if name not in table:
                continue
            values = table[name].to_numpy(float)
            if name in _LOG:
                values = np.log(values)
            elif name == "phase":
                # Sections show minus the phase, which is positive.
                values = -values
            self.grids[name] = RegularGridInterpolator(
                (depth, x),
                values.reshape(len(depth), len(x)),
                bounds_error=False,
                fill_value=None,
            )
        ends = np.sort(model.survey_.electrodes["x"].to_numpy())
        self.start, self.end = ends[0], ends[-1]
        parts = np.linalg.norm(np.diff(path, axis=0), axis=1)
        self.along = np.append(0, np.cumsum(parts))
        # The map and the tape can differ a little.
        self.along *= (self.end - self.start) / self.along[-1]

    def locate(self, x: NDArray) -> NDArray:
        """Return the coordinates of distances on the line."""
        return np.column_stack(
            [
                np.interp(x - self.start, self.along, self.path[:, i])
                for i in (0, 1)
            ]
        )

    def read(self, name: str, x: NDArray, depth: NDArray) -> NDArray:
        """Return values in rows of x, NaN where nothing is known."""
        every = np.stack(np.meshgrid(depth, x, indexing="xy"), axis=-1)
        out = self.grids[name](every)
        if name in _LOG:
            out = np.exp(out)
        # From the ground surface to the measurements.
        top = self.zone[self.zone[:, 1] <= np.median(self.zone[:, 1])]
        hull = np.vstack(
            [self.zone, np.column_stack([top[:, 0], 0 * top[:, 0]])]
        )
        place = every[..., ::-1].reshape(-1, 2)
        known = Delaunay(hull).find_simplex(place) >= 0
        return np.where(known.reshape(out.shape), out, np.nan)

    def cut(self, cell: float, levels: NDArray) -> Sheet:
        count = max(int(round((self.end - self.start) / cell)), 4) + 1
        x = np.linspace(self.start, self.end, count)
        ground = self.model.survey_.topography
        return Sheet(
            x,
            self.locate(x),
            np.interp(x, ground["x"], ground["elevation"]),
            {n: self.read(n, x, levels) for n in self.grids},
        )


def _read_line(
    name: str, model: Any, path: Any, log: list[str]
) -> _Track:
    if not hasattr(model, "section_") or not hasattr(model, "survey_"):
        raise ValidationError(
            f"Line {name!r} needs an ERT or IP object, after `fit`. "
            f"Got {type(model).__name__}."
        )
    path = _read_places(name, path)
    if len(path) < 2:
        raise ValidationError(
            f"Line {name!r} needs the places of both ends."
        )
    x = model.survey_.electrodes["x"]
    long = float(x.max() - x.min())
    mapped = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    if mapped == 0:
        raise ValidationError(
            f"Both ends of line {name!r} are at the same place."
        )
    if abs(mapped / long - 1) > _LONG:
        log.append(
            f"Line {name!r} is {long:g} m long, but its path on the "
            f"map is {mapped:.0f} m. It was stretched. Check the "
            "coordinates."
        )
    return _Track(model, path)


def _read_places(name: str, path: Any) -> NDArray:
    if isinstance(path, pd.DataFrame):
        found, _ = find_columns(path, ["easting", "northing"], [])
        path = path[[found["easting"], found["northing"]]]
    try:
        out = np.atleast_2d(np.asarray(path, dtype=float))
    except (TypeError, ValueError):
        out = np.empty(0)
    if (
        out.ndim != 2
        or out.shape[1] != 2
        or not np.isfinite(out).all()
    ):
        raise ValidationError(
            f"The place of {name!r} must have points (easting, "
            "northing) in metres."
        )
    return out


def _read_sounding(
    name: str, model: Any, place: Any
) -> tuple[NDArray, pd.DataFrame]:
    where = _read_places(name, place)[:1]
    if hasattr(model, "layers_") and hasattr(model, "depth_"):
        bottom = np.append(model.depth_, np.inf)
        # Under this depth, a sounding says nothing any more.
        last = 0.5 * float(model.data_["ab2"].max())
        table = pd.DataFrame(
            {
                "top": np.append(0, model.depth_),
                "bottom": np.minimum(bottom, last),
                "resistivity": model.resistivity_,
            }
        )
        return where, table
    if isinstance(model, pd.DataFrame):
        found, _ = find_columns(
            model, ["resistivity"], [], columns=None
        )
        if {"top", "bottom"} <= set(model):
            table = model[["top", "bottom", found["resistivity"]]]
            table = table.set_axis(
                ["top", "bottom", "resistivity"], axis=1
            )
            if not (table["resistivity"] > 0).all():
                raise ValidationError(
                    f"{name!r} has a resistivity that is not positive."
                )
            return where, table
    raise ValidationError(
        f"Sounding {name!r} needs a VerticalSounding after `fit`, or "
        "a table with top, bottom and resistivity."
    )


def _layers_at(table: pd.DataFrame, levels: NDArray) -> NDArray:
    out = np.full(len(levels), np.nan)
    for top, bottom, value in table.to_numpy(float):
        out[(levels >= top) & (levels < bottom)] = value
    return out


def _find_inside(
    places: NDArray, grid: NDArray, margin: float
) -> NDArray:
    """Keep the cells between the measurements, and near them."""
    near = cKDTree(places).query(grid)[0] <= margin
    try:
        return near | (Delaunay(places).find_simplex(grid) >= 0)
    except QhullError:
        return near


def _thin(
    where: NDArray, rows: NDArray, group: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Keep a number of points that is quick to solve."""
    keep = np.isfinite(rows).any(axis=1)
    where, rows, group = where[keep], rows[keep], group[keep]
    every = len(where) // 1200 + 1
    return where[::every], rows[::every], group[::every]


def _find_ground(
    tracks: Mapping[str, _Track],
    topography: pd.DataFrame | None,
) -> Callable[[NDArray], NDArray]:
    """Return a function that gives the elevation of places."""
    if topography is not None:
        wanted = ["easting", "northing", "elevation"]
        found, _ = find_columns(topography, wanted, [])
        points = topography[[found[n] for n in wanted]].to_numpy(float)
    else:
        points = []
        for track in tracks.values():
            ground = track.model.survey_.topography
            x = np.linspace(track.start, track.end, 30)
            z = np.interp(x, ground["x"], ground["elevation"])
            points.append(np.column_stack([track.locate(x), z]))
        points = np.vstack(points)
    if np.ptp(points[:, 2]) == 0:
        return lambda place: np.full(len(place), points[0, 2])
    middle, size = points[:, :2].mean(axis=0), np.ptp(points[:, :2])
    surface = RBFInterpolator(
        (points[:, :2] - middle) / size,
        points[:, 2],
        kernel="linear",
        neighbors=min(len(points), 60),
        smoothing=1e-6,
    )
    return lambda place: surface((place - middle) / size)


def _compare(
    tracks: Mapping[str, _Track],
    sheets: Mapping[str, Sheet],
    levels: NDArray,
) -> pd.DataFrame:
    """Compare the resistivity of two lines where they cross."""
    rows = []
    names = list(tracks)
    for i, one in enumerate(names):
        for other in names[i + 1 :]:
            for x, u in _cross(tracks[one], tracks[other]):
                pair = [
                    np.log(
                        tracks[n].read(
                            "resistivity", np.array([p]), levels
                        )[0]
                    )
                    for n, p in ((one, x), (other, u))
                ]
                gap = pair[1] - pair[0]
                gap = gap[np.isfinite(gap)]
                place = tracks[one].locate(np.array([x]))[0]
                rows.append(
                    {
                        "line": one,
                        "other": other,
                        "easting": place[0],
                        "northing": place[1],
                        "x": x,
                        "x_other": u,
                        "factor": float(
                            np.exp(np.sqrt(np.mean(gap**2)))
                        )
                        if gap.size
                        else np.nan,
                    }
                )
    columns = [
        *("line", "other", "easting", "northing"),
        *("x", "x_other", "factor"),
    ]
    return pd.DataFrame(rows, columns=columns)


def _cross(one: _Track, two: _Track) -> list[tuple[float, float]]:
    """Return the distances along both lines where they cross."""
    out = []
    for i in range(len(one.path) - 1):
        p, r = one.path[i], one.path[i + 1] - one.path[i]
        for j in range(len(two.path) - 1):
            q, s = two.path[j], two.path[j + 1] - two.path[j]
            across = r[0] * s[1] - r[1] * s[0]
            if across == 0:
                continue
            gap = q - p
            t = (gap[0] * s[1] - gap[1] * s[0]) / across
            u = (gap[0] * r[1] - gap[1] * r[0]) / across
            if not (0 <= t <= 1 and 0 <= u <= 1):
                continue
            x = np.interp(t, [0, 1], one.along[i : i + 2])
            y = np.interp(u, [0, 1], two.along[j : j + 2])
            pair = one.start + float(x), two.start + float(y)
            # A crossing at a point of the path is found twice.
            if not any(np.allclose(pair, old) for old in out):
                out.append(pair)
    return out


def _round(size: float) -> float:
    """Return a simple number near a size: 1, 2, 2.5 or 5."""
    power = 10 ** np.floor(np.log10(size))
    steps = np.array([1, 2, 2.5, 5, 10]) * power
    return float(steps[np.argmin(np.abs(np.log(steps / size)))])
