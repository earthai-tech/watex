"""The 3D model of a site, from a program of mines or AutoCAD."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from ..api.docs import SHARED_DOCS
from ..api.typing import NDArray, PathLike
from ..boreholes import Boreholes
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..interpretation._build import _read_places
from ..plotting._style import new_axes
from ._dxf_read import read_dxf
from ._omf_read import read_omf
from ._shapes import Mesh, Paths, Points, Shape, Volume

_KINDS = {
    Points: "points",
    Paths: "lines",
    Mesh: "surface",
    Volume: "blocks",
}
_PLACE = ["easting", "northing", "elevation"]
#: Two pieces of a borehole that are closer touch each other (m).
_NEAR = 0.01
#: The names of the column that has the boreholes, without signs.
_HOLES = ("holeid", "hole", "bhid", "dhid", "holename", "borehole")
#: Places that are compared with the triangles together.
_SOME = 200


class SiteModel:
    """The surfaces, lines, places and blocks of a 3D file.

    :func:`~watex.read_model` makes it. ``site["Topography"]`` is one
    shape, as a table.

    Parameters
    ----------
    shapes : iterable
        What the file holds.
    name : str
        Name of the site.
    log : iterable of str
        What was left out.

    Attributes
    ----------
    names : list of str
        The names of the shapes, in the order of the file.
    log : list of str
        What could not be read, and what to check.
    """

    def __init__(
        self,
        shapes: Iterable[Shape],
        name: str = "",
        log: Iterable[str] = (),
    ) -> None:
        self.name = name
        self.log = list(log)
        self.shapes: dict[str, Shape] = {}
        for shape in shapes:
            word = shape.name
            if word in self.shapes:
                word = f"{shape.name} ({_KINDS[type(shape)]})"
            count, base = 1, word
            while word in self.shapes:
                count += 1
                word = f"{base} {count}"
            shape.name = word
            self.shapes[word] = shape

    @property
    def names(self) -> list[str]:
        return list(self.shapes)

    def __repr__(self) -> str:
        kinds = [_KINDS[type(s)] for s in self.shapes.values()]
        many = {"points": "sets of points", "blocks": "block models"}
        many |= {"lines": "sets of lines", "surface": "surfaces"}
        one = {"points": "set of points", "blocks": "block model"}
        one |= {"lines": "set of lines", "surface": "surface"}
        count = {k: kinds.count(k) for k in _KINDS.values()}
        parts = [
            f"{n} {(one if n == 1 else many)[k]}"
            for k, n in count.items()
            if n
        ]
        name = f"{self.name}: " if self.name else ""
        return f"SiteModel({name}{', '.join(parts) or 'empty'})"

    def __len__(self) -> int:
        return len(self.shapes)

    def __iter__(self) -> Iterator[str]:
        return iter(self.shapes)

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.to_frame(name)

    def _get(self, name: str, *kinds: type) -> Any:
        if name not in self.shapes:
            near = ", ".join(map(repr, self.names[:12]))
            more = ", ..." if len(self) > 12 else ""
            raise ValidationError(
                f"There is no {name!r}. The file has: {near}{more}."
            )
        shape = self.shapes[name]
        if kinds and not isinstance(shape, kinds):
            raise ValidationError(
                f"{name!r} is a set of {_KINDS[type(shape)]}."
                if not isinstance(shape, Mesh)
                else f"{name!r} is a surface."
            )
        return shape

    def summarize(self) -> pd.DataFrame:
        """Return the kind, the size, the values and the limits."""
        rows = []
        for shape in self.shapes.values():
            places = _corners(shape)
            row: dict[str, Any] = {
                "kind": _KINDS[type(shape)],
                "count": _count(shape),
                "values": ", ".join(_every_value(shape)),
            }
            for i, axis in enumerate(_PLACE):
                row[f"{axis}_min"] = places[:, i].min()
                row[f"{axis}_max"] = places[:, i].max()
            rows.append(row)
        return pd.DataFrame(
            rows, index=pd.Index(self.names, name="name")
        )

    def to_frame(self, name: str) -> pd.DataFrame:
        """Return one shape as a table.

        Parameters
        ----------
        name : str
            One of ``names``.

        Returns
        -------
        DataFrame
            One row for each point, each corner of a surface, each
            piece of a line with both of its ends, or each block with
            its middle. The values have the names of the file.
        """
        shape = self._get(name)
        if isinstance(shape, Volume):
            places = _middles(shape)
            values = {k: v.ravel() for k, v in shape.values.items()}
        elif isinstance(shape, Paths):
            start, end = (
                shape.places[shape.segments[:, i]] for i in (0, 1)
            )
            out = pd.DataFrame(start, columns=_PLACE)
            out[[f"{c}_end" for c in _PLACE]] = end
            values = {**shape.labels, **shape.values}
            return _add(out, values)
        elif isinstance(shape, Mesh):
            places, values = shape.places, shape.spots
        else:
            places, values = shape.places, shape.values
        return _add(pd.DataFrame(places, columns=_PLACE), values)

    def find_heights(self, name: str, places: Any) -> NDArray:
        """Return the elevation of a surface at some places.

        Parameters
        ----------
        name : str
            A surface, such as the topography.
        places : array-like of shape (n, 2) or DataFrame
            Easting and northing (m).

        Returns
        -------
        ndarray of shape (n,)
            Where the surface is folded, its highest place. NaN
            beside the surface.
        """
        mesh = self._get(name, Mesh)
        if isinstance(places, pd.DataFrame):
            places = places[["easting", "northing"]]
        flat = np.asarray(places, float).reshape(-1, 2)
        corner = mesh.places[mesh.triangles]
        low = corner[:, :, :2].min(axis=1)
        high = corner[:, :, :2].max(axis=1)
        out = np.full(len(flat), np.nan)
        for start in range(0, len(flat), _SOME):
            some = flat[start : start + _SOME, None]
            near = (some >= low) & (some <= high)
            row, face = np.nonzero(near.all(axis=2))
            part, inside = _weigh(corner[face], some[row, 0])
            height = (part * corner[face][:, :, 2]).sum(axis=1)
            here = out[start : start + _SOME]
            np.fmax.at(here, row[inside], height[inside])
        return out

    def find_ground(
        self, name: str, path: Any, *, spacing: float = 5.0
    ) -> pd.DataFrame:
        """Return the topography of a line from a surface.

        Parameters
        ----------
        name : str
            The surface of the ground.
        path : array-like of shape (n, 2)
            Easting and northing of the ends of the line, or of more
            of its points.
        spacing : float, default=5.0
            Distance between two points of the ground (m).

        Returns
        -------
        DataFrame
            ``x`` along the line, horizontal (m), and ``elevation``,
            for :func:`~watex.read_ert` or ``with_topography``.
        """
        if not spacing > 0:
            raise ValidationError("`spacing` must be more than 0.")
        path, along = _read_path(path)
        count = int(np.ceil(along[-1] / spacing - 1e-9)) + 1
        x = np.union1d(np.linspace(0, along[-1], count), along)
        flat = np.column_stack(
            [np.interp(x, along, path[:, i]) for i in (0, 1)]
        )
        height = self.find_heights(name, flat)
        known = np.isfinite(height)
        if not known.any():
            raise ValidationError(
                f"The line is beside {name!r}. Are both in the same "
                "coordinate system?"
            )
        if not (known[0] and known[-1]):
            raise ValidationError(
                f"{name!r} covers the line only from "
                f"{x[known][0]:.0f} to {x[known][-1]:.0f} m."
            )
        return pd.DataFrame({"x": x, "elevation": height})[known]

    def cut(self, name: str, path: Any) -> pd.DataFrame:
        """Cut a surface with an upright section.

        Parameters
        ----------
        name : str
            A surface, such as the bottom of a rock.
        path : array-like of shape (n, 2)
            Easting and northing of the ends of the section, or of
            more of its points.

        Returns
        -------
        DataFrame
            Pieces of lines: ``x`` and ``elevation`` of their starts,
            ``x_end`` and ``elevation_end`` of their ends (m). Empty
            if the surface does not cross the section.
        """
        mesh = self._get(name, Mesh)
        path, along = _read_path(path)
        corner = mesh.places[mesh.triangles]
        found = [np.empty((0, 4))]
        for i in range(len(path) - 1):
            long = along[i + 1] - along[i]
            if not long:
                continue
            way = (path[i + 1] - path[i]) / long
            from_start = corner[:, :, :2] - path[i]
            x = from_start @ way
            side = from_start @ [-way[1], way[0]]
            # A corner on the section is a little beside it, so that
            # each triangle has zero or two sides that cross.
            side = np.where(side == 0, 1e-9, side)
            above = side > 0
            some = above.any(axis=1) & ~above.all(axis=1)
            some &= (x.max(axis=1) >= 0) & (x.min(axis=1) <= long)
            piece = _cross(x[some], corner[some][:, :, 2], side[some])
            piece = _shorten(piece, long)
            piece[:, [0, 2]] += along[i]
            found.append(piece)
        columns = ["x", "elevation", "x_end", "elevation_end"]
        return pd.DataFrame(np.concatenate(found), columns=columns)

    @with_docs(SHARED_DOCS)
    def plot_cut(
        self,
        path: Any,
        names: Iterable[str] | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the surfaces along a section, such as over an ERT.

        Parameters
        ----------
        path : array-like of shape (n, 2)
            Easting and northing of the ends of the section, or of
            more of its points.
        names : iterable of str, optional
            The surfaces. By default, all of those that cross it.
        %(ax)s
            Give that of ``ert.plot("section")`` if the line has its
            topography: both are in metres along the line and in
            elevation.

        Returns
        -------
        Axes
        """
        new = ax is None
        ax = new_axes(ax)
        if names is None:
            names = [
                n for n, s in self.shapes.items() if type(s) is Mesh
            ]
        names = [names] if isinstance(names, str) else list(names)
        drawn = False
        for i, name in enumerate(names):
            table = self.cut(name, path)
            if table.empty:
                continue
            gap = np.full(len(table), np.nan)
            x, high = (
                np.column_stack([table[c], table[f"{c}_end"], gap])
                for c in ("x", "elevation")
            )
            ax.plot(
                x.ravel(),
                high.ravel(),
                color=f"C{i % 10}",
                lw=1.8,
                label=name,
                scalex=new,
                scaley=new,
            )
            drawn = True
        if not drawn:
            raise ValidationError("No surface crosses this section.")
        ax.legend(loc="best", fontsize="small")
        if new:
            ax.set_xlabel("Distance (m)")
            ax.set_ylabel("Elevation (m)")
        return ax

    def to_boreholes(
        self, name: str | None = None, *, hole: str | None = None
    ) -> Boreholes:
        """Return the boreholes that the lines are.

        The mining programs write the samples of boreholes as pieces
        of lines at their true places. The depths and the directions
        come back from them.

        Parameters
        ----------
        name : str, optional
            The lines. By default, all of those that have the names
            of boreholes and at least one value.
        hole : str, optional
            The column with these names, such as ``"holeid"``. By
            default, it is found.

        Returns
        -------
        Boreholes
            Its table is called ``samples``. Several sets of lines
            give a table each, with their names. The depths are the
            columns ``from`` and ``to`` of the file, or else the
            lengths from the collar. Without the collars, they start
            at the first piece of each borehole, and ``log`` says it.
        """
        if name is None:
            return self._join_boreholes(hole)
        shape = self._get(name, Paths)
        column = _find_holes(shape, hole)
        if column is None:
            raise ValidationError(
                f"{name!r} has no column with the names of the "
                "boreholes. Give `hole`, one of: "
                f"{', '.join(_every_value(shape)) or 'none'}."
            )
        return _make_boreholes(
            self.to_frame(name), column, self._tops()
        )

    def _join_boreholes(self, hole: str | None) -> Boreholes:
        """Return the boreholes of all the lines that have values."""
        lines = [
            n
            for n, s in self.shapes.items()
            if isinstance(s, Paths) and _find_holes(s, hole)
        ]
        if not lines:
            raise ValidationError("No lines have names of boreholes.")
        # Paths without values say nothing more than the samples.
        full = [n for n in lines if _has_values(self.shapes[n], hole)]
        every = [
            self.to_boreholes(n, hole=hole) for n in full or lines
        ]
        if len(every) == 1:
            return every[0]
        tops = pd.concat([b.collars for b in every])
        tops = tops.sort_values("length", ascending=False)
        tops = tops.drop_duplicates("hole").sort_values("hole")
        # The directions come from the table with the most pieces.
        ways: dict[str, pd.DataFrame] = {}
        for one in every:
            for name, rows in one.directions.groupby("hole"):
                if name not in ways or len(ways[name]) < len(rows):
                    ways[name] = rows
        out = Boreholes(
            {
                n: b.tables["samples"]
                for n, b in zip(full or lines, every, strict=True)
            },
            tops.reset_index(drop=True),
            pd.concat(ways.values(), ignore_index=True),
        )
        for one in every:
            out.log += [t for t in one.log if t not in out.log]
        return out

    def _tops(self) -> dict[str, NDArray]:
        """Return the collars that the file gives as points."""
        out: dict[str, NDArray] = {}
        for shape in self.shapes.values():
            column = isinstance(shape, Points) and _find_holes(shape)
            if column and "collar" in shape.name.lower():
                names = map(str, shape.values[column])
                out.update(zip(names, shape.places, strict=True))
        return out

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        names: Iterable[str] | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the map of the site.

        Parameters
        ----------
        names : iterable of str, optional
            What to draw. By default, everything.
        %(ax)s

        Returns
        -------
        Axes
        """
        ax = new_axes(ax, (7, 7))
        names = self.names if names is None else names
        names = [names] if isinstance(names, str) else list(names)
        for i, name in enumerate(names):
            shape = self._get(name)
            look = {"color": f"C{i % 10}", "label": name}
            if isinstance(shape, Points):
                x, y = shape.places[:, :2].T
                ax.plot(x, y, "o", ms=3, zorder=4, **look)
                continue
            if isinstance(shape, Paths):
                ends = shape.places[shape.segments][:, :, :2]
            elif isinstance(shape, Mesh):
                ends = shape.places[_outline(shape)][:, :, :2]
            else:
                ring = _corners(shape)[[0, 1, 3, 2, 0], :2]
                ends = np.stack([ring[:-1], ring[1:]], axis=1)
            gap = np.full((len(ends), 1, 2), np.nan)
            line = np.concatenate([ends, gap], axis=1)
            high = 3 if isinstance(shape, Paths) else 2
            line = line.reshape(-1, 2).T
            ax.plot(*line, lw=1, zorder=high, **look)
        ax.set_aspect("equal")
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.ticklabel_format(useOffset=False, style="plain")
        if 1 < len(names) <= 12:
            ax.legend(loc="best", fontsize="small")
        return ax


def read_model(path: PathLike) -> SiteModel:
    """Read the 3D file of Leapfrog, AutoCAD or another program.

    Parameters
    ----------
    path : str or path-like
        ``.omf``, the Open Mining Format 0.9 that Leapfrog writes:
        surfaces, lines, points, block models and their values. Or
        ``.dxf``, an ASCII drawing of any version of AutoCAD: each
        layer gives its points and texts, its lines and its faces.

    Returns
    -------
    SiteModel
        Its ``log`` says what was left out.

    See Also
    --------
    write_model : Write the results for these programs.

    Notes
    -----
    The coordinates stay as they are. No file says its coordinate
    system, and many drawings say a wrong unit: compare the
    coordinates with yours.

    Save a ``.dwg`` drawing as ``.dxf`` in AutoCAD first. A Leapfrog
    project does not open either: export what you need as OMF.

    Examples
    --------
    >>> import watex as wx
    >>> site = wx.read_model("site.omf")  # doctest: +SKIP
    >>> ground = site.find_ground(
    ...     "Topography", [(500, 200), (575, 200)]
    ... )  # doctest: +SKIP
    >>> holes = site.to_boreholes()  # doctest: +SKIP
    """
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".dwg":
        raise ValidationError(
            f"{path.name} is a DWG drawing. In AutoCAD, use Save As "
            "and choose DXF."
        )
    if kind not in (".omf", ".dxf"):
        raise ValidationError(
            f"{path.name}: give an .omf or a .dxf file."
        )
    if not path.exists():
        raise ValidationError(f"There is no file {str(path)!r}.")
    read = read_omf if kind == ".omf" else read_dxf
    shapes, log = read(path)
    shapes = [s for s in shapes if _count(s)]
    if not shapes:
        raise ValidationError(
            f"{path.name} has nothing that WATex reads. "
            + " ".join(log)
        )
    return SiteModel(shapes, path.stem, log)


def _count(shape: Shape) -> int:
    if isinstance(shape, Volume):
        return int(np.prod([len(s) for s in shape.sizes]))
    if isinstance(shape, Mesh):
        return len(shape.triangles)
    if isinstance(shape, Paths):
        return len(shape.segments)
    return len(shape.places)


def _every_value(shape: Shape) -> list[str]:
    names = [
        *getattr(shape, "labels", {}),
        *shape.values,
        *getattr(shape, "spots", {}),
    ]
    return list(dict.fromkeys(names))


def _add(table: pd.DataFrame, values: dict[str, Any]) -> pd.DataFrame:
    """Add columns. One that has a taken name gets a longer one."""
    more = {}
    for name, column in values.items():
        while name in table or name in more:
            name = f"{name} 2"
        more[name] = column
    return pd.concat([table, pd.DataFrame(more, table.index)], axis=1)


def _corners(shape: Shape) -> NDArray:
    """Return the places, or the eight corners of the blocks."""
    if not isinstance(shape, Volume):
        return shape.places
    long = [[0.0, s.sum()] for s in shape.sizes]
    # The first side is the slowest: 0, 1, 3, 2 go around from above.
    w, u, v = np.meshgrid(long[2], long[0], long[1], indexing="ij")
    local = np.column_stack([u.ravel(), v.ravel(), w.ravel()])
    return shape.origin + local @ shape.axes


def _middles(shape: Volume) -> NDArray:
    middle = [np.cumsum(s) - s / 2 for s in shape.sizes]
    grid = np.meshgrid(*middle, indexing="ij")
    local = np.column_stack([g.ravel() for g in grid])
    return shape.origin + local @ shape.axes


def _weigh(corner: NDArray, place: NDArray) -> tuple[NDArray, NDArray]:
    """Return the part of each corner, and which are inside."""
    a, b, c = (corner[:, i, :2] for i in range(3))
    one, two, way = b - a, c - a, place - a

    def cross(p: NDArray, q: NDArray) -> NDArray:
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]

    size = cross(one, two)
    with np.errstate(divide="ignore", invalid="ignore"):
        second = cross(way, two) / size
        third = cross(one, way) / size
    part = np.column_stack([1 - second - third, second, third])
    with np.errstate(invalid="ignore"):
        inside = (part >= -1e-9).all(axis=1) & np.isfinite(size)
    return part, inside & (size != 0)


def _read_path(path: Any) -> tuple[NDArray, NDArray]:
    path = np.asarray(_read_places("section", path), float)
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if len(path) < 2 or not step.sum():
        raise ValidationError("Give two different places or more.")
    return path, np.append(0.0, np.cumsum(step))


def _cross(x: NDArray, high: NDArray, side: NDArray) -> NDArray:
    """Return where two sides of each triangle cross the section."""
    after = np.roll(np.arange(3), -1)
    other = side[:, after]
    crossed = (side > 0) != (other > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        part = side / (side - other)
        there = x + part * (x[:, after] - x)
        up = high + part * (high[:, after] - high)
    both = np.stack([there, up], axis=-1)[crossed]
    return both.reshape(-1, 4)


def _shorten(piece: NDArray, long: float) -> NDArray:
    """Keep the part of each piece between 0 and ``long``."""
    x, z, x_end, z_end = piece.T
    way = x_end - x
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = -x / way, (long - x) / way
    upright = way == 0
    first = np.where(upright, 0, np.minimum(low, high)).clip(0, 1)
    last = np.where(upright, 1, np.maximum(low, high)).clip(0, 1)
    keep = (last > first) & (~upright | ((x >= 0) & (x <= long)))
    rise = z_end - z
    out = np.column_stack(
        [
            x + first * way,
            z + first * rise,
            x + last * way,
            z + last * rise,
        ]
    )
    return out[keep]


def _outline(mesh: Mesh) -> NDArray:
    """Return the sides that limit a surface, seen from above.

    They are those of one triangle only, and those between a triangle
    that looks up and one that looks down.
    """
    corner = mesh.places[mesh.triangles]
    a, b = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    up = a[:, 0] * b[:, 1] > a[:, 1] * b[:, 0]
    side = mesh.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    side, rows, count = np.unique(
        np.sort(side, axis=1),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    ups = np.bincount(
        rows.ravel(), np.repeat(up, 3), minlength=len(side)
    )
    return side[(count == 1) | ((ups > 0) & (ups < count))]


# The boreholes.


def _find_holes(
    shape: Points | Paths, hole: str | None = None
) -> str | None:
    names = _every_value(shape)
    if hole is not None:
        return hole if hole in names else None
    for name in names:
        plain = "".join(c for c in name.lower() if c.isalnum())
        if plain in _HOLES:
            return name
    return None


def _has_values(shape: Paths, hole: str | None) -> bool:
    names = {n.lower() for n in _every_value(shape)}
    column = str(_find_holes(shape, hole)).lower()
    return bool(names - {column, "from", "to", "depth", "line"})


def _make_boreholes(
    table: pd.DataFrame, column: str, tops: dict[str, NDArray]
) -> Boreholes:
    ends = [f"{c}_end" for c in _PLACE]
    samples, collars, ways, late = [], [], [], []
    table = table[table[column].astype(str).str.strip() != ""]
    for hole, rows in table.groupby(table[column].astype(str)):
        start = rows[_PLACE].to_numpy(float)
        end = rows[ends].to_numpy(float)
        top = tops.get(hole)
        rows, start, end, top = _put_in_order(rows, start, end, top)
        long = np.linalg.norm(end - start, axis=1)
        before = np.vstack([top, end[:-1]])
        gap = np.linalg.norm(start - before, axis=1)
        gap[gap < _NEAR] = 0
        depth = np.cumsum(gap + np.append(0, long[:-1]))
        if {"from", "to"} <= set(rows):
            # The file says the true depths.
            depth = rows["from"].to_numpy(float)
            long = rows["to"].to_numpy(float) - depth
        elif hole not in tops:
            late.append(hole)
        part = rows.drop(columns=[*_PLACE, *ends, column])
        part = part.drop(
            columns=["hole", "from", "to", "depth"], errors="ignore"
        )
        part.insert(0, "hole", hole)
        part.insert(1, "from", depth.round(3))
        part.insert(2, "to", (depth + long).round(3))
        if part.shape[1] == 3:
            # A table of boreholes needs something at each depth.
            part["piece"] = np.arange(1, len(part) + 1)
        samples.append(part)
        size = np.linalg.norm(end - start, axis=1)
        way = (end - start) / np.where(size, size, 1)[:, None]
        azimuth = np.degrees(np.arctan2(way[:, 0], way[:, 1])) % 360
        dip = np.degrees(np.arcsin(np.clip(-way[:, 2], -1, 1)))
        azimuth[dip > 89.99] = 0
        ways.append(
            pd.DataFrame(
                {
                    "hole": hole,
                    "depth": (depth + long / 2).round(3),
                    "azimuth": azimuth,
                    "dip": dip,
                }
            )
        )
        collars.append(
            [hole, *top, (depth + long)[-1], azimuth[0], dip[0]]
        )
    names = ["hole", *_PLACE, "length", "azimuth", "dip"]
    found = pd.concat(samples, ignore_index=True)
    out = Boreholes(
        {"samples": found},
        pd.DataFrame(collars, columns=names),
        pd.concat(ways, ignore_index=True),
    )
    if late:
        out.log.append(
            f"{len(late)} boreholes have no collar in the file: their "
            "depth starts at their first sample."
        )
    return out


def _put_in_order(
    rows: pd.DataFrame,
    start: NDArray,
    end: NDArray,
    top: NDArray | None,
) -> tuple[pd.DataFrame, NDArray, NDArray, NDArray]:
    """Sort the pieces from the collar down."""
    if top is None:
        every = np.vstack([start, end])
        top = every[every[:, 2].argmax()]
    far = [np.linalg.norm(p - top, axis=1) for p in (start, end)]
    back = far[0] > far[1]
    start, end = (
        np.where(back[:, None], end, start),
        np.where(back[:, None], start, end),
    )
    order = np.argsort(np.minimum(*far), kind="stable")
    return rows.iloc[order], start[order], end[order], top
