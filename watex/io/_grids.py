"""Grids of values: Geosoft, Surfer and ArcGIS."""

from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike, PathLike
from ..compat.sklearn import (
    POSITIVE,
    YES_NO,
    StrOptions,
    validate_params,
)
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import check_series, find_columns
from ._geosoft import to_float
from ._shapes import check_crs, write_prj

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_EMPTY = -1e32
_SURFER = 1.70141e38


class MapGrid:
    """Values at regular places of a map.

    :func:`watex.make_grid` makes it from measurements, and
    :func:`watex.read_grid` from a file.

    Parameters
    ----------
    x, y : array-like
        Easting of the columns and northing of the rows (m), from
        small to large, each with a constant step.
    values : array-like of shape (n_rows, n_columns)
        The values. The first row is the south, and ``nan`` is empty.
    name : str, default="value"
        What the values are, such as ``"resistivity"``.
    crs : int or str, optional
        Coordinate system, as an EPSG code such as 32629.

    Attributes
    ----------
    x, y, values : ndarray
        The grid.
    name : str
    crs : int or None

    Examples
    --------
    >>> import numpy as np
    >>> import watex as wx
    >>> x, y = np.arange(0, 101, 10.0), np.arange(0, 51, 10.0)
    >>> values = np.tile(np.linspace(100, 1100, 11), (6, 1))
    >>> grid = wx.MapGrid(x, y, values, name="resistivity")
    >>> grid
    MapGrid(resistivity, 6 rows, 11 columns, step 10 m)
    >>> grid.area(600)
    2500.0
    """

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        values: ArrayLike,
        *,
        name: str = "value",
        crs: int | str | None = None,
    ) -> None:
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.name = str(name)
        self.crs = check_crs(crs)
        shape = (self.y.size, self.x.size)
        if self.values.shape != shape or min(shape) < 2:
            raise ValidationError(
                "`values` must have one row for each y and one column "
                f"for each x, at least 2 of each: got "
                f"{self.values.shape} for {shape}."
            )
        for axis, places in (("x", self.x), ("y", self.y)):
            steps = np.diff(places)
            if not (
                steps.min() > 0
                and np.allclose(steps, steps.mean(), rtol=1e-3)
            ):
                raise ValidationError(
                    f"`{axis}` must grow with a constant step."
                )

    @property
    def step(self) -> tuple[float, float]:
        """Distance between two columns, and between two rows (m)."""
        return (
            float(np.ptp(self.x) / (self.x.size - 1)),
            float(np.ptp(self.y) / (self.y.size - 1)),
        )

    def __repr__(self) -> str:
        rows, columns = self.values.shape
        dx, dy = self.step
        size = f"{dx:g}" if np.isclose(dx, dy) else f"{dx:g} x {dy:g}"
        return (
            f"MapGrid({self.name}, {rows} rows, {columns} columns, "
            f"step {size} m)"
        )

    def to_frame(self) -> pd.DataFrame:
        """Return one row for each filled place of the grid."""
        x, y = np.meshgrid(self.x, self.y)
        frame = pd.DataFrame(
            {
                "easting": x.ravel(),
                "northing": y.ravel(),
                self.name: self.values.ravel(),
            }
        )
        return frame.dropna(ignore_index=True)

    @validate_params(
        {"format": [StrOptions({"geosoft", "surfer"}), None]}
    )
    def save(
        self, path: PathLike, *, format: str | None = None
    ) -> Path:
        """Write the grid for Geosoft, ArcGIS, QGIS or Surfer.

        Parameters
        ----------
        path : str or path-like
            ``.grd`` for Geosoft or Surfer, ``.asc`` for ArcGIS and
            QGIS, ``.xyz`` or ``.csv`` for a table.
        format : {"geosoft", "surfer"}, optional
            Which ``.grd``. By default, Geosoft.

        Returns
        -------
        Path
            The file. With a ``crs``, an ``.asc`` has a ``.prj``
            beside it. Geosoft keeps the coordinate system in its own
            file: choose it in Oasis montaj.
        """
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".grd":
            write = (
                _write_surfer if format == "surfer" else _write_geosoft
            )
            write(self, path)
        elif suffix == ".asc":
            _write_ascii(self, path)
            write_prj(path, self.crs)
        elif suffix in (".xyz", ".csv"):
            from ._shapes import export_map

            export_map(self.to_frame(), path)
        else:
            raise ValidationError(
                f"WATex cannot write a grid as {path.suffix!r}. Use "
                ".grd, .asc, .xyz or .csv."
            )
        return path

    def area(self, level: float, *, above: bool = True) -> float:
        """Return the area above a level (m2), or below it.

        Parameters
        ----------
        level : float
            The value at the edge.
        above : bool, default=True
            False for the area below the level.

        Returns
        -------
        float
        """
        rings = [
            ring
            for parts in self._find_parts(level, above)
            for ring in parts
        ]
        # The holes turn the other way, so that they are taken away.
        return float(abs(sum(map(_measure, rings))))

    def outline(
        self, level: float, *, above: bool = True
    ) -> pd.DataFrame:
        """Return the edges of the zones above a level, or below it.

        Parameters
        ----------
        level : float
            The value at the edge.
        above : bool, default=True
            False for the zones below the level.

        Returns
        -------
        DataFrame
            ``shape``, the number of the zone, from the largest one,
            ``part`` (0 for the outside, then the holes), ``easting``,
            ``northing`` and ``area`` (m2). Write it with
            :func:`watex.export_map` and ``shape="polygon"``.
        """
        zones = [
            (abs(sum(map(_measure, parts))), parts)
            for parts in self._find_parts(level, above)
        ]
        zones.sort(key=lambda zone: -zone[0])
        tables = [
            pd.DataFrame(
                {
                    "shape": number,
                    "part": part,
                    "easting": ring[:, 0],
                    "northing": ring[:, 1],
                    "area": size,
                }
            )
            for number, (size, parts) in enumerate(zones, 1)
            for part, ring in enumerate(parts)
        ]
        if not tables:
            side = "above" if above else "below"
            raise SurveyError(
                f"No value of the grid is {side} {level:g}. Values go "
                f"from {np.nanmin(self.values):.4g} to "
                f"{np.nanmax(self.values):.4g}."
            )
        return pd.concat(tables, ignore_index=True)

    def plot(
        self,
        ax: Axes | None = None,
        *,
        log: bool | None = None,
        cmap: str = "viridis",
        levels: int = 24,
        label: str | None = None,
    ) -> Axes:
        """Draw the grid.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.
        log : bool, optional
            Logarithmic colors. By default, for a resistivity.
        cmap : str, default="viridis"
            Colors.
        levels : int, default=24
            Number of colors.
        label : str, optional
            Name of the color bar. By default, the name of the grid.

        Returns
        -------
        matplotlib Axes
        """
        from ..plotting._map import draw_grid

        log = is_resistivity(self.name) if log is None else log
        return draw_grid(self, ax, log, cmap, levels, label)

    def _find_parts(
        self, level: float, above: bool
    ) -> list[list[np.ndarray]]:
        from contourpy import FillType, contour_generator

        x0, y0 = self.x[0], self.y[0]
        lines = contour_generator(
            self.x - x0,
            self.y - y0,
            np.ma.masked_invalid(self.values),
            fill_type=FillType.OuterOffset,
        )
        low, high = (level, np.inf) if above else (-np.inf, level)
        points, offsets = lines.filled(low, high)
        return [
            [
                part + [x0, y0]
                for part in np.split(p.astype(float), o[1:-1])
            ]
            for p, o in zip(points, offsets, strict=True)
        ]


def _measure(ring: np.ndarray) -> float:
    x, y = (ring - ring[0]).T
    return float((x[:-1] * y[1:] - x[1:] * y[:-1]).sum() / 2)


@validate_params(
    {
        "step": [*POSITIVE, None],
        "log": [*YES_NO, None],
        "reach": [*POSITIVE, None],
    }
)
def make_grid(
    data: pd.DataFrame,
    values: str = "resistivity",
    *,
    step: float | None = None,
    log: bool | None = None,
    reach: float | None = None,
    crs: int | str | None = None,
) -> MapGrid:
    """Make a regular grid from the measurements of a map.

    The values between the stations come from a smooth surface that
    goes through the measurements. With ``log``, it never gives a
    resistivity below zero.

    Parameters
    ----------
    data : DataFrame
        One row for each station, with ``easting`` and ``northing``,
        or ``x`` and ``y``, in metres.
    values : str, default="resistivity"
        The column to put on the grid.
    step : float, optional
        Distance between two places of the grid (m). By default, a
        quarter of the usual distance between the lines.
    log : bool, optional
        Work with the logarithm of the values. By default, for a
        resistivity.
    reach : float, optional
        Places farther than this from every station stay empty (m). By
        default, 0.7 times the usual distance between the lines.
    crs : int or str, optional
        Coordinate system, as an EPSG code such as 32629.

    Returns
    -------
    MapGrid

    See Also
    --------
    read_grid : Read a grid from a file.
    plot_map : Draw the stations.

    Notes
    -----
    A grid has more numbers than the survey, but not more knowledge.
    Between two lines, it is a guess.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> across, along = np.arange(0, 201, 50), np.arange(0, 201, 10)
    >>> x, y = np.meshgrid(across, along)
    >>> survey = pd.DataFrame({"x": x.ravel(), "y": y.ravel()})
    >>> survey["resistivity"] = 100 + 2.0 * survey["x"]
    >>> wx.make_grid(survey, step=10)
    MapGrid(resistivity, 21 rows, 21 columns, step 10 m)
    """
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import Delaunay, KDTree, QhullError

    if values not in data:
        raise SurveyError(
            f"`values`: column {values!r} not found. Columns are: "
            f"{', '.join(map(str, data.columns))}."
        )
    names = ("easting", "northing")
    found, _ = find_columns(data, names, ())
    table = pd.DataFrame(
        {
            "x": check_series(data[found["easting"]], "easting"),
            "y": check_series(data[found["northing"]], "northing"),
            "z": pd.to_numeric(
                data[values], errors="coerce"
            ).to_numpy(),
        }
    ).dropna()
    # Two values at one place have no smooth surface.
    table = table.groupby(["x", "y"], as_index=False)["z"].mean()
    places = table[["x", "y"]].to_numpy()
    z = table["z"].to_numpy()
    log = is_resistivity(values) if log is None else log
    if log:
        if (z <= 0).any():
            raise SurveyError(
                f"`log` needs values above zero in {values!r}."
            )
        z = np.log(z)
    center = places.mean(axis=0)
    places = places - center
    try:
        corners = places[Delaunay(places).simplices]
    except (QhullError, ValueError):
        raise SurveyError(
            "A grid needs at least three stations that are not on "
            "one straight line."
        ) from None
    sides = np.linalg.norm(corners - np.roll(corners, 1, 1), axis=2)
    between = float(np.median(sides.max(axis=1)))
    step = float(f"{between / 4:.1g}") if step is None else step
    reach = 0.7 * between if reach is None else reach
    # Round places are easier to compare with other maps.
    low = np.floor((places.min(axis=0) + center) / step) * step
    high = np.ceil((places.max(axis=0) + center) / step) * step
    count = np.round((high - low) / step).astype(int) + 1
    if count.prod() > 4_000_000:
        raise ValidationError(
            f"`step` = {step:g} m gives {count.prod():,} places. "
            "Take a larger one."
        )
    x, y = (
        low[i] + step * np.arange(max(count[i], 2)) for i in (0, 1)
    )
    wanted = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    wanted = wanted - center
    near = KDTree(places).query(wanted)[0] <= reach
    out = np.full(len(wanted), np.nan)
    surface = RBFInterpolator(
        places / between,
        z,
        kernel="linear",
        neighbors=60 if len(z) > 60 else None,
    )
    out[near] = surface(wanted[near] / between)
    out = np.exp(out) if log else out
    return MapGrid(
        x, y, out.reshape(y.size, x.size), name=values, crs=crs
    )


def is_resistivity(name: str) -> bool:
    return bool(re.match(r"rho|res", str(name), re.IGNORECASE))


def read_grid(
    path: PathLike,
    *,
    name: str = "value",
    crs: int | str | None = None,
) -> MapGrid:
    """Read a grid of Geosoft, Surfer or ArcGIS.

    Parameters
    ----------
    path : str or path-like
        ``.grd`` of Geosoft Oasis montaj, plain or compressed, or of
        Surfer 6 and 7, or an ``.asc`` text of ArcGIS.
    name : str, default="value"
        What the values are. With ``"resistivity"``, the colors of
        the plot are logarithmic.
    crs : int or str, optional
        Coordinate system, as an EPSG code such as 32629.

    Returns
    -------
    MapGrid

    See Also
    --------
    make_grid : Make a grid from measurements.
    read_geosoft : Databases of Geosoft.

    Examples
    --------
    >>> import watex as wx
    >>> grid = wx.read_grid("quarry.grd")  # doctest: +SKIP
    """
    path = Path(path)
    raw = path.read_bytes()
    readers = {
        b"DSAA": _read_surfer_text,
        b"DSBB": _read_surfer6,
        b"DSRB": _read_surfer7,
    }
    if re.match(rb"\s*n(cols|rows)\b", raw[:20], re.IGNORECASE):
        read = _read_ascii
    else:
        read = readers.get(raw[:4], _read_geosoft)
    try:
        x, y, values = read(raw)
    except SurveyError:
        raise
    except (struct.error, KeyError, ValueError, zlib.error):
        raise SurveyError(
            f"{path.name!r} is damaged, or is not a grid of Geosoft, "
            "Surfer or ArcGIS."
        ) from None
    return MapGrid(x, y, values, name=name, crs=crs)


Grid = tuple[np.ndarray, np.ndarray, np.ndarray]


def _axis(start: float, step: float, count: int) -> np.ndarray:
    return start + step * np.arange(count)


_KINDS = {
    (1, 0): "u1",
    (1, 1): "i1",
    (2, 0): "<u2",
    (2, 1): "<i2",
    (4, 0): "<u4",
    (4, 1): "<i4",
    (4, 2): "<f4",
    (8, 2): "<f8",
}


def _read_geosoft(raw: bytes) -> Grid:
    size, sign, n_x, n_y, order = struct.unpack("<5i", raw[:20])
    dx, dy, x0, y0, turn, base, factor = struct.unpack(
        "<7d", raw[20:76]
    )
    kind = _KINDS.get((size % 1024, sign))
    if (
        kind is None
        or size not in (size % 1024, 1024 + size % 1024)
        or order not in (1, -1)
        or min(n_x, n_y) < 1
        or factor == 0
    ):
        raise ValueError("header")
    if turn:
        raise SurveyError(
            f"This grid is turned by {turn:g} degrees, which WATex "
            "does not read. Export it as XYZ from Oasis montaj."
        )
    data = raw[512:]
    if size > 1024:
        data = _unpack(raw)
    cells = np.frombuffer(data, kind, n_x * n_y)
    values = to_float(cells) / factor + base
    if order == 1:
        values = values.reshape(n_y, n_x)
    else:
        values = values.reshape(n_x, n_y).T
    return _axis(x0, dx, n_x), _axis(y0, dy, n_y), values


def _unpack(raw: bytes) -> bytes:
    _, kind, count, _ = struct.unpack("<4i", raw[512:528])
    if kind != 2:
        raise SurveyError(
            "This grid has a compression that WATex does not read. "
            "Save it from Oasis montaj without compression."
        )
    end = 528 + 8 * count
    places = struct.unpack(f"<{count}q", raw[528:end])
    sizes = struct.unpack(f"<{count}i", raw[end : end + 4 * count])
    # Each block starts with 16 bytes that are not data.
    return b"".join(
        zlib.decompress(raw[p + 16 : p + n])
        for p, n in zip(places, sizes, strict=True)
    )


def _write_geosoft(grid: MapGrid, path: Path) -> None:
    values = grid.values
    known = values[np.isfinite(values)]
    if not known.size:
        known = np.zeros(1)
    rows, columns = values.shape
    head = struct.pack("<5i", 4, 2, columns, rows, 1)
    head += struct.pack(
        "<7d", *grid.step, grid.x[0], grid.y[0], 0, 0, 1
    )
    title = grid.name.encode("ascii", "replace")[:47]
    head += title.ljust(48, b"\0") + bytes(16)
    head += struct.pack("<5i", 0, 0, 0, 0, np.isfinite(values).sum())
    head += struct.pack(
        "<4fd",
        *(known.min(), known.max(), np.median(known), known.mean()),
        known.var(),
    )
    data = np.where(np.isfinite(values), values, _EMPTY)
    path.write_bytes(
        head.ljust(512, b"\0") + data.astype("<f4").tobytes()
    )


def _read_surfer_text(raw: bytes) -> Grid:
    numbers = np.array(raw.decode("ascii").split()[1:], dtype=float)
    n_x, n_y = numbers[:2].astype(int)
    values = numbers[8:].reshape(n_y, n_x)
    return (
        np.linspace(*numbers[2:4], n_x),
        np.linspace(*numbers[4:6], n_y),
        np.where(values >= _SURFER, np.nan, values),
    )


def _read_surfer6(raw: bytes) -> Grid:
    n_x, n_y, *limits = struct.unpack("<2h6d", raw[4:56])
    values = np.frombuffer(raw, "<f4", n_x * n_y, 56).astype(float)
    values[values >= _SURFER] = np.nan
    return (
        np.linspace(*limits[:2], n_x),
        np.linspace(*limits[2:4], n_y),
        values.reshape(n_y, n_x),
    )


def _read_surfer7(raw: bytes) -> Grid:
    blocks, at = {}, 0
    while at + 8 <= len(raw):
        name, size = struct.unpack("<4si", raw[at : at + 8])
        blocks[name] = raw[at + 8 : at + 8 + size]
        at += 8 + size
    n_y, n_x, x0, y0, dx, dy, _, _, turn, empty = struct.unpack(
        "<2i8d", blocks[b"GRID"][:72]
    )
    if turn:
        raise SurveyError("WATex does not read a turned grid.")
    values = np.frombuffer(blocks[b"DATA"], "<f8", n_x * n_y).copy()
    values[values >= empty] = np.nan
    return (
        _axis(x0, dx, n_x),
        _axis(y0, dy, n_y),
        values.reshape(n_y, n_x),
    )


def _write_surfer(grid: MapGrid, path: Path) -> None:
    values = np.where(np.isfinite(grid.values), grid.values, _SURFER)
    known = grid.values[np.isfinite(grid.values)]
    limits = (
        *((grid.x[0], grid.x[-1]), (grid.y[0], grid.y[-1])),
        (known.min(), known.max()) if known.size else (0, 0),
    )
    rows = ["DSAA", f"{grid.x.size} {grid.y.size}"]
    rows += [f"{a:.12g} {b:.12g}" for a, b in limits]
    rows += [" ".join(f"{v:.8g}" for v in row) for row in values]
    path.write_text("\n".join([*rows, ""]), encoding="ascii")


def _read_ascii(raw: bytes) -> Grid:
    head: dict[str, Any] = {}
    rows = raw.decode("ascii").splitlines()
    while rows and re.match(r"\s*[A-Za-z]", rows[0]):
        name, value = rows.pop(0).split()
        head[name.lower()] = float(value)
    n_x, n_y = int(head["ncols"]), int(head["nrows"])
    step = head["cellsize"]
    # The file gives the corner of the first cell, or its middle.
    x0, y0 = (
        head[f"{c}llcenter"]
        if f"{c}llcenter" in head
        else head[f"{c}llcorner"] + step / 2
        for c in "xy"
    )
    values = np.array(" ".join(rows).split(), dtype=float)
    values[values == head.get("nodata_value", -9999)] = np.nan
    # The first row of the file is the north.
    return (
        _axis(x0, step, n_x),
        _axis(y0, step, n_y),
        values.reshape(n_y, n_x)[::-1],
    )


def _write_ascii(grid: MapGrid, path: Path) -> None:
    dx, dy = grid.step
    if not np.isclose(dx, dy):
        raise ValidationError(
            "An .asc file needs the same step in x and y, got "
            f"{dx:g} and {dy:g} m."
        )
    head = {
        "ncols": grid.x.size,
        "nrows": grid.y.size,
        "xllcorner": f"{grid.x[0] - dx / 2:.12g}",
        "yllcorner": f"{grid.y[0] - dx / 2:.12g}",
        "cellsize": f"{dx:.12g}",
        "NODATA_value": -9999,
    }
    values = np.where(np.isfinite(grid.values), grid.values, -9999)
    rows = [f"{name} {value}" for name, value in head.items()]
    rows += [" ".join(f"{v:.8g}" for v in row) for row in values[::-1]]
    path.write_text("\n".join([*rows, ""]), encoding="ascii")
