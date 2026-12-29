from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..api.typing import ArrayLike, NDArray, PathLike
from ..compat.sklearn import POSITIVE, StrOptions, validate_params
from ..exceptions import SurveyError, ValidationError
from . import _kriging

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

UNITS = {
    "resistivity": "Resistivity (ohm.m)",
    "chargeability": "Chargeability (mV/V)",
    "phase": "Minus phase (mrad)",
}


# What tells where a volume can be trusted.
_TRUST = ("sensitivity", "resolution", "voi")


class Sheet(NamedTuple):
    """A section as it stands in the block."""

    x: NDArray
    place: NDArray
    elevation: NDArray
    values: dict[str, NDArray]


class Known(NamedTuple):
    """The measurements of a property, and what they taught."""

    place: NDArray
    values: NDArray
    fit: _kriging.Fit


class GroundBlock:
    """A volume of the ground, made of cells.

    You get one from :func:`~watex.make_block`.

    Attributes
    ----------
    easting, northing : ndarray
        Centers of the cells (m).
    depth : ndarray
        Centers of the cells under the ground surface (m).
    values : dict of ndarray
        ``resistivity`` (ohm.m), and ``chargeability`` or minus the
        ``phase`` if all the lines have it. The axes are depth,
        northing and easting. NaN is outside of the lines.
    error : dict of ndarray
        Standard deviation of each value, of the logarithm for the
        resistivity.
    elevation, distance : ndarray
        Elevation of the ground (m), and distance to the nearest
        measurement (m), for each column of cells.
    crossings : DataFrame
        The places where two lines cross. ``factor`` is the usual
        ratio between them: 1 is a perfect agreement.
    factor : float
        Usual ratio between a hidden line and what the others tell of
        it. 1.5 means that the block is right within 50 percent
        between the lines.
    reach : float or None
        Distance from the lines (m) after which the ground is only a
        guess. The figures are pale there, and the maps are empty.
    sensitivity, resolution, voi : ndarray or None
        Only from :class:`~watex.ERT3D`, with the shape of the values.
        ``sensitivity`` is how much the data see each cell, 1 for the
        best ones. ``resolution`` is how much of a change there would
        be found at its place, from 0 to 1. ``voi`` comes from
        :meth:`ERT3D.find_reach <watex.ERT3D.find_reach>`: 0 where the
        data decide, 1 where the first guess does.
    log : list of str
        What WATex decided, and what to check.
    """

    reach: float | None = None
    sensitivity: NDArray | None = None
    resolution: NDArray | None = None
    voi: NDArray | None = None

    def __init__(
        self,
        easting: NDArray,
        northing: NDArray,
        depth: NDArray,
        values: dict[str, NDArray],
        error: dict[str, NDArray],
        *,
        elevation: NDArray,
        distance: NDArray,
        sheets: Mapping[str, Sheet],
        soundings: Mapping[str, tuple[NDArray, NDArray]],
        known: Mapping[str, Known],
        crossings: pd.DataFrame,
        log: list[str],
    ) -> None:
        self.easting, self.northing = easting, northing
        self.depth = depth
        self.values, self.error = values, error
        self.elevation, self.distance = elevation, distance
        self.crossings = crossings
        self.sheets, self.soundings = dict(sheets), dict(soundings)
        self._known = dict(known)
        hidden = self._known["resistivity"].fit.error
        self.factor = float(np.exp(np.sqrt(np.nanmean(hidden**2))))
        self.log = list(log)
        for row in crossings.itertuples():
            if row.factor > 1.5:
                self.log.append(
                    f"Lines {row.line!r} and {row.other!r} differ by "
                    f"a factor {row.factor:.1f} where they cross. "
                    "Check them there."
                )
        if self.factor > 2:
            self.log.append(
                "A hidden line is found from the others within a "
                f"factor {self.factor:.1f} only. The block is not "
                "reliable between the lines: add lines."
            )

    @property
    def shape(self) -> tuple[int, int, int]:
        """Cells in depth, to the north and to the east."""
        return self.values["resistivity"].shape

    def covered(self) -> NDArray:
        """Return the cells that the measurements reach.

        A line sees less at depth near its ends. The values there are
        only a guess, made from the nearest ones.

        Returns
        -------
        ndarray of bool
            Same shape as the values.
        """
        from ._build import _find_inside

        grid = np.stack(
            np.meshgrid(self.easting, self.northing), axis=-1
        ).reshape(-1, 2)
        near = 0.75 * self.cell[0]
        out = np.zeros(self.shape, dtype=bool)
        for i in range(len(self.depth)):
            places = [
                s.place[np.isfinite(s.values["resistivity"][:, i])]
                for s in self.sheets.values()
            ]
            places += [
                np.reshape(place, (1, 2))
                for place, values in self.soundings.values()
                if np.isfinite(values[i])
            ]
            places = np.vstack(places)
            if len(places):
                out[i] = _find_inside(places, grid, near).reshape(
                    self.shape[1:]
                )
        return out & np.isfinite(self.values["resistivity"])

    @validate_params(
        {
            "voi": [*POSITIVE, None],
            "sensitivity": [*POSITIVE, None],
            "resolution": [*POSITIVE, None],
        }
    )
    def trusted(
        self,
        *,
        voi: float | None = None,
        sensitivity: float | None = None,
        resolution: float | None = None,
    ) -> GroundBlock:
        """Return the block without what the data do not tell.

        Without an option, ``voi=0.2`` is used if
        :meth:`ERT3D.find_reach <watex.ERT3D.find_reach>` was called,
        and ``sensitivity=0.05`` otherwise.

        Parameters
        ----------
        voi : float, optional
            Keep the cells whose ``voi`` is less than this.
        sensitivity, resolution : float, optional
            Keep the cells where they are more than this.

        Returns
        -------
        GroundBlock
            A copy, empty in the other cells.
        """
        if voi is sensitivity is resolution is None:
            if self.voi is not None:
                voi = 0.2
            else:
                sensitivity = 0.05
        keep = np.isfinite(self.values["resistivity"])
        for name, limit in (
            ("voi", voi),
            ("sensitivity", sensitivity),
            ("resolution", resolution),
        ):
            if limit is None:
                continue
            values = getattr(self, name)
            if values is None:
                how = (
                    "`ERT3D.find_reach`" if name == "voi" else "ERT3D"
                )
                raise ValidationError(
                    f"This block has no {name!r}. It comes from {how}."
                )
            with np.errstate(invalid="ignore"):
                keep &= (
                    values < limit if name == "voi" else values > limit
                )
        if not keep.any():
            raise SurveyError("No cell is within these limits.")
        out = copy(self)
        out.values = {
            n: np.where(keep, v, np.nan)
            for n, v in self.values.items()
        }
        return out

    @property
    def cell(self) -> tuple[float, float]:
        """Side and height of the cells (m)."""
        side = self.easting if len(self.easting) > 1 else self.northing
        return float(side[1] - side[0]), float(2 * self.depth[0])

    @property
    def cell_volume(self) -> float:
        """Volume of a cell (m3)."""
        side, height = self.cell
        return side**2 * height

    def __repr__(self) -> str:
        side, height = self.cell
        n = int(np.isfinite(self.values["resistivity"]).sum())
        return (
            f"GroundBlock({n} cells of {side:g} x {side:g} x "
            f"{height:.3g} m, {len(self.sheets)} lines, "
            f"{len(self.soundings)} soundings)"
        )

    def chance(self, name: str, low: float, high: float) -> NDArray:
        """Return the chance that a value is between two limits.

        Parameters
        ----------
        name : str
            ``"resistivity"`` or ``"chargeability"``.
        low, high : float
            The limits. ``-inf`` and ``inf`` are accepted.
        """
        values = self._get(name)
        if name == "resistivity":
            with np.errstate(divide="ignore"):
                values = np.log(values)
                low, high = np.log(max(low, 0)), np.log(high)
        size = np.maximum(self.error[name], 1e-9)
        return norm.cdf((high - values) / size) - norm.cdf(
            (low - values) / size
        )

    def simulate(
        self, name: str, count: int, random: np.random.Generator
    ) -> NDArray:
        """Return possible blocks that agree with the measurements.

        The first axis is the number of the block.
        """
        middle = self._get(name)
        known = self._known[name]
        inside = np.isfinite(self.distance).ravel()
        grid = np.stack(
            np.meshgrid(self.easting, self.northing), axis=-1
        ).reshape(-1, 2)[inside]
        layers, columns = len(self.depth), len(grid)
        noise = random.standard_normal((layers, columns, count))
        rise = known.fit.rise
        for k in range(1, layers):
            noise[k] = (
                rise * noise[k - 1] + np.sqrt(1 - rise**2) * noise[k]
            )
        out = np.full(
            (count, layers, inside.size), np.nan, dtype=np.float32
        )
        size = np.sqrt(known.fit.variance)
        for good, depths in _kriging.same_rows(known.values):
            if good.sum() < 3:
                continue
            shape = size * _kriging.spread(
                known.place[good], grid, known.fit.reach
            )
            for k in depths:
                out[:, k, inside] = (shape @ noise[k]).T
        out = out.reshape(count, *self.shape)
        if name == "resistivity":
            return middle * np.exp(out)
        return middle + out

    def _get(self, name: str) -> NDArray:
        if name not in self.values:
            raise ValidationError(
                f"This block has no {name!r}. It has: "
                f"{', '.join(self.values)}."
            )
        return self.values[name]

    def at(self, easting: float, northing: float) -> pd.DataFrame:
        """Return the ground under a place, like a borehole.

        Parameters
        ----------
        easting, northing : float
            The place (m). The nearest column of cells is taken.

        Returns
        -------
        DataFrame
            ``depth``, each property, and the ends ``low`` and
            ``high`` of its 90 percent interval.
        """
        side = self.cell[0]
        i = int(np.argmin(np.abs(self.northing - northing)))
        j = int(np.argmin(np.abs(self.easting - easting)))
        gap = max(
            abs(self.northing[i] - northing),
            abs(self.easting[j] - easting),
        )
        if gap > side or not np.isfinite(self.distance[i, j]):
            raise SurveyError(
                f"({easting:g}, {northing:g}) is outside of the block."
            )
        out = pd.DataFrame({"depth": self.depth})
        for name, values in self.values.items():
            middle = values[:, i, j]
            size = 1.645 * self.error[name][:, i, j]
            if name == "resistivity":
                low, high = (
                    middle * np.exp(-size),
                    middle * np.exp(size),
                )
            else:
                low, high = middle - size, middle + size
            out[name] = middle
            out[f"{name}_low"], out[f"{name}_high"] = low, high
        return out

    def to_frame(self) -> pd.DataFrame:
        """Return one row for each cell, with its place and values."""
        depth, north, east = np.meshgrid(
            self.depth, self.northing, self.easting, indexing="ij"
        )
        out = {
            "easting": east.ravel(),
            "northing": north.ravel(),
            "depth": depth.ravel(),
            "elevation": (self.elevation - depth).ravel(),
            "distance": np.broadcast_to(
                self.distance, self.shape
            ).ravel(),
        }
        for name, values in self.values.items():
            out[name] = values.ravel()
            out[f"{name}_error"] = self.error[name].ravel()
        for name in _TRUST:
            values = getattr(self, name)
            if values is not None:
                out[name] = values.ravel()
        frame = pd.DataFrame(out)
        keep = frame["resistivity"].notna()
        return frame[keep].reset_index(drop=True)

    def save(self, path: PathLike, **more: ArrayLike) -> Path:
        """Write the block for another program.

        Parameters
        ----------
        path : str or path-like
            ``.vtk`` for ParaView, or ``.csv`` for
            a table.
        **more : array-like
            Other values of the cells, such as
            ``chance=bodies.chance_``.

        Returns
        -------
        Path
            The file.
        """
        path = Path(path)
        extra = {n: np.asarray(v, float) for n, v in more.items()}
        for name, values in extra.items():
            if values.shape != self.shape:
                raise ValidationError(
                    f"`{name}` has the shape {values.shape}, and the "
                    f"block {self.shape}."
                )
        if path.suffix.lower() == ".csv":
            frame = self.to_frame()
            keep = np.isfinite(self.values["resistivity"])
            for name, values in extra.items():
                frame[name] = values[keep]
            frame.round(4).to_csv(path, index=False)
        elif path.suffix.lower() == ".vtk":
            trust = {
                n: getattr(self, n)
                for n in _TRUST
                if getattr(self, n) is not None
            }
            _write_vtk(path, self, {**self.values, **trust, **extra})
        else:
            raise ValidationError(
                f"{path.name!r}: use a name that ends with .vtk or "
                ".csv."
            )
        return path

    @validate_params(
        {
            "kind": [StrOptions(["block", "fence"])],
            "name": [StrOptions(UNITS)],
            "cut": ["boolean"],
        }
    )
    def plot(
        self,
        kind: str = "block",
        ax: Axes | None = None,
        *,
        name: str = "resistivity",
        levels: ArrayLike | None = None,
        lines: Sequence[str] | None = None,
        cut: bool = True,
        height: float | None = None,
        view: tuple[float, float] | None = None,
    ) -> Axes:
        """Draw the block in three dimensions.

        Parameters
        ----------
        kind : {"block", "fence"}, default="block"
            The volume, or the lines standing as a fence, as
            :class:`~watex.View3D` draws them.
        ax : matplotlib Axes, optional
            Axes to draw on: in 3D for the volume, and usual ones for
            the fence. New ones are created by default.
        name : str, default="resistivity"
            The property to draw.
        levels : array-like, optional
            Limits between the colors.
        lines : sequence of str, optional
            The lines to draw as a fence. All by default. Leave out
            the ones in front, when they hide the others.
        cut : bool, default=True
            Take out the front corner of the block, to see inside.
        height : float, optional
            How many times the heights are larger than the distances.
            By default, WATex chooses it and writes it on the axis.
        view : tuple of float, optional
            Angles of the eye: over the ground, and around it. By
            default, (28, -60) for the volume, and the best one for
            the fence.

        Returns
        -------
        matplotlib Axes
        """
        from ._draw import draw_block
        from ._view3d import View3D

        self._get(name)
        wrong = set(lines or ()) - set(self.sheets)
        if wrong:
            raise ValidationError(
                f"No line is called {sorted(wrong)[0]!r}. The lines "
                f"are: {', '.join(self.sheets)}."
            )
        if kind == "fence":
            fence = View3D(
                self, name=name, levels=levels, height=height
            )
            return fence.plot(ax=ax, lines=lines, view=view)
        return draw_block(
            self, ax, name, levels, cut, height, view or (28, -60)
        )

    @validate_params({"name": [StrOptions(UNITS)]})
    def plot_depths(
        self,
        depths: ArrayLike | None = None,
        *,
        name: str = "resistivity",
        levels: ArrayLike | None = None,
        electrodes: ArrayLike | None = None,
        axes: Sequence[Axes] | None = None,
    ) -> Figure:
        """Draw maps of the volume at several depths.

        Parameters
        ----------
        depths : array-like, optional
            Depths of the maps (m). By default, WATex chooses three.
        name : str, default="resistivity"
            The property to draw.
        levels : array-like, optional
            Limits between the colors.
        electrodes : array-like, optional
            Easting and northing of points to draw (m), such as
            ``site.points``.
        axes : sequence of matplotlib Axes, optional
            Axes to draw on, one for each depth. New ones are created
            by default.

        Returns
        -------
        matplotlib Figure
        """
        from ..plotting import draw_depths

        title = name.capitalize()
        if name == "phase":
            title = "Minus phase"
        return draw_depths(
            self,
            {title: self._get(name)},
            depths=depths,
            levels=levels,
            label=UNITS[name],
            log=name == "resistivity",
            electrodes=None
            if electrodes is None
            else np.asarray(electrodes, dtype=float),
            axes=axes,
        )


def corners(values: NDArray) -> NDArray:
    """Return a surface at the corners of the cells."""
    padded = np.pad(values, 1, mode="edge")
    return (
        padded[:-1, :-1]
        + padded[1:, :-1]
        + padded[:-1, 1:]
        + padded[1:, 1:]
    ) / 4


def edges(centers: NDArray, size: float) -> NDArray:
    return np.append(centers - size / 2, centers[-1] + size / 2)


def _write_vtk(
    path: Path, block: GroundBlock, values: Mapping[str, NDArray]
) -> None:
    side, height = block.cell
    x, y = edges(block.easting, side), edges(block.northing, side)
    depth = np.append(0, block.depth + height / 2)
    ground = corners(block.elevation)
    z = ground - depth[:, None, None]
    y3, x3 = np.meshgrid(y, x, indexing="ij")
    points = np.stack(
        [
            np.broadcast_to(x3, z.shape),
            np.broadcast_to(y3, z.shape),
            z,
        ],
        axis=-1,
    ).reshape(-1, 3)
    layers, north, east = block.shape
    head = [
        "# vtk DataFile Version 3.0",
        "Block of the ground, by watex",
        "BINARY",
        "DATASET STRUCTURED_GRID",
        f"DIMENSIONS {east + 1} {north + 1} {layers + 1}",
        f"POINTS {len(points)} double",
    ]
    with path.open("wb") as file:
        file.write(("\n".join(head) + "\n").encode())
        file.write(points.astype(">f8").tobytes())
        file.write(f"\nCELL_DATA {np.prod(block.shape)}\n".encode())
        file.write(f"FIELD values {len(values)}\n".encode())
        for name, cells in values.items():
            title = f"{name} 1 {cells.size} float\n"
            file.write(title.encode())
            # ParaView hides these cells with a threshold.
            data = np.nan_to_num(cells, nan=-9999.0)
            file.write(data.astype(">f4").tobytes() + b"\n")
