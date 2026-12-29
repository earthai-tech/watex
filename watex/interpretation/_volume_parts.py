"""Blocks, sections and tables of an inversion in 3D."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_array, csr_array
from scipy.spatial import cKDTree

from ..api.typing import NDArray
from ..forward import SiteGrid
from ..mesh import Mesh3D
from ..survey import SiteSurvey
from ..survey._survey import POLES
from ._block import GroundBlock
from ._build import _find_inside, _round, make_block
from ._volume_settings import VolumeSettings, is_cut

# Electrodes between two lines: more leave the ground unknown there.
APART = 4
DOUBT = 0.5
# No electrode is between the lines, so a layer must go on from one
# line to the next. Without this, thin layers stop there. A grid also
# sees between its rows.
_FLAT, _FLAT_GRID = 4.0, 2.0
# Usual thickness of the first layer, and growth of the next ones.
_FIRST, _GROWTH = 0.5625, 1.25
# Most parts of the volume whose uncertainty is found.
_PARTS = 3500
# Sections through a site without lines.
_CUTS = 5


def find_layers(
    settings: VolumeSettings, unit: float, depth: float | None
) -> tuple[float, ...] | None:
    """Return the limits of the layers that the settings ask for."""
    if settings.layers is not None:
        return settings.layers
    if settings.first_layer is None and settings.layer_growth is None:
        return None
    size = (settings.first_layer or _FIRST) * unit
    growth = settings.layer_growth or _GROWTH
    out = [size]
    while out[-1] < depth:
        size *= growth
        out.append(out[-1] + size)
    return tuple(out)


class Blocks:
    """Groups of cells that have the same resistivity."""

    def __init__(
        self,
        grid: SiteGrid,
        settings: VolumeSettings,
        flatness: float,
        layers: tuple[float, ...] | None = None,
    ) -> None:
        mesh = grid.mesh
        self.grid = grid
        limits = []
        axes = mesh.along, mesh.across, mesh.depth
        size = settings.block_width * grid.unit
        for axis, some in zip(axes[:2], mesh.inside[:2], strict=True):
            some = _inside(axis, some)
            wide = np.median(np.diff(some))
            count = max(int(np.round(size / wide)), 1)
            limits.append(_join(some, count * wide))
        down = _inside(mesh.depth, mesh.inside[2])
        if layers is not None:
            last = min(layers[-1], down[-1])
            down = np.unique([0, *layers, *settings.levels, last])
            down = down[down <= last]
        elif not grid.survey.buried and len(down) > 2:
            # The two first layers are thinner than what the data see.
            if not np.isclose(down[1], settings.levels).any():
                down = np.delete(down, 1)
        limits.append(down)
        self.limits = limits
        self.shape = tuple(len(v) - 1 for v in limits)
        self.count = int(np.prod(self.shape))
        self.middle = [(v[1:] + v[:-1]) / 2 for v in limits]
        # The cells around belong to the nearest block.
        place = [
            np.searchsorted(v[1:-1], c)
            for v, c in zip(limits, mesh.centers.T, strict=True)
        ]
        self.cell = np.ravel_multi_index(place, self.shape)
        centers = np.stack(
            np.meshgrid(*self.middle, indexing="ij"), axis=-1
        ).reshape(-1, 3)
        # Easting, northing and depth.
        self.centers = np.column_stack(
            [grid.back(centers[:, :2]), centers[:, 2]]
        )
        self.settings = settings
        flat = _FLAT if grid.lines else _FLAT_GRID
        self.links = self._link(flat * flatness)

    def _link(self, flat: float) -> csr_array:
        """Return the differences, whose squares add up to a slope."""
        some = self.settings
        sizes = [np.diff(v) for v in self.limits]
        number = np.arange(self.count).reshape(self.shape)
        deep = np.arange(self.shape[2])
        layer = some.deep_smoothing**deep
        layer[0] *= some.first_smoothing
        ways = (flat, flat * some.across_smoothing, 1.0)
        rows, weights = [], []
        for axis, way in enumerate(ways):
            if self.shape[axis] < 2:
                continue
            one = np.moveaxis(number, axis, 0)[:-1]
            two = np.moveaxis(number, axis, 0)[1:]
            pairs = np.column_stack([one.ravel(), two.ravel()])
            i, j, k = np.unravel_index(pairs[:, 0], self.shape)
            place = [i, j, k]
            weight = np.full(len(pairs), way) * layer[k]
            for other, size in enumerate(sizes):
                here = size[place[other]]
                if other == axis:
                    here = 2 / (here + size[place[other] + 1])
                weight *= np.sqrt(here)
            rows.append(pairs)
            weights.append(weight)
        if not rows:
            return csr_array((0, self.count))
        rows, weights = np.vstack(rows), np.concatenate(weights)
        keep = ~self._find_cuts(rows)
        rows, weights = rows[keep], weights[keep]
        where = np.repeat(np.arange(len(rows)), 2)
        values = np.column_stack([-weights, weights]).ravel()
        return csr_array(
            coo_array(
                (values, (where, rows.ravel())),
                shape=(len(rows), self.count),
            )
        )

    def _find_cuts(self, pairs: NDArray) -> NDArray:
        """Tell which neighbors a limit separates."""
        out = np.zeros(len(pairs), dtype=bool)
        one, two = self.centers[pairs[:, 0]], self.centers[pairs[:, 1]]
        for border in self.settings.borders:
            out |= is_cut(border, one, two)
        for zone in self.settings.zones:
            if zone.sharp:
                inside = self.find(zone)
                out |= inside[pairs[:, 0]] != inside[pairs[:, 1]]
        return out

    def find(self, zone: Any) -> NDArray:
        """Tell which blocks are in a known zone."""
        return zone.contains(self.centers[:, :2], self.centers[:, 2])

    def hold(self, name: str) -> tuple[NDArray, NDArray] | None:
        """Return known values and their errors, for each block."""
        value = np.zeros(self.count)
        error = np.full(self.count, np.inf)
        for zone in self.settings.zones:
            known = getattr(zone, name)
            if known is None:
                continue
            inside = self.find(zone)
            value[inside], error[inside] = known, zone.error
        if not np.isfinite(error).any():
            return None
        return value, error

    def read(self, model: NDArray) -> Any:
        """Return a function that reads the volume."""
        plain = self.read_plain(np.asarray(model, dtype=float))
        return lambda place, depth: np.exp(plain(place, depth))

    def read_plain(self, values: NDArray) -> Any:
        """Return a function that reads other values of the blocks."""
        # An axis with one block does not change.
        axes = [
            v if len(v) > 1 else np.array([v[0] - 1, v[0] + 1])
            for v in self.middle
        ]
        table = values.reshape(self.shape)
        for i, v in enumerate(self.middle):
            if len(v) == 1:
                table = np.repeat(table, 2, axis=i)
        field = RegularGridInterpolator(axes, table)

        def read(place: NDArray, depth: NDArray) -> NDArray:
            """Return values, one row for each depth."""
            some = np.empty((len(depth), len(place), 3))
            some[..., :2], some[..., 2] = place, depth[:, None]
            low, high = zip(
                *((v[0], v[-1]) for v in axes), strict=True
            )
            some = np.clip(some, low, high)
            out = field(some)
            # The limits of a known zone are not blurred.
            sharp = np.zeros(out.shape, dtype=bool)
            for zone in self.settings.zones:
                plan = self.grid.back(place)
                for i, one in enumerate(depth):
                    sharp[i] |= zone.contains(
                        plan, np.full(len(plan), one)
                    )
            if sharp.any():
                out[sharp] = field(some[sharp], method="nearest")
            return out

        return read

    def group(self) -> NDArray:
        """Return parts of the volume, few enough for a full matrix."""
        wide = 1
        while True:
            shape = [
                -(-n // wide) if i < 2 else n
                for i, n in enumerate(self.shape)
            ]
            if np.prod(shape) <= _PARTS:
                break
            wide += 1
        i, j, k = np.unravel_index(np.arange(self.count), self.shape)
        return np.ravel_multi_index((i // wide, j // wide, k), shape)


def _inside(axis: NDArray, some: slice) -> NDArray:
    return axis[some.start : some.stop + 1]


def _join(limits: NDArray, size: float) -> NDArray:
    """Keep the limits that are at least ``size`` apart."""
    out = [limits[0]]
    for limit in limits[1:]:
        if limit - out[-1] >= 0.99 * size:
            out.append(limit)
    out[-1] = limits[-1]
    if len(out) == 1:
        out = [limits[0], limits[-1]]
    return np.array(out)


def join_block(
    grid: SiteGrid,
    reads: dict[str, Any],
    cell: float | None,
    log: list[str],
    deep: float | None = None,
) -> GroundBlock:
    """Return the volume in cells that follow the map.

    It goes down to the deepest measurement, or to ``deep``.
    """
    survey = grid.survey
    where = survey.pseudo_position()
    cuts = (
        _along_lines(grid, where)
        if grid.lines
        else _through(grid, where)
    )
    last = max(float(c.zone["depth"].max()) for c in cuts.values())
    if deep is None:
        deep = last
    for cut in cuts.values():
        cut.zone = cut.zone.assign(
            depth=cut.zone["depth"] * deep / last
        )
    depth = np.linspace(0, deep, 41)
    sections = {}
    for name, cut in cuts.items():
        down, along = np.meshgrid(depth, cut.x, indexing="ij")
        at = grid.move(cut.place)
        table = pd.DataFrame(
            {"x": along.ravel(), "depth": down.ravel()}
            | {
                # A section holds the phase itself, negative.
                name: (-1 if name == "phase" else 1)
                * read(at, depth).ravel()
                for name, read in reads.items()
            }
        )
        some = SimpleNamespace(
            electrodes=pd.DataFrame({"x": cut.x}),
            topography=pd.DataFrame(
                {"x": cut.x, "elevation": survey.ground(cut.place)}
            ),
            pseudo_position=lambda cut=cut: cut.zone,
        )
        sections[name] = (
            SimpleNamespace(section_=table, survey_=some),
            cut.place,
        )
    if cell is None:
        size = np.ptp(grid.place[grid.near, :2], axis=0)
        cell = max(grid.unit / 2, _round(size.max() / 60))
    ground = survey.topography
    block = make_block(
        sections,
        topography=ground if len(ground) > 2 else None,
        cell=cell,
        margin=0.0 if grid.lines else grid.unit / 2,
    )
    place = np.stack(
        np.meshgrid(block.easting, block.northing), axis=-1
    ).reshape(-1, 2)
    known = np.isfinite(block.values["resistivity"])
    if not grid.lines:
        near = survey.points[grid.near, :2]
        inside = _find_inside(near, place, 0.75 * cell + grid.unit / 2)
        known = known & inside.reshape(block.shape[1:])
        away = cKDTree(near).query(place)[0]
        away[~inside] = np.nan
        block.distance = away.reshape(block.shape[1:])
        block.log = []
    for name, read in reads.items():
        values = read(grid.move(place), block.depth)
        block.values[name] = np.where(
            known, values.reshape(block.shape), np.nan
        )
    block.reach = APART * grid.unit
    log.extend(block.log)
    block.log = list(log)
    return block


def add_trust(
    block: GroundBlock, blocks: Blocks, name: str, values: NDArray
) -> NDArray:
    """Add a value of the blocks to the volume, and return it."""
    out = read_cells(block, blocks, values)
    setattr(block, name, out)
    return out


def read_cells(
    block: GroundBlock, blocks: Blocks, values: NDArray
) -> NDArray:
    """Return a value of the blocks in the cells of the volume."""
    grid = blocks.grid
    place = np.stack(
        np.meshgrid(block.easting, block.northing), axis=-1
    ).reshape(-1, 2)
    out = blocks.read_plain(values)(grid.move(place), block.depth)
    return np.where(
        np.isfinite(block.values["resistivity"]),
        out.reshape(block.shape),
        np.nan,
    )


def _along_lines(
    grid: SiteGrid, where: pd.DataFrame
) -> dict[str, SimpleNamespace]:
    """Return a section under each line."""
    points = grid.survey.points[:, :2]
    names = grid.survey.electrodes["line"].astype(str).to_numpy()
    first = grid.abmn.max(axis=1)
    out = {}
    for rows in grid.lines:
        place = points[rows]
        x = _find_x(grid.survey, rows)
        keep = np.append(True, np.diff(x) > 1e-9)
        own = np.isin(first, rows)
        some = where[own]
        zone = pd.DataFrame(
            {
                "x": _slide(place, x, some),
                "depth": some["depth"].to_numpy(),
            }
        )
        out[names[rows[0]]] = SimpleNamespace(
            x=x[keep], place=place[keep], zone=zone
        )
    return out


def _find_x(survey: SiteSurvey, rows: NDArray) -> NDArray:
    """Return the distances of the electrodes along their line."""
    if "x" in survey.electrodes:
        return survey.electrodes["x"].to_numpy(float)[rows]
    place = survey.points[rows, :2]
    size = np.linalg.norm(np.diff(place, axis=0), axis=1)
    return np.append(0, np.cumsum(size))


def _slide(place: NDArray, x: NDArray, some: pd.DataFrame) -> NDArray:
    """Return the distance along a line of the nearest points."""
    points = some[["easting", "northing"]].to_numpy()
    best, out = np.full(len(points), np.inf), np.zeros(len(points))
    for i in range(len(place) - 1):
        way = place[i + 1] - place[i]
        size = way @ way
        if size == 0:
            continue
        part = np.clip((points - place[i]) @ way / size, 0, 1)
        gap = np.linalg.norm(
            points - place[i] - part[:, None] * way, axis=1
        )
        near = gap < best
        best[near] = gap[near]
        out[near] = (x[i] + part * (x[i + 1] - x[i]))[near]
    return out


def _through(
    grid: SiteGrid, where: pd.DataFrame
) -> dict[str, SimpleNamespace]:
    """Return sections side by side through a site without lines."""
    near = grid.place[grid.near, :2]
    low, high = near.min(axis=0), near.max(axis=0)
    # A site on one line still has a width.
    small = high - low < grid.unit
    low = np.where(small, low - grid.unit, low)
    high = np.where(small, high + grid.unit, high)
    count = int(np.clip((high[1] - low[1]) / grid.unit, 2, _CUTS))
    steps = max(int(np.ceil((high[0] - low[0]) / grid.unit)), 4)
    x = np.linspace(low[0], high[0], steps + 1)
    deepest = float(np.percentile(where["depth"], 98))
    zone = pd.DataFrame(
        {
            "x": np.tile([0, x[-1] - x[0]], 2),
            "depth": np.repeat([1e-3 * deepest, deepest], 2),
        }
    )
    out = {}
    for i, side in enumerate(np.linspace(low[1], high[1], count)):
        place = grid.back(np.column_stack([x, np.full(len(x), side)]))
        out[f"Section {i + 1}"] = SimpleNamespace(
            x=x - x[0], place=place, zone=zone
        )
    return out


def make_table(
    survey: SiteSurvey,
    grid: SiteGrid,
    measured: NDArray,
    calculated: NDArray,
    weight: NDArray,
) -> pd.DataFrame:
    """Return one row for each measurement."""
    where = survey.pseudo_position()
    rows = survey.data[list(POLES)].to_numpy()
    out = {}
    if "line" in survey.electrodes:
        names = survey.electrodes["line"].astype(str).to_numpy()
        names = np.append(names, "")[rows]
        first = names[:, 0]
        alone = ((names == first[:, None]) | (names == "")).all(axis=1)
        out["line"] = np.where(alone, first, "between lines")
    else:
        out["line"] = np.full(len(rows), "site", dtype=object)
    if grid.lines:
        x = np.zeros(len(rows))
        first = rows.max(axis=1)
        points = survey.points[:, :2]
        for some in grid.lines:
            own = np.isin(first, some)
            along = _find_x(survey, some)
            x[own] = _slide(points[some], along, where[own])
        out["x"] = x
    out |= {name: where[name].to_numpy() for name in where}
    return pd.DataFrame(out).assign(
        measured=measured, calculated=calculated, weight=weight
    )


def judge(data: pd.DataFrame) -> pd.DataFrame:
    """Return how well the volume explains each line."""
    left = np.log(
        np.abs(data["calculated"] / data["measured"]).clip(1e-3, 1e3)
    )
    some = pd.DataFrame(
        {
            "line": data["line"],
            "weight": data["weight"],
            "part": data["weight"] * left**2,
            "doubtful": 100.0 * (data["weight"] < DOUBT),
        }
    ).groupby("line", sort=False)
    total = some[["weight", "part"]].sum()
    return pd.DataFrame(
        {
            "n_data": some.size(),
            "misfit": 100 * np.sqrt(total["part"] / total["weight"]),
            "doubtful": some["doubtful"].mean(),
        }
    )


def judge_electrodes(
    survey: SiteSurvey, data: pd.DataFrame
) -> pd.DataFrame:
    """Return how well the measurements of each electrode fit."""
    rows = survey.data[list(POLES)].to_numpy()
    doubt = (data["weight"] < DOUBT).to_numpy(float)
    count = len(survey.electrodes)
    total, bad = np.zeros(count + 1), np.zeros(count + 1)
    for column in rows.T:
        np.add.at(total, column, 1)
        np.add.at(bad, column, doubt)
    names = ["easting", "northing", "elevation", "depth"]
    out = survey.electrodes[names].copy()
    if "line" in survey.electrodes:
        out["line"] = survey.electrodes["line"]
    out["n_data"] = total[:-1].astype(int)
    out["doubtful"] = 100 * bad[:-1] / np.maximum(total[:-1], 1)
    return out


def describe_mesh(mesh: Mesh3D) -> str:
    """Return the size of a mesh in words."""
    return "{} x {} x {} cells".format(*mesh.shape)
