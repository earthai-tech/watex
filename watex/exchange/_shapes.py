"""The shapes that the mining programs know, from the results."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..boreholes import Boreholes
from ..exceptions import ValidationError, WatexWarning
from ..interpretation import (
    Drillholes,
    GroundBlock,
    OreEstimate,
    QuarryEstimate,
    TargetBodies,
)
from ..interpretation._block import Sheet, corners, edges
from ..interpretation._build import _read_line

#: The names that people read, and their units.
TITLES = {
    "resistivity": "Resistivity (ohm.m)",
    "chargeability": "Chargeability (mV/V)",
    "phase": "Minus phase (mrad)",
}
#: Values that change by factors.
LOG = {TITLES["resistivity"]}

Values = dict[str, NDArray]


@dataclass
class Points:
    """Places, with one value of each column for each of them."""

    name: str
    places: NDArray
    values: Values = field(default_factory=dict)


@dataclass
class Paths:
    """Pieces of lines: ``segments`` has the rows of both ends."""

    name: str
    places: NDArray
    segments: NDArray
    values: Values = field(default_factory=dict)
    labels: dict[str, NDArray] = field(default_factory=dict)
    #: Values at the places, and not in the pieces.
    spots: Values = field(default_factory=dict)


@dataclass
class Mesh:
    """Triangles, with one value of each column for each of them."""

    name: str
    places: NDArray
    triangles: NDArray
    values: Values = field(default_factory=dict)
    #: Cut in parts of the same color, if the format has no values.
    painted: bool = False
    #: It belongs to the block, and not to what was found in it.
    shared: bool = False
    #: Values at the corners, and not in the triangles.
    spots: Values = field(default_factory=dict)


@dataclass
class Volume:
    """Flat cells. The values are in rows of east, north and up."""

    name: str
    origin: NDArray
    sizes: tuple[NDArray, NDArray, NDArray]
    values: Values = field(default_factory=dict)
    #: The directions of the three sides, one in each row.
    axes: NDArray = field(default_factory=lambda: np.eye(3))


Shape = Points | Paths | Mesh | Volume


def find_shapes(items: Any) -> list[Shape]:
    """Return the shapes of one result, or of several with names."""
    if not isinstance(items, Mapping):
        items = {"": items}
    if not items:
        raise ValidationError("There is nothing to write.")
    out: list[Shape] = []
    known: set[bytes] = set()
    for name, item in items.items():
        for shape in _read(str(name).strip(), item):
            if isinstance(shape, Mesh) and shape.shared:
                # Results of one site share their ground and lines.
                place = shape.places.tobytes()
                place += b"".join(
                    v.tobytes() for v in shape.values.values()
                )
                if place in known:
                    continue
                known.add(place)
            out.append(shape)
    taken: dict[str, int] = {}
    for shape in out:
        shape.name = shape.name.strip()
        count = taken[shape.name] = taken.get(shape.name, 0) + 1
        if count > 1:
            shape.name = f"{shape.name} {count}"
    return out


def _read(name: str, item: Any) -> Iterator[Shape]:
    from ._site import SiteModel

    if isinstance(item, SiteModel):
        for shape in item.shapes.values():
            yield replace(shape, name=f"{name} {shape.name}")
        return
    if isinstance(item, GroundBlock):
        yield from _read_block(name, item, {})
    elif isinstance(item, TargetBodies):
        yield from _read_bodies(name, item)
    elif isinstance(item, OreEstimate):
        yield from _read_ore(name, item)
    elif isinstance(item, QuarryEstimate):
        yield from _read_quarry(name, item)
    elif isinstance(item, Boreholes):
        yield from _read_boreholes(name, item)
    elif isinstance(item, Drillholes):
        yield from _read_drillholes(name, item)
    elif isinstance(item, pd.DataFrame):
        yield from _read_table(name, item)
    elif isinstance(item, tuple) and len(item) == 2:
        yield _read_section(name or "Section", *item)
    else:
        raise ValidationError(
            f"{name or 'This result'!r} is a {type(item).__name__}. "
            "Give a block, TargetBodies, OreEstimate, QuarryEstimate, "
            "Boreholes, a table of places, or a section with its "
            "path: (ert, [(0, 0), (155, 0)])."
        )


# The blocks and what was found in them.


def _read_block(
    name: str, block: GroundBlock, more: Values
) -> Iterator[Shape]:
    values = {_title(n): v for n, v in block.values.items()}
    yield lay_flat(f"{name} block", block, values | more)
    ground = _spread(f"{name} ground", block, block.elevation)
    yield replace(ground, shared=True)
    for line, sheet in block.sheets.items():
        section = stand(f"{name} line {line}", sheet, block.depth)
        yield replace(section, shared=True)


def lay_flat(name: str, block: GroundBlock, values: Values) -> Volume:
    """Put the layers, which follow the hills, in flat cells."""
    side, tall = block.cell
    ground = block.elevation
    low, top = float(ground.min()), float(ground.max())
    deep = float(block.depth[-1] + tall / 2)
    # Thinner cells follow a slope better.
    step = tall if top - low < 1e-3 * tall else tall / 2
    count = int(np.ceil((top - low + deep) / step - 1e-6))
    up = top - step * (np.arange(count)[::-1] + 0.5)
    layer = np.floor((ground[..., None] - up) / tall + 1e-6)
    layer = layer.astype(int)
    known = (layer >= 0) & (layer < len(block.depth))
    row, column = np.indices(ground.shape)
    out = {}
    for title, cells in values.items():
        found = cells[
            np.where(known, layer, 0),
            row[..., None],
            column[..., None],
        ]
        # From north, east and up to east, north and up.
        out[title] = np.where(known, found, np.nan).swapaxes(0, 1)
    return Volume(
        name,
        np.array(
            [
                block.easting[0] - side / 2,
                block.northing[0] - side / 2,
                top - count * step,
            ]
        ),
        (
            np.full(len(block.easting), side),
            np.full(len(block.northing), side),
            np.full(count, step),
        ),
        out,
    )


def _spread(name: str, block: GroundBlock, height: NDArray) -> Mesh:
    """Return a surface over the columns of a block."""
    side = block.cell[0]
    x, y = edges(block.easting, side), edges(block.northing, side)
    good = np.isfinite(height)
    # A corner without all its columns uses those that it has.
    total = corners(np.where(good, height, 0.0))
    share = corners(good.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = total / share
    east, north = np.meshgrid(x, y)
    places = np.stack([east, north, z], axis=-1).reshape(-1, 3)
    i, j = np.nonzero(good)
    wide = len(x)
    a = i * wide + j
    return _weld(name, places[_cut(a, a + 1, a + wide + 1, a + wide)])


def _cut(a: NDArray, b: NDArray, c: NDArray, d: NDArray) -> NDArray:
    """Cut each face with four corners in two triangles."""
    return np.vstack(
        [np.column_stack([a, b, c]), np.column_stack([a, c, d])]
    )


def _weld(
    name: str,
    faces: NDArray,
    values: Values | None = None,
    **more: Any,
) -> Mesh:
    """Join the corners that are at the same place."""
    flat = faces.reshape(-1, 3)
    _, first, place = np.unique(
        np.round(flat, 4),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    triangles = place.reshape(-1, 3)
    # A triangle that is only a line has no side to show.
    good = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 2] != triangles[:, 0])
    )
    values = {n: v[good] for n, v in (values or {}).items()}
    return Mesh(name, flat[first], triangles[good], values, **more)


def stand(name: str, sheet: Sheet, depth: NDArray) -> Mesh:
    """Return a section upright, at its place on the map."""
    down = np.append(0, (depth[1:] + depth[:-1]) / 2)
    down = np.append(down, 2 * depth[-1] - down[-1])
    line = np.column_stack([sheet.place, sheet.elevation])
    line = np.vstack([line[:1], (line[1:] + line[:-1]) / 2, line[-1:]])
    places = np.repeat(line[:, None], len(down), axis=1)
    places[..., 2] -= down
    first = next(iter(sheet.values.values()))
    i, k = np.nonzero(np.isfinite(first))
    high = len(down)
    a = i * high + k
    faces = places.reshape(-1, 3)[
        _cut(a, a + 1, a + high + 1, a + high)
    ]
    values = {
        _title(n): np.tile(v[i, k], 2) for n, v in sheet.values.items()
    }
    return _weld(name, faces, values, painted=True)


def _read_section(name: str, model: Any, path: Any) -> Mesh:
    log: list[str] = []
    track = _read_line(name, model, path, log)
    for text in log:
        warnings.warn(text, WatexWarning, stacklevel=5)
    depth = np.unique(model.section_["depth"])
    depth = depth[depth <= track.deepest]
    sheet = track.cut(model.survey_.spacing / 2, depth)
    return stand(name, sheet, depth)


def _read_bodies(name: str, found: TargetBodies) -> Iterator[Shape]:
    more = {
        "Chance of the target": found.chance_,
        "Body": found.label_.astype(float),
    }
    yield from _read_block(name, found.block_, more)
    label = np.where(found.label_ > 0, found.label_, np.nan)
    flat = lay_flat("", found.block_, {"body": label})
    for i in range(1, found.n_bodies_ + 1):
        yield surround(
            f"{name} body {i}", flat, flat.values["body"] == i
        )


def _read_ore(name: str, found: OreEstimate) -> Iterator[Shape]:
    metal = found.pieces_.attrs["name"]
    title = f"Expected grade, {metal} ({found.unit})"
    more = {
        title: found.grades_,
        "Chance of ore": found.chance_,
    }
    yield from _read_block(name, found.block_, more)
    flat = lay_flat("", found.block_, {"chance": found.chance_})
    ore = np.nan_to_num(flat.values["chance"]) >= 0.5
    if ore.any():
        yield surround(f"{name} body", flat, ore)


def surround(name: str, volume: Volume, inside: NDArray) -> Mesh:
    """Close a surface around some cells, seen from outside.

    Its volume is that of the cells, so that the other program finds
    the volume that WATex gives.
    """
    ends = [
        start + np.append(0, np.cumsum(size))
        for start, size in zip(
            volume.origin, volume.sizes, strict=True
        )
    ]
    padded = np.pad(inside, 1)
    faces = []
    for axis in range(3):
        one, two = (axis + 1) % 3, (axis + 2) % 3
        for way in (0, 1):
            near = np.roll(padded, 1 - 2 * way, axis)[1:-1, 1:-1, 1:-1]
            cells = np.argwhere(inside & ~near)
            square = np.zeros((4, 3), dtype=int)
            square[:, axis] = way
            square[:, one] = 0, 1, 1, 0
            square[:, two] = 0, 0, 1, 1
            rows = cells[:, None] + (square if way else square[::-1])
            faces.append(
                np.stack([ends[i][rows[..., i]] for i in range(3)], -1)
            )
    sides = np.vstack(faces)
    a = np.arange(len(sides)) * 4
    return _weld(
        name, sides.reshape(-1, 3)[_cut(a, a + 1, a + 2, a + 3)]
    )


def _read_quarry(name: str, found: QuarryEstimate) -> Iterator[Shape]:
    block = found.block_
    yield from _read_block(name, block, {})
    for title, depth in (
        ("top of the rock", found.top_),
        ("top of the rock, highest", found.top_low_),
        ("top of the rock, deepest", found.top_high_),
    ):
        height = block.elevation - depth
        yield _spread(f"{name} {title}", block, height)
    pit = np.where(found.pit_ > 0, found.pit_, np.nan)
    if np.isfinite(pit).any():
        yield _spread(f"{name} pit", block, block.elevation - pit)


def _title(name: str) -> str:
    return TITLES.get(name, name)


# The boreholes and the tables of places.


def _read_boreholes(name: str, holes: Boreholes) -> Iterator[Shape]:
    top = holes.collars
    _need_heights(top)
    yield _collars(f"{name} boreholes", top)
    deep = top[top["length"] > 0]
    yield _pieces(
        f"{name} paths", holes, _steps(deep["hole"], deep["length"])
    )
    for table, rows in holes.tables.items():
        if "from" in rows and len(rows):
            yield _pieces(f"{name} {table}", holes, rows)


def _steps(names: pd.Series, lengths: pd.Series) -> pd.DataFrame:
    """Cut each borehole in pieces, so that it can bend."""
    rows = []
    for hole, length in zip(names, lengths, strict=True):
        ends = np.linspace(0, length, int(np.ceil(length / 10)) + 1)
        rows += [
            (hole, a, b)
            for a, b in zip(ends[:-1], ends[1:], strict=True)
        ]
    return pd.DataFrame(rows, columns=["hole", "from", "to"])


def _pieces(name: str, holes: Boreholes, rows: pd.DataFrame) -> Paths:
    rows = rows.reset_index(drop=True)
    top = holes.collars.set_index("hole").loc[rows["hole"]]
    start = top[["easting", "northing", "elevation"]].to_numpy(float)
    both = []
    for end in ("from", "to"):
        move = holes._go_down(rows["hole"], rows[end].to_numpy())
        both.append(start + move * [1, 1, -1])
    return _join_pieces(name, rows, *both)


def _join_pieces(
    name: str, rows: pd.DataFrame, start: NDArray, end: NDArray
) -> Paths:
    count = len(rows)
    number = np.arange(count)
    values, labels = _columns(rows)
    return Paths(
        name,
        np.vstack([start, end]),
        np.column_stack([number, number + count]),
        values,
        labels,
    )


def _read_drillholes(name: str, holes: Drillholes) -> Iterator[Shape]:
    top = holes.collars
    _need_heights(top)
    yield _collars(f"{name} boreholes", top)
    rows = holes.samples.reset_index(drop=True)
    start, end = [], []
    for hole, some in rows.groupby("hole", sort=False):
        places = some[["easting", "northing", "down"]].to_numpy(float)
        first = top[top["hole"] == hole].iloc[0]
        places[:, 2] = first["elevation"] - places[:, 2]
        way = _direction(first["azimuth"], first["dip"])
        if len(places) > 1:
            middle = some[["from", "to"]].mean(axis=1).to_numpy()
            way = np.gradient(places, middle, axis=0)
            way = way / np.linalg.norm(way, axis=1, keepdims=True)
        half = (some["to"] - some["from"]).to_numpy()[:, None] / 2
        start.append(pd.DataFrame(places - half * way, some.index))
        end.append(pd.DataFrame(places + half * way, some.index))
    rows = rows.drop(columns=["easting", "northing", "down"])
    yield _join_pieces(
        f"{name} samples",
        rows.rename(columns={"grade": holes.grade}),
        *(pd.concat(p).sort_index().to_numpy() for p in (start, end)),
    )


def _direction(azimuth: Any, dip: Any) -> NDArray:
    turn, fall = np.radians(azimuth), np.radians(dip)
    return np.stack(
        [
            np.cos(fall) * np.sin(turn),
            np.cos(fall) * np.cos(turn),
            -np.sin(fall),
        ],
        axis=-1,
    )


def _collars(name: str, top: pd.DataFrame) -> Points:
    places = top[["easting", "northing", "elevation"]]
    values, labels = _columns(top)
    return Points(name, places.to_numpy(float), labels | values)


def _need_heights(table: pd.DataFrame) -> None:
    known = table.get("elevation", pd.Series(np.nan, table.index))
    lost = table[known.isna()]
    if len(lost):
        names = lost["hole"] if "hole" in lost else lost.index
        raise ValidationError(
            f"{len(lost)} places have no elevation: "
            f"{', '.join(map(str, names[:5]))}. A 3D program needs "
            "it. Add the column `elevation` (m)."
        )


def _read_table(name: str, table: pd.DataFrame) -> Iterator[Shape]:
    lost = {"easting", "northing"} - set(table)
    if lost:
        raise ValidationError(
            f"The table {name!r} has no column "
            f"{' and '.join(sorted(lost))}."
        )
    if table.empty:
        raise ValidationError(f"The table {name!r} is empty.")
    _need_heights(table)
    if not {"azimuth", "dip", "length"} <= set(table):
        yield _collars(name or "Places", table)
        return
    rows = table.reset_index()
    start = rows[["easting", "northing", "elevation"]].to_numpy(float)
    way = _direction(rows["azimuth"], rows["dip"])
    end = start + way * rows["length"].to_numpy(float)[:, None]
    yield _join_pieces(name or "Boreholes", rows, start, end)


def _columns(table: pd.DataFrame) -> tuple[Values, dict[str, NDArray]]:
    """Return the columns with numbers, then those with words."""
    values, labels = {}, {}
    for name, column in table.items():
        if name in ("easting", "northing", "elevation"):
            continue
        if pd.api.types.is_numeric_dtype(column):
            values[str(name)] = column.to_numpy(float, na_value=np.nan)
        else:
            words = column.astype(object).where(column.notna(), "")
            labels[str(name)] = words.astype(str).to_numpy()
    return values, labels
