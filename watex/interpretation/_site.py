"""The ground surface, the sections and the volume, as storeys."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from contourpy import contour_generator
from matplotlib import colors as mcolors
from matplotlib.ticker import MaxNLocator
from scipy import ndimage
from scipy.spatial import QhullError

from ..api.typing import NDArray
from ._block import GroundBlock
from ._draw import (
    _INK,
    _away,
    _down,
    _filled,
    _follow,
    _hull,
    _read,
    _within,
)
from ._scene import Label, Panel, Scene, Stroke

PARTS = ("surface", "sections", "volume")
SURFACE, VOLUME = "Ground surface", "Volume"
# Flat pieces of a surface along its longest side, and its pixels.
_PIECES, _PIXELS = 64, 512
# From the low places to the high ones. The colors are soft, so that
# nobody reads them as resistivities.
_RELIEF = mcolors.LinearSegmentedColormap.from_list(
    "relief", ["#b9c8a4", "#dcd8b8", "#d3bd97", "#b89b7c"]
)
_CONTOUR = "#7a5c3e"
_THIN = "#868e96"

Ground = Callable[[NDArray], NDArray]
Paint = Callable[[NDArray], NDArray]


class _Net(NamedTuple):
    """A regular grid on the map, from north to south."""

    x: NDArray
    y: NDArray

    @classmethod
    def over(cls, low: NDArray, high: NDArray, count: int) -> _Net:
        long = np.max(high - low)
        size = np.ceil(count * (high - low) / long).astype(int)
        nx, ny = np.maximum(size, 2)
        return cls(
            np.linspace(low[0], high[0], nx + 1),
            np.linspace(high[1], low[1], ny + 1),
        )

    @property
    def places(self) -> NDArray:
        return np.stack(np.meshgrid(self.x, self.y), axis=-1)

    def heights(self, ground: Ground) -> NDArray:
        places = self.places
        return ground(places.reshape(-1, 2)).reshape(places.shape[:2])


def add_storeys(
    scene: Scene,
    traces: dict[str, NDArray],
    ground: Ground,
    block: GroundBlock | None,
    values: str,
    paint: Paint,
    around: float,
    parts: Sequence[str],
) -> Scene:
    """Put the surface over a fence of sections, and a volume under.

    ``traces`` has the points of each line on the ground.
    """
    every = np.vstack(list(traces.values()))
    low, high = every[:, :2].min(axis=0), every[:, :2].max(axis=0)
    size = float(np.max(high - low))
    lift = 0.004 * size / scene.height
    # Seen from 24 degrees, a storey does not hide the next one.
    gap = 0.32 * float(np.hypot(*(high - low))) / scene.height
    panels = list(scene.panels)
    strokes, labels = list(scene.strokes), list(scene.labels)
    sections = "sections" in parts
    if not sections:
        panels = [p for p in panels if p.kind != "wall"]
        strokes = [
            s for s in strokes if s.group not in {*traces, "Crossings"}
        ]
        labels = [a for a in labels if a.group not in traces]
    # A line shows its name once, on the highest storey.
    named = "surface" in parts or not sections
    if sections and named:
        labels = [a for a in labels if a.side != "name"]
    bottom = 0.0
    if block is not None:
        if sections:
            walls = np.vstack(
                [p.down for p in panels if p.kind == "wall"]
            )
            bottom = gap + np.ptp(every[:, 2]) - walls[:, 2].min()
        _add_volume(
            block,
            *(ground, values, paint, around, bottom, lift, traces),
            *(panels, strokes),
        )
    top = 0.0
    if "surface" in parts:
        margin = 0.06 * size
        top = 1.12 * gap + np.ptp(every[:, 2]) * 0.5
        _add_surface(
            _Net.over(low - margin, high + margin, _PIECES),
            *(ground, top, lift, panels, strokes, labels),
        )
        for name, path in traces.items():
            points = path + [0, 0, top + 2 * lift]
            strokes.append(Stroke(name, points, _INK, 1.2))
    if named:
        for name, path in traces.items():
            start = path[[0]] + [0, 0, top + 2 * lift]
            labels.append(Label(name, start, name, "name", 9.0, True))
    _add_leaders(every, top, bottom, strokes)
    _add_titles(every, top, bottom, block, parts, labels)
    legend = [
        a for a in scene.legend if sections or a[0] != "Lines cross"
    ]
    return Scene("site", panels, strokes, labels, legend, *scene[5:])


def _add_leaders(
    every: NDArray, top: float, bottom: float, strokes: list[Stroke]
) -> None:
    """Join the same places of the storeys."""
    if top + bottom == 0:
        return
    for way in itertools.product((-1, 1), (-1, 1)):
        place = every[np.argmax(every[:, :2] @ np.array(way))]
        points = np.array([place + [0, 0, top], place])
        points[1, 2] -= bottom
        strokes.append(Stroke("Leaders", points, _THIN, 0.7, True))


def _add_titles(
    every: NDArray,
    top: float,
    bottom: float,
    block: GroundBlock | None,
    parts: Sequence[str],
    labels: list[Label],
) -> None:
    """Write what each storey is, on its left."""
    low, high = every.min(axis=0), every.max(axis=0)
    ends = [
        (a, b) for a in (low[0], high[0]) for b in (low[1], high[1])
    ]
    for part, title, z in (
        ("surface", SURFACE, top),
        ("sections", "Sections", 0.0),
        ("volume", VOLUME, -bottom),
    ):
        if part not in parts or (part == "volume" and block is None):
            continue
        places = np.column_stack([ends, np.full(4, high[2] + z)])
        group = title if part != "sections" else "Titles"
        labels.append(Label(group, places, title, "level", 10.0, True))


def _relief(
    group: str, net: _Net, z: NDArray, image: NDArray, light: float = 1
) -> Panel:
    """Return a picture that follows the ground.

    The pieces are a little larger than their place, because four
    points of the ground are not in one plane.
    """
    points = np.concatenate([net.places, z[..., None]], axis=-1)
    rows, columns = z.shape[0] - 1, z.shape[1] - 1
    a, b, c = points[:-1, :-1], points[:-1, 1:], points[1:, :-1]
    d = points[1:, 1:]
    across, down = (b - a + d - c) / 2, (c - a + d - b) / 2
    middle = (a + b + c + d) / 4
    more = 1.12
    across, down = more * across, more * down
    i, j = np.indices((rows, columns))
    solid = _solid(image, rows, columns).ravel()

    def span(k: NDArray, count: int) -> NDArray:
        ends = [k + 0.5 - more / 2, k + 0.5 + more / 2]
        ends = np.stack(ends, axis=-1).reshape(-1, 2) / count
        return np.clip(ends, 0, 1)[solid]

    corner = middle - across / 2 - down / 2
    return Panel(
        group,
        "relief",
        image,
        *(v.reshape(-1, 3)[solid] for v in (corner, across, down)),
        span(j, columns),
        np.full(solid.sum(), float(light)),
        fall=span(i, rows),
    )


def _solid(image: NDArray, rows: int, columns: int) -> NDArray:
    """Say which pieces of a picture are not empty."""
    full = image[..., 3] > 0
    i = np.arange(full.shape[0]) * rows // full.shape[0]
    j = np.arange(full.shape[1]) * columns // full.shape[1]
    count = np.zeros((rows, columns), dtype=int)
    np.add.at(count, (i[:, None], j[None]), full)
    return ndimage.maximum_filter(count, 3) > 0


def _add_surface(
    net: _Net,
    ground: Ground,
    top: float,
    lift: float,
    panels: list[Panel],
    strokes: list[Stroke],
    labels: list[Label],
) -> None:
    """Draw the ground with its relief, and contours of elevation."""
    z = net.heights(ground)
    fine = ndimage.zoom(z, _PIXELS / max(z.shape), order=1)
    fine = ndimage.gaussian_filter(fine, _PIXELS / _PIECES / 2)
    low, high = float(z.min()), float(z.max())
    flat = high - low < 1e-3 * np.ptp(net.x)
    level = (
        np.zeros_like(fine) if flat else (fine - low) / (high - low)
    )
    image = _RELIEF(np.clip(level, 0, 1), bytes=True)
    if not flat:
        # The light comes from the north-west, as on usual maps.
        south, east = np.gradient(fine)
        slope = (south + east) / max(np.std(south + east), 1e-9)
        shade = 1 + 0.07 * np.clip(slope, -2, 2)
        image[..., :3] = np.clip(
            image[..., :3] * shade[..., None], 0, 255
        )
    panels.append(_relief(SURFACE, net, z + top, image))
    points = np.concatenate([net.places, z[..., None]], axis=-1)
    ring = np.vstack(
        [
            *(points[0], points[:, -1]),
            *(points[-1, ::-1], points[::-1, 0]),
        ]
    )
    strokes.append(Stroke(SURFACE, ring + [0, 0, top], _THIN, 0.8))
    if flat:
        return
    find = contour_generator(net.x, net.y, z)
    ticks = MaxNLocator(8, steps=[1, 2, 5, 10]).tick_values(low, high)
    for tick in ticks[(ticks > low) & (ticks < high)]:
        parts = [p for p in find.lines(tick) if len(p) > 3]
        for path in parts:
            level = np.full(len(path), tick + top + lift)
            points = np.column_stack([path, level])
            strokes.append(Stroke(SURFACE, points, _CONTOUR, 0.6))
        if parts:
            path = max(parts, key=len)
            place = [*path[len(path) // 3], tick + top + lift]
            labels.append(
                Label(
                    SURFACE,
                    np.array([place]),
                    f"{tick:g} m",
                    "middle",
                    7.0,
                )
            )


def has_volume(block: GroundBlock) -> bool:
    """Say if the lines go around some ground."""
    try:
        hull = _hull(block)
    except QhullError:
        return False
    x, y = hull.T
    area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
    return area > 0.02 * np.max(np.ptp(hull, axis=0)) ** 2


def _add_volume(
    block: GroundBlock,
    surface: Ground,
    name: str,
    paint: Paint,
    around: float,
    bottom: float,
    lift: float,
    traces: dict[str, NDArray],
    panels: list[Panel],
    strokes: list[Stroke],
) -> None:
    """Draw the block, with the corner near to the eye taken out."""
    log = name == "resistivity"
    values = block.values[name]
    values = np.log(values) if log else values
    values = np.stack([_filled(layer) for layer in _down(values)])
    axes = block.depth, block.northing, block.easting
    grid = np.stack(
        np.meshgrid(block.easting, block.northing), axis=-1
    )
    level = surface(grid.reshape(-1, 2)).reshape(grid.shape[:2])

    def ground(place: NDArray) -> NDArray:
        where = place[..., 1], place[..., 0]
        return _read(level, axes[1:], where) - bottom

    hull = _hull(block)

    def within(place: NDArray) -> NDArray:
        """Return a number that is positive where we measured."""
        inside = _within(place, hull)
        if block.reach is None:
            return inside
        return np.minimum(inside, block.reach - _away(block, place))

    def color(place: NDArray, depth: NDArray) -> NDArray:
        where = depth, place[..., 1], place[..., 0]
        found = _read(values, axes, where)
        return paint(np.exp(found) if log else found)

    low, high = hull.min(axis=0), hull.max(axis=0)
    deep = float(block.depth[-1] + block.cell[1] / 2)
    net = _Net.over(low, high, _PIECES)
    z = net.heights(ground)
    pixels = _Net.over(low, high, _PIXELS).places
    pixels = (pixels[1:, 1:] + pixels[:-1, :-1]) / 2
    outside = within(pixels) < 0
    middle = pixels[~outside].mean(axis=0)
    angle = np.radians(around)
    eye = np.array([np.cos(angle), np.sin(angle)])
    front = np.where(eye >= 0, 1.0, -1.0)

    def removed(place: NDArray) -> NDArray:
        """Return a positive number in the corner in front."""
        return ((place - middle) * front).min(axis=-1)

    image = color(pixels, np.zeros(1))
    image[outside | (removed(pixels) > 0)] = 0
    panels.append(_relief(VOLUME, net, z, image))
    # The floor of the open corner.
    image = np.zeros_like(image)
    image[~outside & (removed(pixels) > 0)] = (236, 236, 236, 255)
    panels.append(_relief(VOLUME, net, z - deep, image))

    step = np.max(high - low) / 60
    down = (np.arange(180) + 0.5) / 180 * deep

    def stand(path: NDArray, light: float, cut: bool) -> None:
        top = np.column_stack([path, ground(path)])
        count = len(path) - 1
        whole = np.arange(count + 1)
        long = np.linspace(0, count, 6 * len(path))
        fine = np.column_stack(
            [np.interp(long, whole, v) for v in path.T]
        )
        image = color(fine[None], down[:, None])
        shown = np.ones(len(path), dtype=bool)
        if cut:
            image[:, removed(fine) > step / 4] = 0
            shown = removed(path) <= 1e-6
        part = whole / count
        panels.append(
            Panel(
                VOLUME,
                "wall",
                image,
                top[:-1],
                np.diff(top, axis=0),
                np.tile([0.0, 0.0, -deep], (count, 1)),
                np.column_stack([part[:-1], part[1:]]),
                np.full(count, light),
            )
        )
        for under in (0.0, deep):
            for run in _runs(shown):
                some = top[run] + [0, 0, lift / 2 - under]
                strokes.append(Stroke(VOLUME, some, _INK, 0.8))
        # The edges of what was cut, and the sharp corners.
        way = np.diff(path, axis=0)
        way = np.degrees(np.unwrap(np.arctan2(way[:, 1], way[:, 0])))
        bend = np.abs(np.diff(way, prepend=1e3, append=1e3)) > 40
        change = np.diff(shown.astype(int), prepend=shown[0])
        if np.allclose(path[0], path[-1]):
            ends = way[0] - way[-1] + 180
            bend[[0, -1]] = abs(ends % 360 - 180) > 40
        for i in np.flatnonzero(shown & (bend | (change != 0))):
            edge = np.array([top[i], top[i] - [0, 0, deep]])
            strokes.append(Stroke(VOLUME, edge, _INK, 0.8))

    if (_within(pixels, hull)[outside] < 0).all():
        outlines = [np.vstack([hull, hull[:1]])]
        outlines = [_follow(p, step) for p in outlines]
    else:
        # Only the ground near the lines. Its limit has any shape.
        x, y = pixels[0, :, 0], pixels[::-1, 0, 1]
        x, y = _around(x), _around(y)
        away = np.pad(within(pixels)[::-1], 1, constant_values=-step)
        find = contour_generator(x, y, away)
        outlines = [p[::9] for p in find.lines(0.0) if len(p) > 60]
        outlines = [np.vstack([p, p[:1]]) for p in outlines]
    for path in outlines:
        stand(path, 0.95, True)
    for axis, light in ((0, 0.9), (1, 0.97)):
        way = np.zeros(2)
        way[axis] = front[axis]
        far = np.linspace(0, np.max(high - low), 2000)
        some = middle + far[:, None] * way
        for run in _runs(within(some) >= 0):
            path = _follow(some[run][[0, -1]], step)
            stand(path, light, False)
    for line, path in traces.items():
        place = path[:, :2]
        keep = (removed(place) <= 0) & (within(place) > -1e-6)
        points = np.column_stack([place, ground(place) + lift])
        for run in _runs(keep):
            strokes.append(Stroke(line, points[run], _INK, 0.6))


def _runs(shown: NDArray) -> list[NDArray]:
    """Return the parts of a path that are shown."""
    ends = np.flatnonzero(np.diff(shown)) + 1
    parts = np.split(np.arange(len(shown)), ends)
    return [p for p in parts if shown[p[0]] and len(p) > 1]


def _around(axis: NDArray) -> NDArray:
    gap = 0.01 * np.diff(axis)[:1]
    return np.concatenate([axis[:1] - gap, axis, axis[-1:] + gap])
