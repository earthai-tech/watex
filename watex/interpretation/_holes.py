"""Inclined boreholes through the bodies of a block."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..api.typing import NDArray

if TYPE_CHECKING:
    from ._block import GroundBlock
    from ._bodies import TargetBodies

# A body this much longer than wide on the map has a direction.
_LONG = 1.4
# A borehole goes on after the body, to see where it ends.
_AFTER = 0.15


def plan_holes(found: TargetBodies, dip: float) -> pd.DataFrame:
    """Return one borehole for each body."""
    rows = [
        _plan(found, i, dip) for i in range(1, found.n_bodies_ + 1)
    ]
    names = ["easting", "northing", "elevation", "azimuth", "dip"]
    names += ["length", "enter", "leave", "metres", "chance", "slope"]
    out = pd.DataFrame(rows, columns=names, dtype=float)
    out.index = pd.RangeIndex(1, len(out) + 1, name="body")
    return out


def _plan(found: TargetBodies, body: int, dip: float) -> tuple:
    block = found.block_
    down, north, east = np.nonzero(found.label_ == body)
    weight = found.chance_[down, north, east]
    place = np.column_stack(
        [block.easting[east], block.northing[north]]
    )
    depth = block.depth[down]
    level = block.elevation[north, east] - depth
    middle = np.average(place, axis=0, weights=weight)
    away = place - middle
    spread = (away * weight[:, None]).T @ away / weight.sum()
    size, axes = np.linalg.eigh(spread)
    if size[1] < _LONG**2 * size[0]:
        # Round on the map: a vertical borehole is as good.
        dip, side, slope = 90.0, np.array([0.0, 1.0]), np.nan
    else:
        side = axes[:, 0]
        # Where the middle of the body goes with the depth, across its
        # length. All the cells together would also follow the hill.
        size = np.bincount(down, weight)
        layers = size > 0
        across, high = (
            np.bincount(down, weight * v)[layers] / size[layers]
            for v in (away @ side, level)
        )
        slope = 0.0
        if len(high) > 1:
            some = np.sqrt(size[layers])
            slope = float(np.polyfit(-high, across, 1, w=some)[0])
        # Begin over the side where the body goes down, and come back
        # through it, close to its right angle.
        if slope > 0:
            side = -side
        slope = abs(slope)
    turn = np.radians(dip)
    way = np.array([*(np.cos(turn) * side), -np.sin(turn)])
    center = np.append(middle, np.average(level, weights=weight))
    step = min(block.cell) / 4
    # Back to the ground surface.
    long = 4 * (np.ptp(block.elevation) + block.depth[-1])
    back = np.arange(0, long / np.sin(turn), step)
    up = center - back[:, None] * way
    ground = _read(block.elevation[None], block, up)[0]
    start = up[np.argmax(up[:, 2] >= ground)]
    along = np.arange(0, long / np.sin(turn), step)
    path = start + along[:, None] * way
    under = _read(block.elevation[None], block, path)[0] - path[:, 2]
    row = np.floor(under / block.cell[1]).astype(int)
    inside = (row >= 0) & (row < len(block.depth))
    row = np.clip(row, 0, len(block.depth) - 1)
    label = _read(found.label_, block, path)
    chance = _read(found.chance_, block, path)
    met = inside & (label[row, range(len(row))] == body)
    if not met.any():
        # A bent body: go down through its best cells.
        site = found.sites_.loc[body]
        hole = site["easting"], site["northing"]
        top = _read(block.elevation[None], block, np.array([hole]))
        return (
            *(*hole, top[0, 0], 0.0, 90.0),
            *(site["bottom"] * (1 + _AFTER), site["top"]),
            *(site["bottom"], site["metres"], site["chance"], slope),
        )
    enter, leave = along[met][0], along[met][-1] + step
    good = chance[row, range(len(row))][met]
    azimuth = np.degrees(np.arctan2(side[0], side[1])) % 360
    return (
        *(*start, 0.0 if dip == 90 else azimuth, dip),
        *(leave * (1 + _AFTER), enter, leave),
        *(float(good.sum() * step), float(good.mean()), slope),
    )


def _read(
    table: NDArray, block: GroundBlock, place: NDArray
) -> NDArray:
    """Return the values of the nearest columns of cells."""
    side = block.cell[0]
    column, row = (
        np.clip(
            np.round((place[:, i] - axis[0]) / side).astype(int),
            0,
            len(axis) - 1,
        )
        for i, axis in enumerate((block.easting, block.northing))
    )
    return table[:, row, column]
