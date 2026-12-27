"""Shape of the ground: free elevations, slopes and valleys."""

from __future__ import annotations

import heapq
import io
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import ndimage

from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import POSITIVE, check_params
from ..exceptions import SurveyError, ValidationError
from ._open_maps import _get
from ._shapes import read_corners

__all__ = ["load_relief"]

CREDIT = "Relief: Terrain Tiles, Mapzen, NASA, USGS"
_SERVER = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/"
# Squares of about 10 km: the server does not learn which site it is.
_LEVEL, _TILE = 12, 256
_COLUMNS = ["easting", "northing", "elevation"]


def load_relief(
    quarry: ArrayLike | pd.DataFrame,
    *,
    crs: int,
    within: float = 2000.0,
    step: float = 30.0,
    folder: str | Path | None = None,
) -> pd.DataFrame:
    """Read the elevation of the ground around a quarry.

    It comes from the Terrain Tiles, which are free and cover the
    world. In most countries they hold the SRTM of the year 2000, with
    a point each 30 m. The first call needs the internet, and the
    answer is kept on your computer.

    Parameters
    ----------
    quarry : array-like or DataFrame
        The (easting, northing) of the corners of the quarry (m).
    crs : int
        EPSG code of these coordinates, such as 32630 for UTM zone 30N.
    within : float, default=2000.0
        How far to look around the quarry (m).
    step : float, default=30.0
        Distance between two points (m).
    folder : str or Path, optional
        Where to keep the answers. By default, the folder
        ``.watex/relief`` of the user.

    Returns
    -------
    DataFrame
        A grid of points: ``easting``, ``northing`` and ``elevation``
        (m). ``attrs["credit"]`` must stay on what you publish.

    See Also
    --------
    PlantSites : Places for the crusher, the stocks and the camp.

    Notes
    -----
    Trees and houses count in part as ground, and an elevation is
    often wrong by some metres. This is enough to choose where to go,
    not to build. A survey of the site is much better.

    Examples
    --------
    With the internet::

        permit = [(297000, 652000), (297400, 652000), (297200, 652300)]
        relief = wx.load_relief(permit, crs=32630)
    """
    from ..plotting._background import _to_world

    check_params(
        {"within": POSITIVE, "step": POSITIVE},
        {"within": within, "step": step},
    )
    corners = read_corners("quarry", quarry)
    low = np.floor((corners.min(axis=0) - within) / step) * step
    high = corners.max(axis=0) + within
    x, y = (
        np.arange(a, b + step, step)
        for a, b in zip(low, high, strict=True)
    )
    if x.size * y.size > 4_000_000:
        raise ValidationError(
            "This is too many points. Take a larger `step`, or a "
            "smaller `within`."
        )
    easting, northing = (v.ravel() for v in np.meshgrid(x, y))
    size = _TILE * 2**_LEVEL
    # The middle of the first pixel is at half a pixel.
    column, row = (
        v * size - 0.5 for v in _to_world(easting, northing, crs)
    )
    folder = Path(folder or Path.home() / ".watex" / "relief")
    first, last = (
        [int(f(v) // _TILE) for v in (column, row)]
        for f in (np.min, lambda v: np.max(v) + 1)
    )
    joined = np.block(
        [
            [
                _load_tile(i, j, folder)
                for i in range(first[0], last[0] + 1)
            ]
            for j in range(first[1], last[1] + 1)
        ]
    )
    elevation = ndimage.map_coordinates(
        joined,
        [row - first[1] * _TILE, column - first[0] * _TILE],
        order=1,
        mode="nearest",
    )
    table = pd.DataFrame(
        np.column_stack([easting, northing, elevation]),
        columns=_COLUMNS,
    )
    table.attrs = {"crs": crs, "credit": CREDIT}
    return table


def _load_tile(column: int, row: int, folder: Path) -> NDArray:
    from PIL import Image

    kept = folder / f"{_LEVEL}_{column}_{row}.png"
    if not kept.exists():
        data = _get(f"{_SERVER}{_LEVEL}/{column}/{row}.png")
        folder.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(data)
    with Image.open(io.BytesIO(kept.read_bytes())) as picture:
        red, green, blue = np.moveaxis(
            np.asarray(picture.convert("RGB"), float), -1, 0
        )
    return red * 256 + green + blue / 256 - 32768


class Ground(NamedTuple):
    """The elevation on a grid: one row for each northing."""

    x: NDArray
    y: NDArray
    z: NDArray
    step: float


def read_ground(relief: Any) -> Ground:
    """Return the grid, or make one from the points of a survey."""
    if not isinstance(relief, pd.DataFrame) or not set(
        _COLUMNS
    ) <= set(relief):
        raise ValidationError(
            "`relief` must be a table with easting, northing and "
            "elevation (m), such as the one of load_relief."
        )
    points = relief[_COLUMNS].to_numpy(float)
    points = points[np.isfinite(points).all(axis=1)]
    x, y = (np.unique(points[:, i].round(3)) for i in (0, 1))
    if len(x) < 5 or len(y) < 5:
        raise SurveyError("`relief` has too few points.")
    across = np.diff(x)
    even = np.allclose(across, across[0], rtol=0.01) and np.allclose(
        np.diff(y), across[0], rtol=0.01
    )
    if even and len(x) * len(y) == len(points):
        order = np.lexsort((points[:, 0], points[:, 1]))
        z = points[order, 2].reshape(len(y), len(x))
        return Ground(x, y, z, float(across[0]))
    from scipy.interpolate import griddata

    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    # At most 40,000 squares.
    step = max(np.sqrt(np.prod(high - low) / 40_000), 10.0)
    x, y = (
        np.arange(a, b, step) for a, b in zip(low, high, strict=True)
    )
    z = griddata(points[:, :2], points[:, 2], tuple(np.meshgrid(x, y)))
    return Ground(x, y, z, float(step))


def find_slope(z: NDArray, step: float, smooth: float) -> NDArray:
    """Return the slope (%) of the ground, without its small bumps."""
    if smooth > 0:
        z = ndimage.gaussian_filter(z, smooth / step, mode="nearest")
    return 100 * np.hypot(*np.gradient(z, step))


_AROUND = [
    (-1, -1), (-1, 0), (-1, 1), (0, -1),
    (0, 1), (1, -1), (1, 0), (1, 1),
]  # fmt: skip


def find_height(z: NDArray, step: float, surface: float) -> NDArray:
    """Return the height over the valley where the water goes (m).

    The water goes down from square to square. A square that gets the
    water of a ``surface`` (m2) is a valley. The holes are filled
    first, from the border to the inside (Barnes et al., 2014).
    """
    rows, columns = z.shape
    down = np.full(z.size, -1)
    seen = np.zeros(z.shape, bool)
    order: list[int] = []
    queue: list[tuple[float, int]] = []
    for i in range(rows):
        for j in range(columns):
            if i in (0, rows - 1) or j in (0, columns - 1):
                heapq.heappush(queue, (z[i, j], i * columns + j))
                seen[i, j] = True
    while queue:
        level, at = heapq.heappop(queue)
        order.append(at)
        i, j = divmod(at, columns)
        for a, b in _AROUND:
            k, m = i + a, j + b
            if 0 <= k < rows and 0 <= m < columns and not seen[k, m]:
                seen[k, m] = True
                down[k * columns + m] = at
                heapq.heappush(
                    queue, (max(level, z[k, m]), k * columns + m)
                )
    water = np.full(z.size, step**2)
    for at in reversed(order):
        if down[at] >= 0:
            water[down[at]] += water[at]
    flat = z.ravel()
    base = flat.copy()
    for at in order:
        # Before the first valley, the border is the lowest place.
        if water[at] < surface and down[at] >= 0:
            base[at] = base[down[at]]
    return np.maximum(flat - base, 0).reshape(z.shape)
