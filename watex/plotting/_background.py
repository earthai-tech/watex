"""Pictures of the ground from an online map, under a figure."""

from __future__ import annotations

import io
import math
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from ..api.typing import NDArray
from ..exceptions import SurveyError, ValidationError, WatexWarning

__all__ = ["Background", "find_background", "load_background"]

_TILE = 256  # pixels on each side
_FINEST = 19
_WIDTH = 1200  # pixels wanted across the figure
_MOST_TILES = 150


@dataclass(frozen=True)
class Background:
    """An online map made of square pictures."""

    address: str
    credit: str


SATELLITE = Background(
    # Without blankTile, the server draws "no data" in the picture.
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}?blankTile=false",
    "Image: Esri, Vantor, Earthstar Geographics, and the GIS User "
    "Community",
)


def find_background(name: str, credit: str | None) -> Background:
    """Return the map called ``name``, or the one at an address."""
    if name == "satellite":
        return Background(
            SATELLITE.address, credit or SATELLITE.credit
        )
    fields = ("{x}", "{y}", "{z}")
    if name.startswith("https://") and all(
        field in name for field in fields
    ):
        if not credit:
            raise ValidationError(
                "Give `credit` with your own map: the text that its "
                "owner asks you to show."
            )
        return Background(name, credit)
    raise ValidationError(
        "`background` must be 'satellite', or an https address with "
        f"{{x}}, {{y}} and {{z}}, got {name!r}."
    )


def load_background(
    background: Background,
    limits: tuple[float, float, float, float],
    crs: Any,
) -> NDArray[np.uint8]:
    """Return the picture of a rectangle, drawn in its coordinates.

    ``limits`` are west, east, south and north in the units of
    ``crs``. The first row of the picture is the north.
    """
    west, east, south, north = limits
    step = max(east - west, north - south) / _WIDTH
    _warn_old_system(crs)
    x = np.arange(west + step / 2, east, step)
    y = np.arange(north - step / 2, south, -step)
    # Position on the world, from 0 to 1. A coarse grid is enough,
    # because the projection changes slowly.
    rough_x = np.linspace(x[0], x[-1], 33)
    rough_y = np.linspace(y[0], y[-1], 33)
    column, row = _to_world(*np.meshgrid(rough_x, rough_y), crs)
    column, row = (_refine(a, y.size, x.size) for a in (column, row))

    across = np.hypot(
        np.ptp(column[0]) / x.size, np.ptp(row[0]) / x.size
    )
    zoom = math.ceil(math.log2(1 / (_TILE * across)) - 0.5)
    for level in range(min(max(zoom, 0), _FINEST), -1, -1):
        size = _TILE * 2**level
        # The middle of the first pixel is at half a pixel.
        u, v = column * size - 0.5, row * size - 0.5
        mosaic = _join(background, level, u, v)
        if mosaic is not None:
            return _sample(*mosaic, u, v)
    raise SurveyError("The map has no picture of this place.")


def _warn_old_system(crs: Any) -> None:
    """Warn if nobody published how to go from ``crs`` to a GPS.

    Pyproj then changes the projection only, without a word, and the
    points are about 100 m from their place.
    """
    from pyproj import CRS, exceptions
    from pyproj.transformer import TransformerGroup

    try:
        system = CRS.from_user_input(crs)
        with warnings.catch_warnings():
            # About finer grids that pyproj could download.
            warnings.simplefilter("ignore")
            ways = TransformerGroup(system, 4326).transformers
    except exceptions.ProjError:
        return  # The conversion explains the error.
    ellipsoid = system.ellipsoid
    # Systems on this ellipsoid, or nearly, agree with a GPS to 1 or
    # 2 m, so the simple way is right for them.
    modern = ellipsoid is not None and (
        abs(ellipsoid.semi_major_metre - 6378137) < 0.5
    )
    if modern or any(way.accuracy >= 0 for way in ways):
        return
    warnings.warn(
        f"The exact change from {system.name!r} to the background is "
        "not public, so the points can be 100 m beside their place. "
        "Measure the distance on the image and give it to `shift`.",
        WatexWarning,
        stacklevel=4,
    )


def _to_world(x, y, crs) -> tuple[NDArray, NDArray]:
    from ..utils.geo import to_latlon
    from ..utils.optional import import_optional

    pyproj = import_optional("pyproj", purpose="A background map")
    try:
        latitude, longitude = to_latlon(x, y, epsg=crs)
    except pyproj.exceptions.ProjError as error:
        raise ValidationError(
            f"The coordinates don't fit crs={crs!r}. {error}"
        ) from error
    if np.abs(latitude).max() > 85:
        raise ValidationError(
            "Online maps stop at 85 degrees of latitude. Check `crs`."
        )
    sine = np.sin(np.radians(latitude))
    return (
        (longitude + 180) / 360,
        0.5 - np.log((1 + sine) / (1 - sine)) / (4 * np.pi),
    )


def _refine(rough: NDArray, rows: int, columns: int) -> NDArray:
    from scipy.ndimage import map_coordinates

    grid = np.meshgrid(
        np.linspace(0, rough.shape[0] - 1, rows),
        np.linspace(0, rough.shape[1] - 1, columns),
        indexing="ij",
    )
    return map_coordinates(rough, grid, order=1, mode="nearest")


def _join(
    background: Background, level: int, u: NDArray, v: NDArray
) -> tuple[NDArray, int, int] | None:
    """Return the pictures joined in one, or None if one is missing."""
    first_x, last_x = _range(u, level)
    first_y, last_y = _range(v, level)
    places = [
        (i, j)
        for i in range(first_x, last_x + 1)
        for j in range(first_y, last_y + 1)
    ]
    if len(places) > _MOST_TILES:
        return None
    with ThreadPoolExecutor(6) as pool:
        tiles = list(
            pool.map(
                lambda place: _download(
                    background.address.format(
                        x=place[0], y=place[1], z=level
                    )
                ),
                places,
            )
        )
    if any(tile is None for tile in tiles):
        return None
    joined = np.zeros(
        (
            (last_y - first_y + 1) * _TILE,
            (last_x - first_x + 1) * _TILE,
            3,
        ),
        np.uint8,
    )
    for (i, j), tile in zip(places, tiles, strict=True):
        top, left = (j - first_y) * _TILE, (i - first_x) * _TILE
        joined[top : top + _TILE, left : left + _TILE] = tile
    return joined, first_x * _TILE, first_y * _TILE


def _range(pixels: NDArray, level: int) -> tuple[int, int]:
    last = 2**level - 1
    low = int(pixels.min() // _TILE)
    high = int((pixels.max() + 1) // _TILE)
    return max(low, 0), min(high, last)


def _sample(
    joined: NDArray, left: int, top: int, u: NDArray, v: NDArray
) -> NDArray[np.uint8]:
    from scipy.ndimage import map_coordinates

    return np.stack(
        [
            map_coordinates(
                joined[..., band],
                [v - top, u - left],
                order=1,
                mode="nearest",
            )
            for band in range(3)
        ],
        axis=-1,
    )


@lru_cache(maxsize=512)
def _download(address: str) -> NDArray[np.uint8] | None:
    """Return one picture, or None if the map has none there."""
    from PIL import Image

    request = urllib.request.Request(
        address, headers={"User-Agent": "watex"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            content = answer.read()
    except urllib.error.HTTPError as error:
        error.close()
        if error.code == 404:
            return None
        raise _unreachable(error) from error
    except OSError as error:
        raise _unreachable(error) from error
    with Image.open(io.BytesIO(content)) as picture:
        tile = np.asarray(picture.convert("RGB"))
    if tile.shape != (_TILE, _TILE, 3):
        raise SurveyError(
            f"The map must give pictures of {_TILE} by {_TILE} "
            f"pixels, got {tile.shape[1]} by {tile.shape[0]}."
        )
    return tile


def _unreachable(error: Exception) -> SurveyError:
    return SurveyError(
        f"The background map can't be downloaded ({error}). Check "
        "the internet connection, or use background=None."
    )
