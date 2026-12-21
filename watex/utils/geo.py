"""Coordinates of stations."""

from __future__ import annotations

import numpy as np

from ..api.typing import ArrayLike, NDArray
from ..exceptions import ValidationError
from .optional import import_optional

__all__ = [
    "bearing",
    "distance_along",
    "to_latlon",
    "to_utm",
    "utm_epsg",
]


def utm_epsg(latitude: float, longitude: float) -> int:
    """Return the EPSG code of the WGS 84 UTM zone of a point.

    The special zones of Norway and Svalbard are not used.

    Examples
    --------
    >>> from watex.utils.geo import utm_epsg
    >>> utm_epsg(9.5, -6.5)  # northern Ivory Coast
    32629
    """
    if not (-80 <= latitude <= 84 and -180 <= longitude <= 180):
        raise ValidationError(
            f"No UTM zone for latitude {latitude:g}, longitude "
            f"{longitude:g}. Check that latitude and longitude are "
            "not swapped."
        )
    zone = min(int((longitude + 180) // 6) + 1, 60)
    return (32600 if latitude >= 0 else 32700) + zone


def _transform(
    x, y, source: int, target: int
) -> tuple[NDArray, NDArray]:
    pyproj = import_optional("pyproj", purpose="Coordinate conversion")
    transformer = pyproj.Transformer.from_crs(
        source, target, always_xy=True
    )
    out = transformer.transform(
        np.array(x, dtype=float),
        np.array(y, dtype=float),
        errcheck=True,
    )
    return np.asarray(out[0]), np.asarray(out[1])


def to_utm(
    latitude: ArrayLike,
    longitude: ArrayLike,
    *,
    epsg: int | None = None,
) -> tuple[NDArray, NDArray, int]:
    """Convert WGS 84 degrees to easting and northing, in metres.

    All points use one zone, that of the mean position unless ``epsg``
    is given. Returns easting, northing and the EPSG code.
    """
    if epsg is None:
        epsg = utm_epsg(
            float(np.mean(latitude)), float(np.mean(longitude))
        )
    easting, northing = _transform(longitude, latitude, 4326, epsg)
    return easting, northing, epsg


def to_latlon(
    easting: ArrayLike, northing: ArrayLike, *, epsg: int
) -> tuple[NDArray, NDArray]:
    """Convert projected metres to WGS 84 latitude and longitude."""
    longitude, latitude = _transform(easting, northing, epsg, 4326)
    return latitude, longitude


def distance_along(
    easting: ArrayLike, northing: ArrayLike
) -> NDArray[np.float64]:
    """Return the distance of each station along the line."""
    steps = np.hypot(
        np.diff(np.asarray(easting, dtype=float)),
        np.diff(np.asarray(northing, dtype=float)),
    )
    return np.concatenate([[0.0], np.cumsum(steps)])


def bearing(easting: ArrayLike, northing: ArrayLike) -> float:
    """Return the direction from the first to the last station.

    In degrees clockwise from grid north, from 0 to 360.
    """
    x, y = (
        np.asarray(easting, dtype=float),
        np.asarray(northing, dtype=float),
    )
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    if dx == 0 and dy == 0:
        raise ValidationError(
            "The first and last stations are at the same place."
        )
    return float(np.degrees(np.arctan2(dx, dy)) % 360)
