"""Coordinates of stations."""

from __future__ import annotations

import re

import numpy as np

from ..api.typing import ArrayLike, NDArray
from ..exceptions import ValidationError
from .optional import import_optional

__all__ = [
    "bearing",
    "distance_along",
    "parse_angle",
    "to_latlon",
    "to_utm",
    "utm_epsg",
]


# Size and shape of the Earth in WGS 84.
_RADIUS = 6378137.0
_FLATNESS = 1 / 298.257223563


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
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    if x.shape == y.shape == (1,):
        # pyproj 3.6 takes an array of one point for a number.
        out = transformer.transform(x[0], y[0], errcheck=True)
        return np.array([out[0]]), np.array([out[1]])
    out = transformer.transform(x, y, errcheck=True)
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
    if 1 <= epsg % 100 <= 60 and epsg // 100 in (326, 327):
        easting, northing = _to_zone(
            np.radians(np.asarray(latitude, dtype=float)),
            np.asarray(longitude, dtype=float),
            epsg,
        )
    else:
        easting, northing = _transform(longitude, latitude, 4326, epsg)
    return easting, northing, epsg


def _to_zone(
    latitude: NDArray, longitude: NDArray, epsg: int
) -> tuple[NDArray, NDArray]:
    """Project on a UTM zone, to less than 1 mm (Krueger, 1912)."""
    n = _FLATNESS / (2 - _FLATNESS)
    series = (
        n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16,
        13 * n**2 / 48 - 3 * n**3 / 5,
        61 * n**3 / 240,
    )
    radius = _RADIUS / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    away = np.radians(longitude - (6 * (epsg % 100) - 183))
    e = np.sqrt(_FLATNESS * (2 - _FLATNESS))
    s = np.sin(latitude)
    t = np.sinh(np.arctanh(s) - e * np.arctanh(e * s))
    xi = np.arctan2(t, np.cos(away))
    eta = np.arctanh(np.sin(away) / np.hypot(1, t))
    x, y = eta, xi
    for j, a in enumerate(series, 1):
        x = x + a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        y = y + a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
    south = 1e7 if epsg // 100 == 327 else 0.0
    return 5e5 + 0.9996 * radius * x, south + 0.9996 * radius * y


def to_latlon(
    easting: ArrayLike, northing: ArrayLike, *, epsg: int
) -> tuple[NDArray, NDArray]:
    """Convert projected metres to WGS 84 latitude and longitude."""
    longitude, latitude = _transform(easting, northing, epsg, 4326)
    return latitude, longitude


def parse_angle(text: str | float) -> float:
    """Convert degrees, minutes and seconds to decimal degrees.

    The letters S, W and O (*ouest*) give a negative value.

    Examples
    --------
    >>> from watex.utils.geo import parse_angle
    >>> parse_angle("3° 30' 36'' W")
    -3.51
    >>> parse_angle("06°45'")
    6.75
    """
    if isinstance(text, (int, float, np.number)):
        return float(text)
    parts = re.findall(r"\d+(?:[.,]\d+)?", text)
    if not 1 <= len(parts) <= 3:
        raise ValidationError(
            f"{text!r} is not an angle such as 3° 30' 36'' W."
        )
    values = [float(p.replace(",", ".")) for p in parts]
    if any(v >= 60 for v in values[1:]):
        raise ValidationError(
            f"{text!r}: minutes and seconds must be less than 60."
        )
    size = sum(v / 60**i for i, v in enumerate(values))
    negative = text.strip().startswith("-") or re.search(
        "[SWOswo]", text
    )
    return -size if negative else size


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
