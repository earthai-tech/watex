"""Read the points of a GPS."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..api.typing import PathLike
from ..exceptions import SurveyError
from ..utils.geo import distance_along, to_utm

_UTM = re.compile(r"(\d{1,2}) ?([C-X]) (\d+) (\d+)")
# Degrees, and maybe minutes and seconds.
_ANGLE = r" ?(\d+(?:\.\d+)?)" + r"(?: (\d+(?:\.\d+)?))?" * 2
_DEGREES = re.compile(rf"([NS]){_ANGLE}[ ,]+([EW]){_ANGLE}")


def read_waypoints(path: PathLike) -> pd.DataFrame:
    """Read the points of a GPS, in the text of Garmin MapSource.

    Parameters
    ----------
    path : str or path-like
        The text file that MapSource or BaseCamp exported.

    Returns
    -------
    DataFrame
        ``name``, ``easting`` and ``northing`` (m), ``elevation`` (m)
        when the GPS gave it, and ``distance`` (m) along the points,
        in the order of the file. ``frame.attrs["log"]`` has the UTM
        zone.

    See Also
    --------
    read_ert : Its ``topography`` can be such a file.

    Examples
    --------
    >>> import watex as wx
    >>> points = wx.read_waypoints("L1.txt")  # doctest: +SKIP
    """
    path = Path(path)
    frame = load(path)
    if frame is None:
        raise SurveyError(
            f"{path.name!r} is not a text of Garmin MapSource. Its "
            "first line should start with 'Grid'."
        )
    return frame


def load(path: Path) -> pd.DataFrame | None:
    """Return the points, or None if the file is something else."""
    raw = path.read_bytes()
    if not raw.lstrip(b"\xef\xbb\xbf").startswith(b"Grid\t"):
        return None
    names, places, heights, zones = [], [], [], set()
    header: list[str] = []
    for row in raw.decode("cp1252", errors="replace").splitlines():
        cells = [c.strip() for c in row.split("\t")]
        if cells[0] == "Header" and "Position" in cells:
            header = header or cells
        if cells[0] != "Waypoint" or not header:
            continue
        given = dict(zip(header, cells, strict=False))
        x, y, zone = _locate(given["Position"], cells[1])
        names.append(cells[1])
        places.append((x, y))
        zones.add(zone)
        heights.append(_height(given.get("Altitude", "")))
    if not names:
        raise SurveyError(f"{path.name!r} has no waypoint.")
    if len(zones) > 1:
        raise SurveyError(
            f"The points are in several UTM zones: {sorted(zones)}."
        )
    x, y = zip(*places, strict=True)
    out = pd.DataFrame(
        {"name": names, "easting": x, "northing": y}, dtype=object
    ).astype({"easting": float, "northing": float})
    if not pd.isna(heights).all():
        out["elevation"] = heights
    out["distance"] = distance_along(out["easting"], out["northing"])
    out.attrs["log"] = [f"UTM zone {zones.pop()}."]
    return out


def _locate(text: str, name: str) -> tuple[float, float, str]:
    found = _UTM.fullmatch(text)
    if found:
        zone, band, x, y = found.groups()
        side = "N" if band >= "N" else "S"
        return float(x), float(y), f"{int(zone)}{side}"
    found = _DEGREES.fullmatch(re.sub(r"[°'\"]", "", text))
    if not found:
        raise SurveyError(
            f"The position of {name!r} was not understood: {text!r}. "
            "Export the points with the grid 'UTM'."
        )
    parts = found.groups()
    angles = []
    for side, *numbers in (parts[:4], parts[4:]):
        value = sum(
            float(v or 0) / 60**i for i, v in enumerate(numbers)
        )
        angles.append(-value if side in "SW" else value)
    x, y, zone = to_utm([angles[0]], [angles[1]])
    side = "N" if zone < 32700 else "S"
    return float(x[0]), float(y[0]), f"{zone % 100}{side}"


def _height(text: str) -> float:
    found = re.fullmatch(r"(-?\d+(?:\.\d+)?) ?(m|ft)", text)
    if not found:
        return float("nan")
    return float(found[1]) * (0.3048 if found[2] == "ft" else 1)
