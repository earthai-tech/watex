"""Find the data files behind a map of Geosoft or ArcGIS."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..api.typing import PathLike
from ..exceptions import SurveyError

_KINDS = {
    "gdb": "database",
    "grd": "grid",
    "shp": "shapes",
    "ply": "polygon",
    "dbf": "table",
    "xls": "table",
    "xlsx": "table",
    "csv": "table",
    "tif": "picture",
    "jpg": "picture",
    "png": "picture",
    "lyr": "layer",
}
_ENDS = "|".join(sorted(_KINDS, key=len, reverse=True))
_FILE = re.compile(
    rf"[^\x00-\x1f\"*?<>|=;,()]{{1,200}}?\.(?:{_ENDS})(?![A-Za-z0-9.])",
    re.IGNORECASE,
)
_TEXT = re.compile(rb"[\x20-\x7e\xa0-\xff]{5,}")
_WIDE = re.compile(rb"(?:[\x20-\x7e\xa0-\xff]\x00){5,}")


def read_map_links(path: PathLike) -> pd.DataFrame:
    """List the data files that a map of Geosoft or ArcGIS uses.

    A ``.map`` of Oasis montaj or an ``.mxd`` of ArcMap is a drawing
    in a private format: its colors and titles cannot be read here.
    But it names the databases and the grids that it shows, and WATex
    opens these.

    Parameters
    ----------
    path : str or path-like
        A ``.map`` or ``.mxd`` file.

    Returns
    -------
    DataFrame
        ``file``, the name in the map, ``kind``, such as "database" or
        "grid", and ``found``: the file beside the map, or an empty
        text if it is not there.

    See Also
    --------
    read_geosoft : Open a database.
    read_grid : Open a grid.

    Examples
    --------
    >>> import watex as wx
    >>> wx.read_map_links("quarry.map")  # doctest: +SKIP
    """
    path = Path(path)
    if path.suffix.lower() not in (".map", ".mxd"):
        raise SurveyError(f"{path.name!r} is not a .map or .mxd file.")
    raw = path.read_bytes()
    texts = [
        m.group().decode("cp1252", "replace")
        for m in _TEXT.finditer(raw)
    ]
    texts += [
        m.group().decode("utf-16le") for m in _WIDE.finditer(raw)
    ]
    around = {p.name.lower(): p for p in path.parent.iterdir()}
    files: dict[str, dict[str, str]] = {}
    for text in texts:
        for found in _FILE.finditer(text):
            name = found.group().strip().removeprefix(".\\")
            short = re.split(r"[\\/]", name)[-1]
            if short.lower() in files or short.startswith("."):
                continue
            place = around.get(short.lower())
            files[short.lower()] = {
                "file": name,
                "kind": _KINDS[short.rsplit(".", 1)[1].lower()],
                "found": "" if place is None else str(place),
            }
    if not files:
        raise SurveyError(
            f"{path.name!r} names no data file. Its data can be "
            "inside the map: export them from the program that made "
            "it."
        )
    return pd.DataFrame(files.values())
