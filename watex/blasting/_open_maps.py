"""Houses, roads and water around a place, from free maps.

Overture Maps joins OpenStreetMap with the buildings that Google and
Microsoft found on satellite images. Its files are public and very
large, so only the parts that hold the place are read.
"""

from __future__ import annotations

import io
import json
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike
from ..compat.sklearn import POSITIVE, check_params
from ..exceptions import SurveyError, ValidationError
from ._shapes import measure, read_corners, read_wkb

__all__ = ["CREDIT", "load_places"]

CREDIT = (
    "Places: OpenStreetMap contributors, Overture Maps Foundation, "
    "Google, Microsoft"
)
_SERVER = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/"
_LAYERS = {
    "building": "theme=buildings/type=building/",
    "road": "theme=transportation/type=segment/",
    "water": "theme=base/type=water/",
    "land": "theme=base/type=land_use/",
    "work": "theme=base/type=infrastructure/",
}
_SQUARE = 0.1  # degrees, side of the squares that are kept
_WALK = {
    "path",
    "footway",
    "steps",
    "cycleway",
    "bridleway",
    "pedestrian",
}
_COLUMNS = [
    "kind",
    "name",
    "detail",
    "source",
    "date",
    "confidence",
    "shape",
    "outline",
]


def load_places(
    quarry: ArrayLike | pd.DataFrame,
    *,
    crs: int,
    within: float = 2000.0,
    folder: str | Path | None = None,
) -> pd.DataFrame:
    """Read the houses, roads and water around a quarry.

    They come from Overture Maps, which is free and covers the world.
    The first call needs the internet and about one minute. The answer
    is kept on your computer, so the next ones work without it.

    Parameters
    ----------
    quarry : array-like or DataFrame
        The (easting, northing) of the corners of the quarry or of the
        permit (m).
    crs : int
        EPSG code of these coordinates, such as 32630 for UTM zone 30N.
    within : float, default=2000.0
        How far to look around the quarry (m).
    folder : str or Path, optional
        Where to keep the answers. By default, the folder
        ``.watex/places`` of the user.

    Returns
    -------
    DataFrame
        One row for each place. ``kind`` is ``"building"``,
        ``"road"``, ``"path"``, ``"railway"``, ``"water"``,
        ``"water point"``, ``"power line"`` or ``"protected area"``.
        ``outline`` has its corners in your coordinates, ``source`` and
        ``date`` say who drew it and when, and ``confidence`` is given
        for the buildings that a computer found. ``attrs["credit"]``
        must stay on what you publish.

    See Also
    --------
    BlastSurroundings : Distance to each place, and the charge.

    Notes
    -----
    The map is not complete. In three villages compared with an image,
    two had many houses that it does not show. The wells and the
    sacred places are rarely there, and a rock can be taken for a
    house. Check the nearest places on the field.

    The server sees which large part of the world is read, never the
    corners of your quarry.

    Examples
    --------
    With the internet::

        permit = [(297000, 652000), (297400, 652000), (297200, 652300)]
        places = wx.load_places(permit, crs=32630)
    """
    from ..utils.geo import to_latlon, to_utm
    from ..utils.optional import import_optional

    check_params({"within": POSITIVE}, {"within": within})
    corners = read_corners("quarry", quarry)
    low, high = (
        corners.min(axis=0) - within,
        corners.max(axis=0) + within,
    )
    x, y = np.meshgrid(*np.linspace(low, high, 5).T)
    pyproj = import_optional("pyproj", purpose="Reading a map")
    try:
        latitude, longitude = to_latlon(x.ravel(), y.ravel(), epsg=crs)
    except pyproj.exceptions.ProjError as error:
        raise ValidationError(
            f"The corners of `quarry` don't fit crs={crs}. {error}"
        ) from error
    box = (
        longitude.min(),
        latitude.min(),
        longitude.max(),
        latitude.max(),
    )
    folder = Path(folder or Path.home() / ".watex" / "places")
    raw, release = _load_square(box, folder)
    keep = (
        (raw["xmin"] <= box[2])
        & (raw["xmax"] >= box[0])
        & (raw["ymin"] <= box[3])
        & (raw["ymax"] >= box[1])
    )
    rows = []
    for row in raw[keep].to_dict("records"):
        shape, parts = read_wkb(row["geometry"])
        parts = [
            np.column_stack(to_utm(p[:, 1], p[:, 0], epsg=crs)[:2])
            for p in parts
            if len(p)
        ]
        rows.append({**row, "shape": shape, "outline": parts})
    table = pd.DataFrame(rows, columns=_COLUMNS)
    distance, _ = measure(
        corners, list(table["outline"]), list(table["shape"])
    )
    order = np.argsort(distance, kind="stable")
    order = order[distance[order] <= within]
    table = table.iloc[order].reset_index(drop=True)
    table.attrs = {
        "crs": crs,
        "credit": CREDIT,
        "release": release,
        "within": within,
    }
    return table


def _load_square(
    box: tuple[float, ...], folder: Path
) -> tuple[pd.DataFrame, str]:
    """Return all that is in the squares of a fixed grid."""
    west, south = (int(np.floor(v / _SQUARE)) for v in box[:2])
    east, north = (int(np.ceil(v / _SQUARE)) for v in box[2:])
    name = f"{west}_{south}_{east}_{north}"
    kept = sorted(folder.glob(f"*__{name}.parquet"))
    if kept:
        found = pd.read_parquet(kept[-1])
        return found, kept[-1].name.partition("__")[0]
    square = tuple(v * _SQUARE for v in (west, south, east, north))
    release = _find_release()
    folder.mkdir(parents=True, exist_ok=True)
    found = pd.DataFrame(
        [
            row
            for layer in _LAYERS
            for row in _load_layer(layer, square, release, folder)
        ],
        columns=[
            *_COLUMNS[:6],
            *("geometry", "xmin", "ymin", "xmax", "ymax"),
        ],
    )
    found["confidence"] = found["confidence"].astype(float)
    found.to_parquet(folder / f"{release}__{name}.parquet")
    return found, release


def _load_layer(
    layer: str, square: tuple[float, ...], release: str, folder: Path
) -> list[dict[str, Any]]:
    index = _load_index(layer, release, folder)
    west, south, east, north = square
    edge = index["edge"]
    wanted = np.flatnonzero(
        (edge[:, 0] < east)
        & (edge[:, 1] < north)
        & (edge[:, 2] > west)
        & (edge[:, 3] > south)
    )

    def load(i: int) -> list[dict[str, Any]]:
        file = index["files"][index["file"][i]]
        return _read_part(layer, file, int(index["group"][i]), square)

    with ThreadPoolExecutor(6) as pool:
        return [row for part in pool.map(load, wanted) for row in part]


def _read_part(
    layer: str, file: list, group: int, square: tuple[float, ...]
) -> list[dict[str, Any]]:
    parquet = _parquet()
    west, south, east, north = square
    columns = [
        "bbox",
        "geometry",
        "names",
        "sources",
        "subtype",
        "class",
    ]
    with parquet.ParquetFile(_Online(*file)) as opened:
        table = opened.read_row_group(group, columns=columns)
    box = table.column("bbox").combine_chunks()
    edge = {
        n: box.field(n).to_numpy(zero_copy_only=False)
        for n in ("xmin", "ymin", "xmax", "ymax")
    }
    near = np.flatnonzero(
        (edge["xmin"] < east)
        & (edge["ymin"] < north)
        & (edge["xmax"] > west)
        & (edge["ymax"] > south)
    )
    rows = []
    for i, row in zip(near, table.take(near).to_pylist(), strict=True):
        kind = name_kind(layer, row["subtype"], row["class"])
        if kind is None:
            continue
        source = (row["sources"] or [{}])[0]
        names = row["names"] or {}
        rows.append(
            {
                "kind": kind,
                "name": names.get("primary") or "",
                "detail": row["class"] or row["subtype"] or "",
                "source": source.get("dataset") or "",
                "date": (source.get("update_time") or "")[:10],
                "confidence": source.get("confidence"),
                "geometry": row["geometry"],
                **{n: float(v[i]) for n, v in edge.items()},
            }
        )
    return rows


def name_kind(
    layer: str, subtype: str | None, detail: str | None
) -> str | None:
    """Return the kind of a place, or None if it does not matter."""
    if layer == "building":
        return "building"
    if layer == "road":
        if subtype == "rail":
            return "railway"
        if subtype == "water":
            return None
        return "path" if detail in _WALK else "road"
    if layer == "water":
        return None if detail == "swimming_pool" else "water"
    if layer == "land":
        return "protected area" if subtype == "protected" else None
    if detail in ("power_line", "minor_line"):
        return "power line"
    if detail in ("drinking_water", "water_tower", "water_well"):
        return "water point"
    return None


def _find_release() -> str:
    text = _get(
        f"{_SERVER}?"
        + urllib.parse.urlencode(
            {"list-type": 2, "prefix": "release/", "delimiter": "/"}
        )
    ).decode()
    found = re.findall(r"<Prefix>release/([^<]+)/</Prefix>", text)
    if not found:
        raise SurveyError("The server of Overture Maps has no map.")
    return sorted(found)[-1]


def _load_index(
    layer: str, release: str, folder: Path
) -> dict[str, Any]:
    """Say which part of the world each part of the files holds."""
    kept = folder / f"index_{layer}_{release}.json"
    if not kept.exists():
        files = _list_files(f"release/{release}/{_LAYERS[layer]}")
        with ThreadPoolExecutor(24) as pool:
            parts = list(pool.map(lambda f: _read_edges(*f), files))
        kept.write_text(json.dumps({"files": files, "parts": parts}))
        for old in folder.glob(f"index_{layer}_*.json"):
            if old != kept:
                old.unlink()
    read = json.loads(kept.read_text())
    sizes = [len(p) for p in read["parts"]]
    return {
        "files": read["files"],
        "file": np.repeat(np.arange(len(sizes)), sizes),
        "group": np.concatenate([np.arange(n) for n in sizes]),
        "edge": np.array([e for p in read["parts"] for e in p]),
    }


def _list_files(prefix: str) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    more = ""
    while True:
        query: dict[str, Any] = {"list-type": 2, "prefix": prefix}
        if more:
            query["continuation-token"] = more
        text = _get(
            f"{_SERVER}?{urllib.parse.urlencode(query)}"
        ).decode()
        found += [
            (key, int(size))
            for key, size in re.findall(
                r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", text
            )
            if key.endswith(".parquet")
        ]
        token = re.search(r"<NextContinuationToken>([^<]*)", text)
        if not token:
            return found
        more = token[1]


def _read_edges(key: str, size: int) -> list[list[float]]:
    """Read the end of a file, which describes its parts."""
    url = _SERVER + urllib.parse.quote(key)
    (length,) = struct.unpack("<I", _get(url, size - 8, size - 5))
    about = _parquet().read_metadata(
        io.BytesIO(b"PAR1" + _get(url, size - length - 8, size - 1))
    )
    names = [
        about.schema.column(i).path for i in range(about.num_columns)
    ]
    at = [
        names.index(f"bbox.{n}")
        for n in ("xmin", "ymin", "xmax", "ymax")
    ]
    edges = []
    for g in range(about.num_row_groups):
        group = about.row_group(g)
        seen = [group.column(i).statistics for i in at]
        edges.append(
            [seen[0].min, seen[1].min, seen[2].max, seen[3].max]
        )
    return edges


def _parquet() -> Any:
    from ..utils.optional import import_optional

    return import_optional(
        "pyarrow.parquet", purpose="Reading the places of a map"
    )


class _Online(io.RawIOBase):
    """A file of the server, read by parts."""

    def __init__(self, key: str, size: int) -> None:
        self.url = _SERVER + urllib.parse.quote(key)
        self.size, self.at = size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, count: int = -1) -> bytes:
        left = self.size - self.at
        count = left if count < 0 else min(count, left)
        if count <= 0:
            return b""
        data = _get(self.url, self.at, self.at + count - 1)
        self.at += len(data)
        return data


def _get(
    url: str, start: int | None = None, stop: int | None = None
) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "watex"}
    )
    if start is not None:
        request.add_header("Range", f"bytes={start}-{stop}")
    error: Exception | None = None
    for _ in range(4):
        try:
            with urllib.request.urlopen(request, timeout=90) as answer:
                return answer.read()
        except urllib.error.HTTPError as refused:
            refused.close()
            error = refused
            break
        except OSError as lost:
            error = lost
    raise SurveyError(
        f"The free map can't be read ({error}). Check the internet "
        "connection, or give your own table of places."
    ) from error
