"""Points, lines and polygons for ArcGIS, QGIS and Geosoft."""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import PathLike
from ..compat.sklearn import StrOptions, validate_params
from ..exceptions import SurveyError, ValidationError
from ..utils.optional import import_optional
from ..utils.validation import find_columns
from ._geosoft import write_xyz

_CODES = {"points": 1, "lines": 3, "polygon": 5}
_JSON = {
    "points": "Point",
    "lines": "LineString",
    "polygon": "Polygon",
}
_WRITTEN = (".shp", ".geojson", ".xyz", ".csv", ".ply")
Place = np.ndarray
Shape = tuple[list[Place], dict[str, Any]]


@validate_params(
    {
        "shape": [StrOptions(_CODES)],
        "by": [str, None],
    }
)
def export_map(
    data: pd.DataFrame,
    path: PathLike,
    *,
    shape: str = "points",
    by: str | None = None,
    crs: int | str | None = None,
) -> Path:
    """Write stations, lines or polygons for ArcGIS, QGIS or Geosoft.

    Parameters
    ----------
    data : DataFrame
        One row for each point, with ``easting`` and ``northing``, or
        ``longitude`` and ``latitude``. Usual names such as ``x`` and
        ``y`` are found too. The other columns are kept.
    path : str or path-like
        The end of the name chooses the format: ``.shp`` for ArcGIS
        and QGIS, ``.geojson`` for QGIS and web maps, ``.xyz`` for
        Geosoft, ``.csv`` for a spreadsheet, and ``.ply`` for a
        polygon of Geosoft.
    shape : {"points", "lines", "polygon"}, default="points"
        ``"lines"`` joins the points of each line, and ``"polygon"``
        also closes them. Only ``.shp`` and ``.geojson`` have lines.
    by : str, optional
        The column that separates the lines or the polygons. By
        default ``line`` or ``shape``, if there is one.
    crs : int or str, optional
        Coordinate system, as an EPSG code such as 32629 for UTM zone
        29N. The map is then at its place in ArcGIS.

    Returns
    -------
    Path
        The file. A shapefile also has ``.shx``, ``.dbf`` and, with
        ``crs``, ``.prj``: keep these files together.

    See Also
    --------
    read_shapes : Read such files.
    watex.MapGrid.save : Write a grid.

    Notes
    -----
    A shapefile keeps 10 letters of each column name.

    Examples
    --------
    >>> import watex as wx
    >>> stations = wx.datasets.load_gbalo()
    >>> file = wx.export_map(
    ...     stations, "stations.shp", crs=32629
    ... )  # doctest: +SKIP
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in _WRITTEN:
        raise ValidationError(
            f"WATex cannot write {path.suffix or 'this file'!r}. Use "
            f"one of {', '.join(_WRITTEN)}. The maps of Geosoft "
            "(.map) and ArcGIS (.mxd) are drawings: add these files "
            "to them."
        )
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValidationError("`data` must be a DataFrame with rows.")
    x, y, degrees = _find_places(data)
    code = check_crs(crs)
    if degrees and code not in (None, 4326):
        raise ValidationError(
            "Longitude and latitude are WGS 84. Leave out `crs`."
        )
    code = 4326 if degrees else code
    known = data[[x, y]].notna().all(axis=1)
    if not known.all():
        raise SurveyError(
            f"{(~known).sum()} row(s) have no coordinates. Remove "
            "them, or complete them, before the export."
        )
    if suffix in (".xyz", ".csv"):
        # Geosoft wants the coordinates before the values.
        first = [c for c in ("line",) if c in data]
        order = [*first, x, y]
        table = data[order + [c for c in data if c not in order]]
        if suffix == ".csv":
            table.to_csv(path, index=False)
        else:
            write_xyz(table, path)
        return path
    if suffix == ".ply":
        shape = "polygon"
    shapes = list(_make_shapes(data, x, y, shape, by))
    if suffix == ".ply":
        _write_ply(path, shapes)
    elif suffix == ".shp":
        _write_shapefile(path, shapes, _CODES[shape])
        write_prj(path, code)
    else:
        _write_geojson(path, shapes, shape, code)
    return path


def read_shapes(path: PathLike) -> pd.DataFrame:
    """Read points, lines or polygons of ArcGIS, QGIS or Geosoft.

    Parameters
    ----------
    path : str or path-like
        A shapefile (``.shp``, with its ``.dbf`` beside it), a
        ``.geojson`` file or a polygon of Geosoft (``.ply``).

    Returns
    -------
    DataFrame
        One row for each point: ``shape``, the number of the point,
        line or polygon, ``part``, then ``easting`` and ``northing``,
        or ``longitude`` and ``latitude``, and the other columns of
        the file. In a polygon, ``part`` 0 is the outside, and the
        next ones are other parts or holes.

    See Also
    --------
    export_map : Write such files.

    Examples
    --------
    >>> import watex as wx
    >>> outcrop = wx.read_shapes("outcrop.ply")  # doctest: +SKIP
    """
    path = Path(path)
    readers = {
        ".shp": _read_shapefile,
        ".geojson": _read_geojson,
        ".json": _read_geojson,
        ".ply": _read_ply,
    }
    reader = readers.get(path.suffix.lower())
    if reader is None:
        raise SurveyError(
            f"{path.name!r} is not a .shp, .geojson or .ply file."
        )
    try:
        shapes, degrees = reader(path)
    except SurveyError:
        raise
    except (struct.error, KeyError, IndexError, ValueError):
        raise SurveyError(
            f"{path.name!r} is damaged, or is not a "
            f"{path.suffix.lower()} file."
        ) from None
    if not shapes:
        raise SurveyError(f"{path.name!r} has no shape.")
    names = (
        ("longitude", "latitude")
        if degrees
        else ("easting", "northing")
    )
    tables, owner = [], []
    for number, (parts, _) in enumerate(shapes):
        for part, place in enumerate(parts):
            table = pd.DataFrame(place, columns=names)
            table.insert(0, "part", part)
            table.insert(0, "shape", number + 1)
            tables.append(table)
            owner += [number] * len(table)
    points = pd.concat(tables, ignore_index=True)
    # One row of values for each shape, repeated at its points.
    facts = pd.DataFrame(
        [values for _, values in shapes], index=range(len(shapes))
    )
    facts = facts.drop(columns=[c for c in points if c in facts])
    facts = facts.loc[owner].reset_index(drop=True)
    return pd.concat([points, facts], axis=1)


def check_crs(crs: int | str | None) -> int | None:
    """Return the EPSG code."""
    if crs is None:
        return None
    found = re.fullmatch(
        r"(?:EPSG:)?(\d{4,6})", str(crs).strip(), re.IGNORECASE
    )
    if not found:
        raise ValidationError(
            "`crs` must be an EPSG code, such as 32629 for UTM zone "
            f"29N, got {crs!r}."
        )
    return int(found[1])


def write_prj(path: Path, code: int | None) -> None:
    """Write the coordinate system beside a file, as ArcGIS does."""
    place = path.with_suffix(".prj")
    if code is None:
        # An old one would put the new file at a wrong place.
        place.unlink(missing_ok=True)
        return
    place.write_text(_describe(code), encoding="ascii")


def _describe(code: int) -> str:
    globe = (
        'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID['
        '"WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0]'
        ',UNIT["Degree",0.0174532925199433]]'
    )
    if code == 4326:
        return globe
    side, zone = divmod(code, 100)
    if side in (326, 327) and 1 <= zone <= 60:
        south = side == 327
        numbers = (
            ("False_Easting", 500000.0),
            ("False_Northing", 10000000.0 if south else 0.0),
            ("Central_Meridian", 6.0 * zone - 183),
            ("Scale_Factor", 0.9996),
            ("Latitude_Of_Origin", 0.0),
        )
        text = ",".join(f'PARAMETER["{n}",{v}]' for n, v in numbers)
        return (
            f'PROJCS["WGS_1984_UTM_Zone_{zone}{"NS"[south]}",{globe},'
            f'PROJECTION["Transverse_Mercator"],{text},'
            'UNIT["Meter",1.0]]'
        )
    pyproj = import_optional("pyproj", purpose=f"EPSG code {code}")
    try:
        return pyproj.CRS.from_epsg(code).to_wkt("WKT1_ESRI")
    except pyproj.exceptions.CRSError:
        raise ValidationError(
            f"`crs`: EPSG code {code} does not exist."
        ) from None


def _find_places(data: pd.DataFrame) -> tuple[str, str, bool]:
    for pair in (("easting", "northing"), ("longitude", "latitude")):
        found, _ = find_columns(data, (), pair)
        if len(found) == 2:
            return (*(found[n] for n in pair), pair[0] == "longitude")
    raise SurveyError(
        "The export needs the columns easting and northing, or "
        "longitude and latitude. Columns are: "
        f"{', '.join(map(str, data.columns))}."
    )


def _make_shapes(
    data: pd.DataFrame, x: str, y: str, shape: str, by: str | None
) -> Iterator[Shape]:
    if by is not None and by not in data:
        raise SurveyError(
            f"`by`: column {by!r} not found. Columns are: "
            f"{', '.join(map(str, data.columns))}."
        )
    others = [c for c in data if c not in (x, y, "part")]
    if shape == "points":
        places = data[[x, y]].to_numpy(float)
        rows = data[others].to_dict("records")
        # Without other columns, old versions of pandas give no row.
        rows = rows or [{} for _ in places]
        for place, row in zip(places, rows, strict=True):
            yield [place[None]], row
        return
    if by is None:
        names = ("shape", "line")
        by = next((n for n in names if n in data), None)
    groups = [(None, data)] if by is None else data.groupby(by)
    for name, table in groups:
        same = {} if by is None else {by: name}
        for column in others:
            # A value that changes from point to point has no place.
            if column != by and table[column].nunique(False) == 1:
                same[column] = table[column].iloc[0]
        parts = (
            [t for _, t in table.groupby("part", sort=False)]
            if "part" in table
            else [table]
        )
        rings = [t[[x, y]].to_numpy(float) for t in parts]
        if shape == "polygon":
            rings = [_close(ring) for ring in rings]
        if any(
            len(r) < (4 if shape == "polygon" else 2) for r in rings
        ):
            raise SurveyError(
                f"{'One shape' if name is None else name} has too few "
                "points: a line needs 2, and a polygon needs 3."
            )
        yield rings, same


def _close(ring: Place) -> Place:
    if (ring[0] == ring[-1]).all():
        return ring
    return np.vstack([ring, ring[:1]])


def _turn(ring: Place) -> float:
    """Return twice the area: above zero if counterclockwise."""
    x, y = (ring - ring[0]).T
    return float((x[:-1] * y[1:] - x[1:] * y[:-1]).sum())


def _order(rings: list[Place], clockwise: bool) -> list[Place]:
    """Turn the outside one way, and the holes the other way."""
    out = []
    for i, ring in enumerate(rings):
        right = (_turn(ring) < 0) == (clockwise == (i == 0))
        out.append(ring if right else ring[::-1])
    return out


# Shapefiles


def _write_shapefile(
    path: Path, shapes: list[Shape], code: int
) -> None:
    records = []
    for parts, _ in shapes:
        if code == 1:
            records.append(struct.pack("<i2d", 1, *parts[0][0]))
            continue
        if code == 5:
            parts = _order(parts, clockwise=True)
        points = np.vstack(parts)
        sizes = [len(p) for p in parts]
        starts = np.cumsum([0, *sizes[:-1]])
        records.append(
            struct.pack("<i4d", code, *_box(points))
            + struct.pack("<2i", len(parts), len(points))
            + starts.astype("<i4").tobytes()
            + points.astype("<f8").tobytes()
        )
    every = np.vstack([p for parts, _ in shapes for p in parts])
    body, index, at = [], [], 50
    for i, record in enumerate(records, 1):
        size = len(record) // 2
        body.append(struct.pack(">2i", i, size) + record)
        index.append(struct.pack(">2i", at, size))
        at += size + 4
    for suffix, blocks in ((".shp", body), (".shx", index)):
        data = b"".join(blocks)
        head = struct.pack(
            ">7i", 9994, 0, 0, 0, 0, 0, 50 + len(data) // 2
        )
        head += struct.pack("<2i", 1000, code)
        head += struct.pack("<8d", *_box(every), 0, 0, 0, 0)
        path.with_suffix(suffix).write_bytes(head + data)
    _write_dbf(path.with_suffix(".dbf"), [v for _, v in shapes])
    path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")


def _box(points: Place) -> tuple[float, ...]:
    return (*points.min(axis=0), *points.max(axis=0))


def _write_dbf(path: Path, rows: list[dict[str, Any]]) -> None:
    table = pd.DataFrame(rows)
    if table.empty and not len(table.columns):
        table = pd.DataFrame({"id": range(1, len(rows) + 1)})
    fields, cells, used = [], [], set()
    for name, column in table.items():
        title = _shorten(str(name), used)
        numbers = pd.api.types.is_numeric_dtype(
            column
        ) and not pd.api.types.is_bool_dtype(column)
        if numbers:
            texts = [_number(v).encode() for v in column]
            width = 19
            whole = pd.api.types.is_integer_dtype(column)
            field = (b"N", width, 0 if whole else 9)
            texts = [t.rjust(width) for t in texts]
        else:
            texts = [
                b"" if pd.isna(v) else str(v).encode()[:254]
                for v in column
            ]
            width = max(1, *map(len, texts))
            field = (b"C", width, 0)
            texts = [t.ljust(width) for t in texts]
        fields.append(
            struct.pack("<11sc4xBB14x", title.encode("ascii"), *field)
        )
        cells.append(texts)
    width = 1 + sum(len(texts[0]) for texts in cells)
    head = struct.pack(
        "<4BIHH20x",
        *(3, 100, 1, 1),
        len(rows),
        33 + 32 * len(fields),
        width,
    )
    body = b"".join(
        b" " + b"".join(row) for row in zip(*cells, strict=True)
    )
    path.write_bytes(head + b"".join(fields) + b"\r" + body + b"\x1a")


def _number(value: float) -> str:
    if pd.isna(value):
        return ""
    text = f"{value:.10g}"
    return text if len(text) <= 19 else f"{value:.9e}"


def _shorten(name: str, used: set[str]) -> str:
    """Return a name of 10 plain letters that is not used yet."""
    plain = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "field"
    short, i = plain[:10], 1
    while short.lower() in used:
        i += 1
        short = f"{plain[: 9 - len(str(i))]}_{i}"
    used.add(short.lower())
    return short


def _read_shapefile(path: Path) -> tuple[list[Shape], bool]:
    raw = path.read_bytes()
    if struct.unpack(">i", raw[:4])[0] != 9994:
        raise ValueError("header")
    rows = _read_dbf(path.with_suffix(".dbf"))
    shapes, at, i = [], 100, 0
    while at + 12 <= len(raw):
        size = 2 * struct.unpack(">i", raw[at + 4 : at + 8])[0]
        record = raw[at + 8 : at + 8 + size]
        at += 8 + size
        # The types 11 to 28 also have heights or measures at the end.
        code = struct.unpack("<i", record[:4])[0] % 10
        values = rows[i] if i < len(rows) else {}
        i += 1
        if code == 0:
            continue
        if code == 1:
            place = np.frombuffer(record, "<f8", 2, 4)
            shapes.append(([place[None]], values))
        elif code == 8:
            (n,) = struct.unpack("<i", record[36:40])
            points = np.frombuffer(record, "<f8", 2 * n, 40)
            shapes.append(([points.reshape(-1, 2)], values))
        elif code in (3, 5):
            n_parts, n = struct.unpack("<2i", record[36:44])
            starts = np.frombuffer(record, "<i4", n_parts, 44)
            points = np.frombuffer(
                record, "<f8", 2 * n, 44 + 4 * n_parts
            ).reshape(-1, 2)
            shapes.append((np.split(points, starts[1:]), values))
        else:
            raise ValueError("type")
    place = path.with_suffix(".prj")
    if place.exists():
        text = place.read_text(encoding="utf8", errors="replace")
        return shapes, text.lstrip().upper().startswith("GEOGCS")
    return shapes, False


def _read_dbf(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = path.read_bytes()
    count, start, width = struct.unpack("<IHH", raw[4:12])
    fields, at = [], 32
    while raw[at] != 13:
        name = raw[at : at + 11].split(b"\0")[0].decode("latin1")
        fields.append((name, chr(raw[at + 11]), raw[at + 16]))
        at += 32
    rows = []
    for i in range(count):
        at = start + i * width + 1
        row: dict[str, Any] = {}
        for name, kind, size in fields:
            text = raw[at : at + size].strip(b" \0")
            at += size
            if kind in "NF":
                known = text and not text.startswith(b"*")
                row[name] = float(text) if known else np.nan
            else:
                row[name] = _decode(text)
        rows.append(row)
    return rows


def _decode(text: bytes) -> str:
    try:
        return text.decode("utf8")
    except UnicodeDecodeError:
        return text.decode("cp1252", errors="replace")


# GeoJSON


def _write_geojson(
    path: Path, shapes: list[Shape], shape: str, code: int | None
) -> None:
    features = []
    for parts, values in shapes:
        if shape == "polygon":
            parts = _order(parts, clockwise=False)
        places = [p.tolist() for p in parts]
        coordinates = {
            "points": places[0][0],
            "lines": places[0],
            "polygon": places,
        }[shape]
        kind = _JSON[shape]
        if shape == "lines" and len(places) > 1:
            kind, coordinates = "MultiLineString", places
        features.append(
            {
                "type": "Feature",
                "properties": {
                    str(k): _to_json(v) for k, v in values.items()
                },
                "geometry": {"type": kind, "coordinates": coordinates},
            }
        )
    out: dict[str, Any] = {"type": "FeatureCollection"}
    if code not in (None, 4326):
        # QGIS reads it, though the standard has only WGS 84.
        name = f"urn:ogc:def:crs:EPSG::{code}"
        out["crs"] = {"type": "name", "properties": {"name": name}}
    out["features"] = features
    path.write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False),
        encoding="utf8",
    )


def _to_json(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    known = isinstance(value, (bool, int, float, str))
    return value if known else str(value)


def _read_geojson(path: Path) -> tuple[list[Shape], bool]:
    data = json.loads(path.read_text(encoding="utf8"))
    features = data.get("features", [data])
    shapes: list[Shape] = []
    for feature in features:
        values = feature.get("properties") or {}
        geometry = feature.get("geometry") or {}
        places = geometry.get("coordinates")
        kind = geometry.get("type", "")
        if not places:
            continue
        several = places if kind.startswith("Multi") else [places]
        for one in several:
            parts = one if kind.endswith("Polygon") else [one]
            if kind.endswith("Point"):
                parts = [[one]]
            shapes.append(
                (
                    [
                        np.array([p[:2] for p in part], float)
                        for part in parts
                    ],
                    values,
                )
            )
    name = json.dumps(data.get("crs") or "4326")
    return shapes, bool(re.search(r"\b(4326|CRS84)\b", name))


# Polygons of Geosoft


def _write_ply(path: Path, shapes: list[Shape]) -> None:
    rows = []
    for i, (parts, _) in enumerate(shapes, 1):
        for ring in parts:
            rows.append(f"poly {i}")
            rows += [f"{x:.10g} {y:.10g}" for x, y in ring]
    path.write_text("\n".join([*rows, ""]), encoding="ascii")


def _read_ply(path: Path) -> tuple[list[Shape], bool]:
    text = path.read_text(encoding="cp1252", errors="replace")
    if re.match(r"\s*ply\s", text, re.IGNORECASE):
        raise SurveyError(
            f"{path.name!r} is a 3D model, not a polygon of Geosoft."
        )
    rings: list[list[list[float]]] = []
    for row in text.splitlines():
        cells = row.replace(",", " ").split()
        if not cells or cells[0].startswith("/"):
            continue
        if cells[0].lower().startswith("poly"):
            rings.append([])
            continue
        if not rings:
            rings.append([])
        rings[-1].append([float(c) for c in cells[:2]])
    return [([np.array(r)], {}) for r in rings if r], False
