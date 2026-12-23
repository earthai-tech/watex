"""Read the files of Geosoft Oasis montaj, and write what it opens.

The layout of the database was worked out from files of Oasis montaj
7, so another one is refused rather than read wrongly.
"""

from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.typing import PathLike
from ..exceptions import SurveyError

# Types of the channels. A negative one is a text of that length.
_TYPES = {
    0: "i1",
    1: "<u2",
    2: "<i2",
    3: "<i4",
    4: "<f4",
    5: "<f8",
    6: "u1",
    7: "<u4",
    8: "<i8",
    9: "<u8",
}
_EMPTY = {
    "i1": -127,
    "u1": 255,
    "<i2": -32767,
    "<u2": 65535,
    "<i4": -2147483647,
    "<u4": 4294967295,
    "<i8": -(2**63) + 1,
    "<u8": 2**64 - 1,
}
_PLAIN, _PACKED = 200, 202
_PACK = b"\x0f\x0e\xff\xfe\x12\x34\x56\x78"
_BLOCK = b"\xcc\xcc\x00\xff"
_TABLE, _ENTRY, _SYMBOL = 280, 6, 128
_USED = 0x80000000
_ADVICE = "Export it from Oasis montaj as Geosoft XYZ, and open that."


def read_geosoft(path: PathLike) -> pd.DataFrame:
    """Read a database or an XYZ file of Geosoft Oasis montaj.

    Parameters
    ----------
    path : str or path-like
        A database (``.gdb``) or its text export (``.xyz``).

    Returns
    -------
    DataFrame
        One column for each channel, with the names of the file. With
        several lines, a column ``line`` comes first, and it holds
        numbers if all the lines have one: ``L100`` gives 100. Empty
        values are ``nan``. ``frame.attrs["log"]`` tells what was
        read.

    See Also
    --------
    read_gradient : Opens these files too, for a map of lines.
    read_grid : Grids of Geosoft (``.grd``).
    export_map : Write an XYZ file for Oasis montaj.

    Notes
    -----
    Geosoft does not publish the format of its database. WATex reads
    the databases of Oasis montaj 7, and tells you when a file has
    another layout. In that case, export it as Geosoft XYZ. A folder
    that ends with ``.gdb`` is a geodatabase of ArcGIS, which is
    something else.

    Examples
    --------
    >>> import watex as wx
    >>> table = wx.read_geosoft("quarry.gdb")  # doctest: +SKIP
    """
    path = Path(path)
    frame = load(path)
    if frame is None:
        raise SurveyError(
            f"{path.name!r} is not a database (.gdb) or an XYZ file "
            "(.xyz) of Geosoft."
        )
    return frame


def load(path: Path) -> pd.DataFrame | None:
    """Return the table, or None if the file is something else."""
    suffix = path.suffix.lower()
    if suffix == ".gdb":
        if path.is_dir():
            raise SurveyError(
                f"{path.name!r} is a geodatabase of ArcGIS, not a "
                "database of Geosoft. Export its layer as a "
                "shapefile, and use read_shapes."
            )
        return _read_database(path)
    return _read_xyz(path) if suffix == ".xyz" else None


def _read_database(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    if raw[:4] != b"!CBD":
        raise SurveyError(
            f"{path.name!r} is not a database of Geosoft."
        )
    try:
        lines, notes = _read_lines(raw)
    except SurveyError:
        raise
    except (struct.error, IndexError, ValueError, zlib.error):
        raise SurveyError(
            f"The layout of {path.name!r} is not known to WATex. "
            f"{_ADVICE}"
        ) from None
    if not lines:
        raise SurveyError(f"{path.name!r} has no data. {_ADVICE}")
    return _join(lines, ["This is a database of Geosoft.", *notes])


def _read_lines(
    raw: bytes,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Read every channel of every line.

    The header gives the number of blobs, lines, channels and users,
    in the order of their names. The blocks of data are listed line
    after line, with one place for each possible channel.
    """
    head = struct.unpack("<28i", raw[:112])
    n_blobs, n_lines, n_channels, n_users = head[21:25]
    page, end, first = head[25:28]
    names = end - _SYMBOL * (n_blobs + n_lines + n_channels + n_users)
    if (
        head[6] != n_channels
        or head[9] != n_lines
        or not 0 < n_lines * n_channels <= len(raw)
        or names < _TABLE + _ENTRY * n_lines * n_channels
        or not end <= page * first <= len(raw)
    ):
        raise ValueError("header")

    def name(number: int) -> str:
        at = names + _SYMBOL * number
        text = raw[at : at + 64].split(b"\0")[0]
        try:
            return text.decode("utf8")
        except UnicodeDecodeError:
            return text.decode("cp1252", errors="replace")

    lines, notes = {}, []
    for i in range(n_lines):
        columns = {}
        for j in range(n_channels):
            at = _TABLE + _ENTRY * (i * n_channels + j)
            (place,) = struct.unpack("<I", raw[at : at + 4])
            if not place & _USED:
                continue
            place = (first + (place & 0x3FFFFFFF)) * page
            number = i * n_channels + j
            values = _read_block(raw, place, number)
            title = name(n_blobs + n_lines + j)
            if not title:
                raise ValueError("channel")
            if len(values):
                columns[title] = pd.Series(values)
        if columns:
            sizes = {len(c) for c in columns.values()}
            title = name(n_blobs + i)
            if len(sizes) > 1:
                notes.append(
                    f"The channels of line {title!r} do not have the "
                    "same length: the ends were left empty."
                )
            lines[title] = pd.DataFrame(columns)
    return lines, notes


def _read_block(raw: bytes, at: int, number: int) -> np.ndarray:
    head = raw[at : at + 24]
    if head[:4] != _BLOCK:
        raise ValueError("block")
    given, _, packing = struct.unpack("<3I", head[12:24])
    if given != number or packing not in (_PLAIN, _PACKED):
        raise ValueError("block")
    # A packed block has 8 bytes more before the number of values.
    start = at + (48 if packing == _PLAIN else 56)
    count, kind = struct.unpack("<2i", raw[start - 8 : start])
    if kind < 0:
        dtype = np.dtype(f"S{-kind}")
    elif kind in _TYPES:
        dtype = np.dtype(_TYPES[kind])
    else:
        raise ValueError("type")
    size = count * dtype.itemsize
    data = (
        raw[start : start + size]
        if packing == _PLAIN
        else _unpack(raw, start, size)
    )
    if count < 0 or len(data) != size:
        raise ValueError("size")
    values = np.frombuffer(data, dtype)
    if kind < 0:
        return np.array(
            [v.decode("cp1252", errors="replace") for v in values],
            dtype=object,
        )
    return to_float(values)


def to_float(values: np.ndarray) -> np.ndarray:
    """Return floats, with nan for the empty values of Geosoft."""
    out = values.astype(float)
    if values.dtype.kind == "f":
        out[out <= -9.9e31] = np.nan
    else:
        empty = _EMPTY[values.dtype.str.lstrip("|")]
        out[values == empty] = np.nan
    return out


def _unpack(raw: bytes, at: int, size: int) -> bytes:
    """Read packed values: LZRW1 (kind 1) or zlib (kind 2)."""
    if raw[at : at + 8] != _PACK:
        raise ValueError("packing")
    kind, _, full, packed = struct.unpack("<4i", raw[at + 8 : at + 24])
    data = raw[at + 24 : at + 24 + packed]
    if full != size:
        raise ValueError("size")
    if kind == 2:
        return zlib.decompress(data)
    if kind != 1:
        raise ValueError("packing")
    # The first four bytes only say that the block is packed.
    out, i = bytearray(), 4
    while len(out) < size:
        flags = data[i] | data[i + 1] << 8
        i += 2
        for _ in range(16):
            if len(out) >= size:
                break
            if flags & 1:
                back = (data[i] & 0xF0) << 4 | data[i + 1]
                if not 0 < back <= len(out):
                    raise ValueError("packing")
                for _ in range((data[i] & 15) + 1):
                    out.append(out[-back])
                i += 2
            else:
                out.append(data[i])
                i += 1
            flags >>= 1
    return bytes(out)


_LINE = re.compile(
    r"(?:line|tie|base|test|trend|special|random|[lt])\s*(-?\S+)",
    re.IGNORECASE,
)


def _read_xyz(path: Path) -> pd.DataFrame:
    """Read lines of numbers under a title such as ``Line 100``."""
    text = path.read_bytes().decode("cp1252", errors="replace")
    comments: list[list[str]] = []
    lines: dict[str, list[list[str]]] = {}
    name = ""
    for row in text.splitlines():
        row = row.strip()
        if not row or row.startswith("//"):
            continue
        if row.startswith("/"):
            comments.append(_split(row.lstrip("/ ")))
            continue
        found = _LINE.fullmatch(row)
        if found:
            name = found[1]
            continue
        lines.setdefault(name, []).append(_split(row))
    if not lines:
        raise SurveyError(f"{path.name!r} has no data rows.")
    widths = {len(row) for rows in lines.values() for row in rows}
    if len(widths) > 1:
        raise SurveyError(
            f"The rows of {path.name!r} do not have the same number "
            "of values. An empty value is written *."
        )
    (width,) = widths
    names = next(
        (c for c in reversed(comments) if len(c) == width), None
    )
    log = ["This is an XYZ file of Geosoft."]
    if names is None:
        names = ["easting", "northing"][:width]
        names += [f"value_{i}" for i in range(1, width - 1)]
        log.append(
            "The columns have no names: the first two were read as "
            "easting and northing."
        )
    return _join(
        {
            key: pd.DataFrame(rows, columns=names).apply(_to_numbers)
            for key, rows in lines.items()
        },
        log,
    )


def _split(row: str) -> list[str]:
    if "," in row:
        return [c.strip() for c in row.split(",")]
    return row.split()


def _to_numbers(column: pd.Series) -> pd.Series:
    column = column.mask(column.isin(["*", ""]))
    try:
        return column.astype(float)
    except ValueError:
        return column


def _join(
    lines: dict[str, pd.DataFrame], log: list[str]
) -> pd.DataFrame:
    """Put the lines under each other, with their names."""
    names = [re.sub(r"^[LlTt](?=-?\d)", "", n) for n in lines]
    try:
        numbers: list = [float(n) for n in names]
    except ValueError:
        numbers = list(lines)
    if len(lines) > 1:
        for number, (name, table) in zip(
            numbers, lines.items(), strict=True
        ):
            old = [c for c in table if str(c).lower() == "line"]
            lines[name] = table.drop(columns=old)
            lines[name].insert(0, "line", number)
        log.append(f"{len(lines)} lines were read.")
    out = pd.concat(lines.values(), ignore_index=True)
    out.attrs["log"] = log
    return out


def write_xyz(frame: pd.DataFrame, path: Path) -> None:
    """Write a table as Geosoft XYZ, with a title for each line."""
    rows = [f"/ {' '.join(_plain(c) for c in frame if c != 'line')}"]
    groups = (
        frame.groupby("line", sort=False)
        if "line" in frame
        else [(None, frame)]
    )
    for name, table in groups:
        if name is not None:
            name = f"{name:g}" if _is_number(name) else _plain(name)
            rows.append(f"Line {name}")
        for values in table.drop(
            columns="line", errors="ignore"
        ).to_numpy(object):
            rows.append(" ".join(map(_write, values)))
    path.write_text("\n".join([*rows, ""]), encoding="cp1252")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, np.number))


def _plain(text: object) -> str:
    """Return a word: a space would start a new column."""
    return re.sub(r"[\s,]+", "_", str(text).strip()) or "*"


def _write(value: object) -> str:
    if pd.isna(value):
        return "*"
    return f"{value:.10g}" if _is_number(value) else _plain(value)
