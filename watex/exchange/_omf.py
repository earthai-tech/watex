"""Write the files of the Open Mining Format, version 0.9.

A file has a head of 60 bytes, then the arrays, compressed, then a
JSON text that says what they are. This is the version that Leapfrog
reads. The format: https://omf.readthedocs.io.
"""

from __future__ import annotations

import json
import struct
import uuid
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from ..api.typing import NDArray
from ..plotting._section import section_colors, section_levels
from ._shapes import LOG, Mesh, Paths, Shape, Volume

_MAGIC = b"\x84\x83\x82\x81"
_VERSION = b"OMF-v0.9.0"
#: The colors of a shape without values.
_COLORS = {
    "ground": (150, 130, 100),
    "pit": (200, 60, 50),
    "ore": (200, 60, 50),
    "top of the rock": (60, 90, 140),
}
_USUAL = (70, 110, 170)
#: Colors of a scale: the format wants this number.
_SCALE = 128


def write_omf(path: Path, shapes: list[Shape], notes: str) -> None:
    """Write the shapes in one project."""
    with path.open("wb") as file:
        _Writer(file).write(path.stem, shapes, notes)


class _Writer:
    def __init__(self, file: BinaryIO) -> None:
        self.file = file
        self.parts: dict[str, dict[str, Any]] = {}
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.dates = {"date_created": now, "date_modified": now}

    def write(
        self, name: str, shapes: list[Shape], notes: str
    ) -> None:
        self.file.write(b"\0" * 60)
        elements = [self.add_shape(shape) for shape in shapes]
        project = self.add(
            "Project",
            name=name,
            description=notes,
            author="",
            revision="",
            units="m",
            elements=elements,
            origin=[0.0, 0.0, 0.0],
        )
        start = self.file.tell()
        self.file.write(json.dumps(self.parts).encode("utf-8"))
        self.file.seek(0)
        self.file.write(_MAGIC + _VERSION.ljust(32, b"\0"))
        self.file.write(uuid.UUID(project).bytes)
        self.file.write(struct.pack("<Q", start))

    def add(self, kind: str, **content: Any) -> str:
        key = str(uuid.uuid4())
        self.parts[key] = {**self.dates, **content, "__class__": kind}
        return key

    def add_array(self, kind: str, values: NDArray) -> str:
        whole = np.issubdtype(values.dtype, np.integer)
        dtype = "<i8" if whole else "<f8"
        start = self.file.tell()
        raw = np.ascontiguousarray(values, dtype=dtype).tobytes()
        length = self.file.write(zlib.compress(raw))
        place = {"start": start, "dtype": dtype, "length": length}
        return self.add(kind, array=place)

    def add_shape(self, shape: Shape) -> str:
        more: dict[str, Any] = {"textures": []}
        zero = [0.0, 0.0, 0.0]
        if isinstance(shape, Volume):
            kind, subtype, where, more = (
                "Volume",
                "volume",
                "cells",
                {},
            )
            content: dict[str, Any] = {
                "origin": shape.origin.tolist(),
            }
            for axis, way in zip("uvw", shape.axes, strict=True):
                content[f"axis_{axis}"] = way.tolist()
            for axis, size in zip("uvw", shape.sizes, strict=True):
                content[f"tensor_{axis}"] = size.tolist()
            geometry = self.add("VolumeGridGeometry", **content)
        else:
            content = {
                "origin": zero,
                "vertices": self.add_array(
                    "Vector3Array", shape.places.astype(float)
                ),
            }
            if isinstance(shape, Mesh):
                kind, subtype, where = "Surface", "surface", "faces"
                content["triangles"] = self.add_array(
                    "Int3Array", shape.triangles
                )
            elif isinstance(shape, Paths):
                kind, subtype, where = "LineSet", "line", "segments"
                more = {}
                content["segments"] = self.add_array(
                    "Int2Array", shape.segments
                )
            else:
                kind, subtype, where = "PointSet", "point", "vertices"
            geometry = self.add(f"{kind}Geometry", **content)
        return self.add(
            f"{kind}Element",
            name=shape.name,
            description="",
            data=self.add_all(shape, where),
            color=list(_find_color(shape.name)),
            subtype=subtype,
            geometry=geometry,
            **more,
        )

    def add_all(self, shape: Shape, where: str) -> list[str]:
        out = self.add_values(shape.values, where)
        if isinstance(shape, Paths):
            out += self.add_values(shape.labels, where)
        if isinstance(shape, (Paths, Mesh)):
            out += self.add_values(shape.spots, "vertices")
        return out

    def add_values(
        self, columns: dict[str, NDArray], where: str
    ) -> list[str]:
        out = []
        for name, values in columns.items():
            if values.dtype.kind in "OU":
                out.append(self.add_words(name, values, where))
                continue
            scale = self.add_scale(name, values)
            out.append(
                self.add(
                    "ScalarData",
                    name=name,
                    description="",
                    array=self.add_array(
                        "ScalarArray", values.ravel()
                    ),
                    location=where,
                    **({"colormap": scale} if scale else {}),
                )
            )
        return out

    def add_words(self, name: str, words: NDArray, where: str) -> str:
        return self.add(
            "StringData",
            name=name,
            description="",
            array=self.add(
                "StringArray", array=[str(w) for w in words]
            ),
            location=where,
        )

    def add_scale(self, name: str, values: NDArray) -> str | None:
        """Keep the colors of the sections of WATex."""
        good = values[np.isfinite(values)]
        log = name in LOG
        if log:
            good = good[good > 0]
        if not good.size or good.min() == good.max():
            return None
        levels = section_levels(good, log=log)
        tint, norm = section_colors(levels)
        # One more color at each end, for the extreme values.
        ends = [
            levels[0] - (levels[1] - levels[0]),
            levels[-1] + (levels[-1] - levels[-2]),
        ]
        shown = tint(norm(np.linspace(*ends, _SCALE)))[:, :3]
        gradient = np.round(255 * shown).astype(int).tolist()
        return self.add(
            "ScalarColormap",
            name=name,
            description="",
            gradient=self.add("ColorArray", array=gradient),
            limits=[float(e) for e in ends],
        )


def _find_color(name: str) -> tuple[int, int, int]:
    for word, color in _COLORS.items():
        if word in name:
            return color
    return _USUAL
