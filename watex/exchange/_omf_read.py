"""Read the files of the Open Mining Format, version 0.9."""

from __future__ import annotations

import json
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ._omf import _MAGIC
from ._shapes import Mesh, Paths, Points, Shape, Values, Volume

_HEAD = 60
_KINDS = {"<f8", "<i8"}


def read_omf(path: Path) -> tuple[list[Shape], list[str]]:
    """Return the shapes of a file, and what was left out."""
    return _Reader(path).read()


class _Reader:
    def __init__(self, path: Path) -> None:
        self.raw = raw = path.read_bytes()
        self.log: list[str] = []
        if raw[:2] == b"PK":
            raise ValidationError(
                f"{path.name} is an OMF file of the version 2. WATex "
                "reads the version 0.9, which Leapfrog Geo writes: "
                "export it again with this version."
            )
        if raw[:4] != _MAGIC:
            raise ValidationError(f"{path.name} is not an OMF file.")
        start = int.from_bytes(raw[52:_HEAD], "little")
        try:
            self.parts = json.loads(raw[start:])
        except ValueError:
            self.parts = None
        if not isinstance(self.parts, dict):
            raise ValidationError(
                f"{path.name} is cut or damaged. Copy it again."
            )

    def read(self) -> tuple[list[Shape], list[str]]:
        shapes: list[Shape] = []
        for project in self.parts.values():
            if project.get("__class__") != "Project":
                continue
            move = np.array(project.get("origin") or [0, 0, 0], float)
            for key in project["elements"]:
                element = self.parts[key]
                try:
                    shapes += self.read_shape(element, move)
                except (
                    KeyError,
                    IndexError,
                    TypeError,
                    ValueError,
                    zlib.error,
                ) as error:
                    self.log.append(
                        f"{element.get('name')!r} was left out: it "
                        f"can not be read ({error})."
                    )
        return shapes, self.log

    def read_shape(
        self, element: dict[str, Any], move: NDArray
    ) -> Iterator[Shape]:
        name = element.get("name") or "Without a name"
        geometry = self.parts[element["geometry"]]
        kind = geometry["__class__"]
        move = move + geometry["origin"]
        shape: Shape
        if kind == "VolumeGridGeometry":
            shape = self.read_volume(name, geometry, move)
            sizes: dict[str, int] = {
                "cells": int(np.prod([len(s) for s in shape.sizes]))
            }
        elif kind == "SurfaceGridGeometry":
            shape = self.read_grid(name, geometry, move)
            sizes = {"faces": len(shape.triangles) // 2}
        elif kind in (
            "PointSetGeometry",
            "LineSetGeometry",
            "SurfaceGeometry",
        ):
            places = self.array(geometry["vertices"], 3) + move
            if kind == "PointSetGeometry":
                shape, sizes = Points(name, places), {}
            elif kind == "LineSetGeometry":
                links = self.array(geometry["segments"], 2)
                shape = Paths(name, places, links)
                sizes = {"segments": len(links)}
            else:
                links = self.array(geometry["triangles"], 3)
                shape = Mesh(name, places, links)
                sizes = {"faces": len(links)}
            if kind != "PointSetGeometry" and links.size:
                if not 0 <= links.min() <= links.max() < len(places):
                    raise ValueError("a corner is missing")
        else:
            self.log.append(f"{name!r} was left out: {kind}.")
            return
        if not isinstance(shape, Volume):
            sizes["vertices"] = len(shape.places)
        for key in element.get("data", []):
            self.add_values(shape, self.parts[key], sizes)
        yield shape

    def read_volume(
        self, name: str, geometry: dict[str, Any], move: NDArray
    ) -> Volume:
        sizes = tuple(
            np.array(geometry[f"tensor_{a}"], float) for a in "uvw"
        )
        axes = [geometry[f"axis_{a}"] for a in "uvw"]
        return Volume(name, move, sizes, axes=np.array(axes, float))

    def read_grid(
        self, name: str, geometry: dict[str, Any], move: NDArray
    ) -> Mesh:
        """Cut each face of a grid in two triangles."""
        u, v = (
            np.append(0.0, np.cumsum(geometry[f"tensor_{a}"]))
            for a in "uv"
        )
        axes = np.array([geometry["axis_u"], geometry["axis_v"]])
        high = np.zeros(len(u) * len(v))
        if geometry.get("offset_w"):
            high = self.array(geometry["offset_w"])
        local = np.column_stack(
            [np.tile(u, len(v)), np.repeat(v, len(u))]
        )
        up = np.cross(*axes)
        places = local @ axes + high[:, None] * up + move
        node = np.arange(len(places)).reshape(len(v), len(u))
        a, b = node[:-1, :-1].ravel(), node[:-1, 1:].ravel()
        c, d = node[1:, 1:].ravel(), node[1:, :-1].ravel()
        faces = np.stack([a, b, c, a, c, d], axis=1).reshape(-1, 3)
        return Mesh(name, places, faces)

    def array(self, key: str, width: int = 1) -> NDArray:
        """Return the numbers of an array, in rows of ``width``."""
        found = self.parts[key]["array"]
        if isinstance(found, list):
            values = np.array(found)
        else:
            if found["dtype"] not in _KINDS:
                raise ValueError(f"unknown numbers {found['dtype']}")
            start = found["start"]
            part = self.raw[start : start + found["length"]]
            values = np.frombuffer(
                zlib.decompress(part), found["dtype"]
            )
        return values.reshape(-1, width) if width > 1 else values

    def add_values(
        self, shape: Shape, data: dict[str, Any], sizes: dict[str, int]
    ) -> None:
        name, kind = data.get("name") or "value", data["__class__"]
        if kind == "MappedData":
            values = self.read_words(data)
        elif kind == "StringData":
            words = self.parts[data["array"]]["array"]
            values = np.array(words, dtype=object)
        elif kind == "ScalarData":
            values = self.array(data["array"]).astype(float)
        else:
            self.log.append(
                f"{name!r} of {shape.name!r} was left out: {kind}."
            )
            return
        where = data.get("location")
        if len(values) != sizes.get(where):
            self.log.append(
                f"{name!r} of {shape.name!r} was left out: it has "
                f"{len(values)} values for {sizes.get(where)} {where}."
            )
            return
        columns: Values = shape.values
        if isinstance(shape, Volume):
            values = values.reshape([len(s) for s in shape.sizes])
        elif isinstance(shape, Mesh) and where == "faces":
            values = np.repeat(
                values, len(shape.triangles) // len(values)
            )
        elif not isinstance(shape, Points) and where == "vertices":
            columns = shape.spots
        while name in columns:
            name = f"{name} 2"
        columns[name] = values

    def read_words(self, data: dict[str, Any]) -> NDArray:
        """Return the word of each place. An empty one has no word."""
        number = self.array(data["array"]).astype(int)
        for key in data["legends"]:
            values = self.parts[self.parts[key]["values"]]
            if values["__class__"] != "StringArray":
                continue
            words = np.array([*values["array"], ""], dtype=object)
            number = np.where(
                (number >= 0) & (number < len(words) - 1),
                number,
                len(words) - 1,
            )
            return words[number]
        return number.astype(float)
