"""Write DXF files of the version R12, which every program reads."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from matplotlib import colors as mcolors

from ..api.typing import NDArray
from ..plotting._section import section_colors, section_levels
from ._shapes import LOG, Mesh, Paths, Points, Shape

#: A mesh of this version numbers its corners with 16 bits.
_MOST = 32000
#: The seven colors with a name, red first, then the gray ones.
_GROUND, _LINE, _PLAIN = 8, 1, 7
#: Letters of a layer name in this version.
_LONG = 31


def write_dxf(path: Path, shapes: list[Shape], notes: str) -> None:
    """Write the surfaces, the lines and the places."""
    layers: dict[str, int] = {}
    body: list[str] = []
    places = np.vstack([s.places for s in shapes])
    size = max(float(np.ptp(places, axis=0).max()) / 100, 0.1)
    scales = _find_scales(shapes)
    for shape in shapes:
        if isinstance(shape, Mesh):
            for name, color, part in _paint(shape, scales):
                layer = _add_layer(layers, name, color)
                body += _write_mesh(layer, part)
        elif isinstance(shape, Paths):
            layer = _add_layer(layers, shape.name, _LINE)
            for line in _chain(shape):
                body += _write_line(layer, line)
        else:
            layer = _add_layer(layers, shape.name, _PLAIN)
            body += _write_points(layer, shape, size)
    low, high = places.min(axis=0), places.max(axis=0)
    head = [
        *("999", _plain(notes)),
        *("0", "SECTION", "2", "HEADER"),
        *("9", "$ACADVER", "1", "AC1009"),
        *("9", "$EXTMIN", *_place(low)),
        *("9", "$EXTMAX", *_place(high)),
        *("0", "ENDSEC", "0", "SECTION", "2", "TABLES"),
        *("0", "TABLE", "2", "LAYER", "70", str(len(layers))),
    ]
    for name, color in layers.items():
        head += ["0", "LAYER", "2", name, "70", "0"]
        head += ["62", str(color), "6", "CONTINUOUS"]
    head += ["0", "ENDTAB", "0", "ENDSEC"]
    head += ["0", "SECTION", "2", "ENTITIES"]
    text = "\n".join([*head, *body, "0", "ENDSEC", "0", "EOF", ""])
    path.write_text(text, encoding="ascii", newline="\r\n")


def _plain(text: str) -> str:
    """Return the text without accents, on one line."""
    flat = unicodedata.normalize("NFKD", text)
    flat = flat.encode("ascii", "ignore").decode()
    return " ".join(flat.split())


def _add_layer(layers: dict[str, int], name: str, color: int) -> str:
    """Name a layer with the letters that this version accepts."""
    name = re.sub(r"[^A-Z0-9$_-]+", "_", _plain(name).upper())
    name = base = name.strip("_")[:_LONG] or "SHAPE"
    count = 1
    while name in layers:
        count += 1
        end = f"_{count}"
        name = base[: _LONG - len(end)] + end
    layers[name] = color
    return name


def _place(place: NDArray) -> list[str]:
    x, y, z = place
    return ["10", f"{x:.4f}", "20", f"{y:.4f}", "30", f"{z:.4f}"]


# The colors of a section, as one layer for each class.


def _find_scales(shapes: list[Shape]) -> dict[str, NDArray]:
    """Return the same limits for all the sections."""
    every: dict[str, list[NDArray]] = {}
    for shape in shapes:
        if isinstance(shape, Mesh) and shape.painted:
            for name, values in shape.values.items():
                every.setdefault(name, []).append(values)
    return {
        name: section_levels(np.concatenate(v), log=name in LOG)
        for name, v in every.items()
    }


def _paint(
    shape: Mesh, scales: dict[str, NDArray]
) -> Iterator[tuple[str, int, Mesh]]:
    if not shape.painted:
        yield shape.name, _find_color(shape.name), shape
        return
    # Two values at the same place would hide each other.
    name = next(reversed(shape.values))
    levels, values = scales[name], shape.values[name]
    tint, _ = section_colors(levels)
    classes = np.searchsorted(levels, values, side="right")
    for i in np.unique(classes):
        low = f"{levels[i - 1]:.3g}" if i else "0"
        high = f"{levels[i]:.3g}" if i < len(levels) else "UP"
        end = f"_{i + 1:02d}_{low}-{high}".replace(".", "P")
        part = Mesh("", shape.places, shape.triangles[classes == i])
        color = _nearest(tint(int(i)))
        yield shape.name[: _LONG - len(end)] + end, color, part


def _find_color(name: str) -> int:
    return _GROUND if name.endswith("ground") else _LINE


def _nearest(color: tuple[float, ...]) -> int:
    """Return the number of the closest color of a DXF file."""
    wanted = np.array(mcolors.to_rgb(color))
    return 10 + int(((_palette() - wanted) ** 2).sum(axis=1).argmin())


def _palette() -> NDArray:
    """Return the colors 10 to 249: 24 hues, 5 lights, 2 strengths."""
    hue = np.repeat(np.arange(24) / 24, 10)
    light = np.tile(np.repeat([1, 0.65, 0.5, 0.3, 0.15], 2), 24)
    strong = np.tile([1.0, 0.5], 120)
    return mcolors.hsv_to_rgb(np.column_stack([hue, strong, light]))


# The entities.


def _write_mesh(layer: str, mesh: Mesh) -> Iterator[str]:
    """Write a polyface, in several parts if it is large."""
    step = _MOST // 3
    for start in range(0, len(mesh.triangles), step):
        some = mesh.triangles[start : start + step]
        used, faces = np.unique(some, return_inverse=True)
        faces = faces.reshape(-1, 3) + 1
        yield from ("0", "POLYLINE", "8", layer, "66", "1")
        yield from _place(np.zeros(3))
        yield from ("70", "64", "71", str(len(used)))
        yield from ("72", str(len(faces)))
        for place in mesh.places[used]:
            yield from ("0", "VERTEX", "8", layer, *_place(place))
            yield from ("70", "192")
        for a, b, c in faces:
            yield from ("0", "VERTEX", "8", layer)
            yield from _place(np.zeros(3))
            yield from ("70", "128", "71", str(a), "72", str(b))
            yield from ("73", str(c))
        yield from ("0", "SEQEND", "8", layer)


def _chain(shape: Paths) -> Iterator[NDArray]:
    """Join the pieces that touch, in their order."""
    line: list[NDArray] = []
    for a, b in shape.segments:
        start, end = shape.places[a], shape.places[b]
        if line and np.allclose(line[-1], start, atol=1e-3, rtol=0):
            line.append(end)
            continue
        if line:
            yield np.array(line)
        line = [start, end]
    if line:
        yield np.array(line)


def _write_line(layer: str, line: NDArray) -> Iterator[str]:
    yield from ("0", "POLYLINE", "8", layer, "66", "1")
    yield from _place(np.zeros(3))
    yield from ("70", "8")
    for place in line:
        yield from ("0", "VERTEX", "8", layer, *_place(place))
        yield from ("70", "32")
    yield from ("0", "SEQEND", "8", layer)


def _write_points(
    layer: str, shape: Points, size: float
) -> Iterator[str]:
    words = next(
        (v for v in shape.values.values() if v.dtype.kind in "OU"),
        None,
    )
    for i, place in enumerate(shape.places):
        yield from ("0", "POINT", "8", layer, *_place(place))
        if words is not None and _plain(words[i]):
            yield from ("0", "TEXT", "8", layer, *_place(place))
            yield from ("40", f"{size:.3f}", "1", _plain(words[i]))
