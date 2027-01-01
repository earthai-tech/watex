"""Read the drawings of AutoCAD and other programs, as DXF text."""

from __future__ import annotations

import codecs
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ._shapes import Mesh, Paths, Points, Shape

#: The angle of one piece of an arc (degrees).
_TURN = 5.0
#: Blocks inside blocks, before the reader stops.
_DEEPEST = 12
#: Lengths of AutoCAD that are not metres.
_UNITS = {
    1: "inches",
    2: "feet",
    3: "miles",
    4: "millimetres",
    5: "centimetres",
    7: "kilometres",
}
_PAPER = 67
_SIZES = (41, 42, 43)


class Item(NamedTuple):
    """An entity: its kind, its codes and the parts that follow it."""

    kind: str
    codes: list[tuple[int, str]]
    parts: list[Item]

    def get(self, code: int, usual: Any = 0.0) -> Any:
        """Return the first value of a code."""
        for number, text in self.codes:
            if number == code:
                return type(usual)(text)
        return usual

    def every(self, code: int) -> list[float]:
        return [float(v) for c, v in self.codes if c == code]

    def place(self, code: int = 10) -> NDArray:
        return np.array([self.get(code + 10 * i) for i in range(3)])


@dataclass
class _Layer:
    points: list[NDArray] = field(default_factory=list)
    words: list[str] = field(default_factory=list)
    lines: list[NDArray] = field(default_factory=list)
    faces: list[NDArray] = field(default_factory=list)


def read_dxf(path: Path) -> tuple[list[Shape], list[str]]:
    """Return the shapes of each layer, and what was left out."""
    return _Reader(path).read()


class _Reader:
    def __init__(self, path: Path) -> None:
        self.layers: dict[str, _Layer] = defaultdict(_Layer)
        self.lost: Counter[str] = Counter()
        self.log: list[str] = []
        self.blocks: dict[str, tuple[NDArray, list[Item]]] = {}
        self.pairs = _find_pairs(path)
        if not any(p == (0, "SECTION") for p in self.pairs[:200]):
            raise ValidationError(f"{path.name} is not a DXF file.")

    def read(self) -> tuple[list[Shape], list[str]]:
        for name, pairs in _sections(self.pairs):
            if name == "HEADER":
                self.read_units(pairs)
            elif name == "BLOCKS":
                self.read_blocks(_join(pairs))
            elif name == "ENTITIES":
                still = np.eye(4)
                for item in _join(pairs):
                    # The sheets to print are not the site.
                    if not item.get(_PAPER, 0):
                        self.add(item, still, None, 0)
        for kind, count in self.lost.most_common():
            self.log.append(f"{count} {kind} left out.")
        return [*self.shapes()], self.log

    def read_units(self, pairs: list[tuple[int, str]]) -> None:
        for (_, name), (_, value) in zip(
            pairs, pairs[1:], strict=False
        ):
            if name == "$INSUNITS" and _whole(value) in _UNITS:
                self.log.append(
                    f"The file says {_UNITS[_whole(value)]}. Many "
                    "drawings in metres say so by mistake: look at "
                    "the coordinates. They are not changed."
                )

    def read_blocks(self, items: list[Item]) -> None:
        name, base, inside = "", np.zeros(3), []
        for item in items:
            if item.kind == "BLOCK":
                name, base, inside = item.get(2, ""), item.place(), []
            elif item.kind == "ENDBLK":
                self.blocks[name] = (base, inside)
            else:
                inside.append(item)

    def shapes(self) -> Iterator[Shape]:
        for name, layer in self.layers.items():
            if layer.points:
                values = {}
                if any(layer.words):
                    words = np.array(layer.words, dtype=object)
                    values = {"text": words}
                yield Points(name, np.array(layer.points), values)
            if layer.lines:
                yield _join_lines(name, layer.lines)
            if layer.faces:
                every = np.concatenate(layer.faces)
                places, rows = np.unique(
                    every.reshape(-1, 3), axis=0, return_inverse=True
                )
                faces = rows.reshape(-1, 3)
                # A face with four corners can have two at one place.
                flat = (faces == np.roll(faces, 1, axis=1)).any(1)
                yield Mesh(name, places, faces[~flat])

    def add(
        self,
        item: Item,
        move: NDArray,
        layer: str | None,
        depth: int,
    ) -> None:
        """Put an entity in its layer, at its true place."""
        name = item.get(8, "0")
        if name == "0" and layer is not None:
            # In a block, this layer is that of the block itself.
            name = layer
        try:
            self.draw(item, move, name, depth)
        except (ValueError, IndexError):
            self.lost[f"damaged {item.kind}"] += 1

    def draw(
        self, item: Item, move: NDArray, name: str, depth: int
    ) -> None:
        kind = item.kind
        if kind == "INSERT":
            self.insert(item, move, name, depth)
            return
        if kind in ("POINT", "TEXT", "MTEXT"):
            place, words = item.place(), ""
            if kind != "POINT":
                words = "".join(
                    v for c, v in item.codes if c in (3, 1)
                )
                words = _clean(words)
                if not words:
                    return
            if kind == "TEXT":
                place = place @ _turn(item)
            layer = self.layers[name]
            layer.points.append(_put(place, move)[0])
            layer.words.append(words)
        elif kind in _FACES:
            faces = _FACES[kind](item)
            if len(faces):
                put = _put(faces.reshape(-1, 3), move)
                self.layers[name].faces.append(put.reshape(-1, 3, 3))
        elif kind in _LINES:
            line = _LINES[kind](item)
            if line.dtype == object or len(line) < 2:
                raise ValueError
            self.layers[name].lines.append(_put(line, move))
        elif kind == "POLYLINE":
            self.add_polyline(item, move, name)
        else:
            self.lost[kind] += 1

    def add_polyline(
        self, item: Item, move: NDArray, name: str
    ) -> None:
        flag = item.get(70, 0)
        if flag & 64:
            faces = _read_polyface(item)
        elif flag & 16:
            faces = _read_net(item, flag)
        else:
            line = _read_polyline(item, flag)
            if len(line) < 2:
                raise ValueError
            self.layers[name].lines.append(_put(line, move))
            return
        put = _put(faces.reshape(-1, 3), move)
        self.layers[name].faces.append(put.reshape(-1, 3, 3))

    def insert(
        self, item: Item, move: NDArray, name: str, depth: int
    ) -> None:
        """Draw a block: a symbol, or a part of the drawing."""
        base, inside = self.blocks.get(item.get(2, ""), (None, []))
        if base is None or depth > _DEEPEST:
            self.lost["INSERT without its block"] += 1
            return
        size = np.diag([*(item.get(c, 1.0) for c in _SIZES), 1.0])
        angle = np.radians(item.get(50))
        turn = np.eye(4)
        turn[:2, :2] = [
            [np.cos(angle), np.sin(angle)],
            [-np.sin(angle), np.cos(angle)],
        ]
        start, end, way = np.eye(4), np.eye(4), np.eye(4)
        start[3, :3], end[3, :3] = -base, item.place()
        way[:3, :3] = _turn(item)
        whole = start @ size @ turn @ end @ way @ move
        columns, rows = item.get(70, 1), item.get(71, 1)
        for i in range(max(columns, 1)):
            for j in range(max(rows, 1)):
                step = np.eye(4)
                step[3, :2] = i * item.get(44), j * item.get(45)
                step = step if not (i or j) else turn.T @ step @ turn
                there = start @ size @ turn @ step @ end @ way @ move
                for part in inside:
                    place = whole if not (i or j) else there
                    self.add(part, place, name, depth + 1)
        for part in item.parts:
            if part.kind == "ATTRIB" and part.get(1, "").strip():
                layer = self.layers[name]
                place = part.place() @ _turn(part)
                layer.points.append(_put(place, move)[0])
                layer.words.append(_clean(part.get(1, "")))


# The text of the file.


def _find_pairs(path: Path) -> list[tuple[int, str]]:
    """Return the codes and their values."""
    raw = path.read_bytes()
    if raw.startswith(b"AutoCAD Binary DXF"):
        raise ValidationError(
            f"{path.name} is a binary DXF file. In AutoCAD, save it "
            "again as an ASCII DXF."
        )
    if re.match(rb"AC10\d\d", raw[:6]):
        raise ValidationError(
            f"{path.name} is a DWG file. In AutoCAD, use Save As and "
            "choose DXF."
        )
    lines = raw.decode(_find_code(raw), errors="replace")
    rows = lines.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out = []
    for code, value in zip(rows[::2], rows[1::2], strict=False):
        number = _whole(code)
        if number is None:
            raise ValidationError(
                f"{path.name} is damaged near the line "
                f"{2 * len(out) + 1}: {code.strip()[:30]!r} is not a "
                "code of a DXF file."
            )
        if number != 999:
            out.append((number, value.strip()))
    return out


def _find_code(raw: bytes) -> str:
    """Return the letters of the file. New versions have only one."""
    version = re.search(rb"\$ACADVER\s+1\s+AC(\d+)", raw[:20000])
    if version and int(version[1]) >= 1021:
        return "utf-8"
    page = re.search(rb"\$DWGCODEPAGE\s+3\s+(\S+)", raw[:20000])
    name = page[1].decode("ascii", "ignore") if page else "ANSI_1252"
    number = re.sub(r"\D", "", name) or "1252"
    try:
        return codecs.lookup(f"cp{number}").name
    except LookupError:
        return "cp1252"


def _whole(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _sections(
    pairs: list[tuple[int, str]],
) -> Iterator[tuple[str, list[tuple[int, str]]]]:
    starts = [i for i, p in enumerate(pairs) if p == (0, "SECTION")]
    ends = [*starts[1:], len(pairs)]
    for start, end in zip(starts, ends, strict=True):
        if start + 1 < len(pairs):
            yield pairs[start + 1][1], pairs[start + 2 : end]


def _join(pairs: list[tuple[int, str]]) -> list[Item]:
    """Cut the text in entities, each with the parts it owns."""
    out: list[Item] = []
    owner: Item | None = None
    for code, value in pairs:
        if code != 0:
            if out:
                last = owner.parts if owner and owner.parts else out
                last[-1].codes.append((code, value))
            continue
        item = Item(value, [], [])
        if value in ("VERTEX", "ATTRIB") and owner is not None:
            owner.parts.append(item)
        elif value in ("SEQEND", "ENDSEC", "EOF"):
            # Its codes go to an entity that nobody reads.
            owner = None
            out.append(Item("SEQEND", [], []))
        else:
            out.append(item)
            whole = value in ("POLYLINE", "INSERT")
            owner = item if whole else None
    return [item for item in out if item.kind != "SEQEND"]


def _clean(text: str) -> str:
    """Take away the codes of the look of a text."""
    text = re.sub(r"\\U\+([0-9A-Fa-f]{4})", _letter, text)
    text = re.sub(r"\\[ACFHQTWfp][^;\\{}]*;", "", text)
    text = re.sub(r"\\[LlOoKk]", "", text).replace(r"\P", " ")
    for code, letter in (("%%d", "°"), ("%%c", "Ø"), ("%%p", "±")):
        text = re.sub(code, letter, text, flags=re.IGNORECASE)
    return " ".join(re.sub(r"[{}]|%%[uoUO]", "", text).split())


def _letter(found: re.Match[str]) -> str:
    return chr(int(found[1], 16))


# The places.


def _put(places: NDArray, move: NDArray) -> NDArray:
    places = np.atleast_2d(places)
    if not np.isfinite(places).all():
        raise ValueError
    return places @ move[:3, :3] + move[3, :3]


def _turn(item: Item) -> NDArray:
    """Return the axes of a flat entity, as AutoCAD chooses them."""
    up = np.array([item.get(210), item.get(220), item.get(230, 1.0)])
    size = np.linalg.norm(up)
    if not size or np.allclose(up / size, [0, 0, 1]):
        return np.eye(3)
    up = up / size
    near = max(abs(up[0]), abs(up[1])) < 1 / 64
    first = np.cross([0, 1, 0] if near else [0, 0, 1], up)
    first = first / np.linalg.norm(first)
    return np.array([first, np.cross(up, first), up])


def _bend(start: NDArray, end: NDArray, bulge: float) -> NDArray:
    """Return the places between the two ends of an arc."""
    angle = 4 * np.arctan(bulge)
    count = int(np.ceil(abs(np.degrees(angle)) / _TURN))
    if count < 2:
        return np.empty((0, 3))
    way = (end - start)[:2]
    side = np.array([-way[1], way[0]]) * (1 - bulge**2) / (4 * bulge)
    middle = (start + end)[:2] / 2 + side
    from_middle = start[:2] - middle
    turns = angle * np.arange(1, count) / count
    c, s = np.cos(turns), np.sin(turns)
    x, y = from_middle
    return np.column_stack(
        [
            middle[0] + c * x - s * y,
            middle[1] + s * x + c * y,
            np.full(len(turns), start[2]),
        ]
    )


def _follow(
    places: NDArray, bulges: list[float], closed: bool
) -> NDArray:
    """Return a line, with its arcs and its last side."""
    if closed and len(places) > 1:
        places = np.vstack([places, places[:1]])
    out = [places[:1]]
    for i in range(len(places) - 1):
        if bulges[i]:
            part = _bend(places[i], places[i + 1], bulges[i])
            out.append(part)
        out.append(places[i + 1 : i + 2])
    return np.concatenate(out)


def _read_line(item: Item) -> NDArray:
    return np.array([item.place(10), item.place(11)])


def _read_light(item: Item) -> NDArray:
    """Read a flat line. Each corner starts with its first code."""
    corners: list[list[float]] = []
    for code, value in item.codes:
        if code == 10:
            corners.append([float(value), 0.0, 0.0])
        elif code == 20 and corners:
            corners[-1][1] = float(value)
        elif code == 42 and corners:
            corners[-1][2] = float(value)
    if not corners:
        raise ValueError
    table = np.array(corners)
    high = np.full(len(table), item.get(38))
    places = np.column_stack([table[:, :2], high])
    line = _follow(
        places, table[:, 2].tolist(), bool(item.get(70, 0) & 1)
    )
    return line @ _turn(item)


def _read_polyline(item: Item, flag: int) -> NDArray:
    # The corners of a smooth line are beside it, not on it.
    parts = [p for p in item.parts if not p.get(70, 0) & 16]
    places = np.array([p.place() for p in parts]).reshape(-1, 3)
    bulges = [p.get(42) for p in parts]
    if not len(places):
        raise ValueError
    flat = not flag & 8
    if flat and not places[:, 2].any():
        places[:, 2] = item.get(30)
    line = _follow(places, bulges, bool(flag & 1))
    return line @ _turn(item) if flat else line


def _read_arc(item: Item) -> NDArray:
    start, end = item.get(50), item.get(51, 360.0)
    if item.kind == "CIRCLE":
        start, end = 0.0, 360.0
    while end <= start:
        end += 360
    count = int(np.ceil((end - start) / _TURN)) + 1
    turns = np.radians(np.linspace(start, end, count))
    ring = np.column_stack(
        [np.cos(turns), np.sin(turns), np.zeros(count)]
    )
    return (item.place() + item.get(40) * ring) @ _turn(item)


def _read_ellipse(item: Item) -> NDArray:
    start, end = item.get(41), item.get(42, 2 * np.pi)
    while end <= start:
        end += 2 * np.pi
    count = int(np.ceil(np.degrees(end - start) / _TURN)) + 1
    turns = np.linspace(start, end, count)[:, None]
    long = item.place(11)
    short = item.get(40, 1.0) * np.cross(_turn(item)[2], long)
    return item.place() + np.cos(turns) * long + np.sin(turns) * short


def _read_spline(item: Item) -> NDArray:
    """Return places of a smooth line (de Boor)."""

    def table(code: int) -> NDArray:
        every = [item.every(code + 10 * i) for i in range(3)]
        return np.array(every).T

    near = table(10)
    if not len(near):
        # Some programs give only the places it goes through.
        return table(11)
    degree = item.get(71, 3)
    knots = np.array(item.every(40))
    weight = np.array(item.every(41) or [1.0] * len(near))
    if len(knots) != len(near) + degree + 1:
        raise ValueError
    from scipy.interpolate import BSpline

    spline = BSpline(
        knots,
        np.column_stack([near * weight[:, None], weight]),
        degree,
    )
    steps = np.unique(knots[degree : len(near) + 1])
    at = np.concatenate(
        [
            np.linspace(a, b, 25)[:-1]
            for a, b in zip(steps, steps[1:], strict=False)
        ]
        + [steps[-1:]]
    )
    found = spline(at)
    return found[:, :3] / found[:, 3:]


def _split(corners: NDArray) -> NDArray:
    """Cut faces with four corners in two triangles."""
    return np.concatenate([corners[:, :3], corners[:, [0, 2, 3]]])


def _read_face(item: Item) -> NDArray:
    corners = [item.place(10 + i) for i in range(4)]
    if not any(c == 13 for c, _ in item.codes):
        corners[3] = corners[2]
    return _split(np.array([corners]))


def _read_solid(item: Item) -> NDArray:
    # The last two corners of a solid are in the other order.
    corners = _read_face(item).reshape(2, 3, 3)
    a, b, c, d = (
        corners[0, 0],
        corners[0, 1],
        corners[0, 2],
        corners[1, 2],
    )
    turn = np.eye(3) if item.kind == "TRACE" else _turn(item)
    return np.array([[a, b, d], [a, d, c]]) @ turn


def _read_polyface(item: Item) -> NDArray:
    places, faces = [], []
    for part in item.parts:
        flag = part.get(70, 0)
        if flag & 64:
            places.append(part.place())
        elif flag & 128:
            # A hidden side has a number below zero.
            rows = [abs(part.get(c, 0)) for c in range(71, 75)]
            rows = [r - 1 for r in rows if r]
            if len(rows) > 2:
                faces.append(rows + rows[2:3] * (4 - len(rows)))
    table = np.array(faces, int).reshape(-1, 4)
    return _split(np.array(places)[table])


def _read_net(item: Item, flag: int) -> NDArray:
    """Read a net of ``m`` rows with ``n`` corners each."""
    m, n = item.get(71, 0), item.get(72, 0)
    if flag & 4:
        m, n = item.get(73, 0), item.get(74, 0)
        parts = [p for p in item.parts if p.get(70, 0) & 8]
    else:
        parts = item.parts
    node = np.arange(m * n).reshape(m, n)
    places = np.array([p.place() for p in parts])
    if len(places) != m * n:
        raise ValueError
    if flag & 1:
        node = np.vstack([node, node[:1]])
    if flag & 32:
        node = np.hstack([node, node[:, :1]])
    corners = np.stack(
        [node[:-1, :-1], node[:-1, 1:], node[1:, 1:], node[1:, :-1]],
        axis=-1,
    )
    return _split(places[corners.reshape(-1, 4)])


def _read_mesh(item: Item) -> NDArray:
    """Read a mesh of the new versions, without its smoothing."""
    places: list[list[float]] = []
    numbers: list[int] = []
    counting = None
    for code, value in item.codes:
        if code in (92, 93, 94):
            counting = code
        elif code in (10, 20, 30) and counting == 92:
            if code == 10:
                places.append([])
            places[-1].append(float(value))
        elif code == 90 and counting == 93:
            numbers.append(int(value))
    table, rows, i = np.array(places), [], 0
    while i < len(numbers):
        face = numbers[i + 1 : i + 1 + numbers[i]]
        rows += [
            [face[0], face[k], face[k + 1]]
            for k in range(1, len(face) - 1)
        ]
        i += numbers[i] + 1
    return table[np.array(rows, int).reshape(-1, 3)]


_LINES = {
    "LINE": _read_line,
    "LWPOLYLINE": _read_light,
    "ARC": _read_arc,
    "CIRCLE": _read_arc,
    "ELLIPSE": _read_ellipse,
    "SPLINE": _read_spline,
}
_FACES = {
    "3DFACE": _read_face,
    "SOLID": _read_solid,
    "TRACE": _read_solid,
    "MESH": _read_mesh,
}


def _join_lines(name: str, lines: list[NDArray]) -> Paths:
    """Put lines together. A number says which one each piece is of."""
    ends = np.cumsum([len(line) for line in lines])
    first = np.arange(ends[-1] - 1)
    first = np.setdiff1d(first, ends - 1)
    segments = np.column_stack([first, first + 1])
    number = np.repeat(
        np.arange(1, len(lines) + 1), [len(v) - 1 for v in lines]
    )
    return Paths(
        name, np.concatenate(lines), segments, {"line": number}
    )
