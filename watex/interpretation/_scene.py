"""Walls, columns and lines in space, and a picture of them.

Matplotlib sorts whole polygons, so sections that cross hide each
other in the wrong places. Here each pixel keeps what is nearest to
the eye.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..api.typing import NDArray


class Panel(NamedTuple):
    """A picture on one or more flat pieces.

    A piece is a corner and two sides: ``corner + s * across + t *
    down``, with s and t from 0 to 1. ``span`` has the part of the
    picture on the piece, from left to right.
    """

    group: str
    kind: str
    image: NDArray
    corner: NDArray
    across: NDArray
    down: NDArray
    span: NDArray
    light: NDArray
    # What the mouse reads: a coarse grid, and its limits.
    values: NDArray | None = None
    limits: tuple[float, float, float, float] = (0, 1, 0, 1)
    # The part of the picture on each piece, from top to bottom.
    fall: NDArray | None = None


class Stroke(NamedTuple):
    """A line in space. ``group`` is what shows or hides it."""

    group: str
    points: NDArray
    color: str
    width: float = 1.0
    dashed: bool = False


class Label(NamedTuple):
    """A text at the one of its places that is most to the left.

    With the side ``"right"``, it is the one most to the right. With
    ``"axis"`` and ``"title"``, the text is at the first place, and
    is hidden when the second one is in front of it.
    """

    group: str
    places: NDArray
    text: str
    side: str = "above"
    size: float = 8.0
    bold: bool = False


class Scene(NamedTuple):
    """Everything to draw, with heights in metres."""

    kind: str
    panels: list[Panel]
    strokes: list[Stroke]
    labels: list[Label]
    legend: list[tuple[str, str, str]]
    height: float
    note: str
    # A bar with a length, for the figures that have axes.
    bar: bool = False
    # The usual angles, if they are known without a search.
    view: tuple[float, float] | None = None

    @property
    def points(self) -> NDArray:
        """The corners of the panels and the points of the lines."""
        ends = [
            p.corner + a * p.across + b * p.down
            for p in self.panels
            for a in (0, 1)
            for b in (0, 1)
        ]
        return np.vstack([*ends, *(s.points for s in self.strokes)])

    @property
    def corners(self) -> tuple[NDArray, NDArray]:
        """The lowest and the highest coordinates."""
        every = self.points
        return every.min(axis=0), every.max(axis=0)


class Eye:
    """The place from which the scene is seen, without perspective."""

    def __init__(self, scene: Scene, view: tuple[float, float]):
        up, around = np.radians(view)
        low, high = scene.corners
        self.middle = (low + high) / 2
        self.stretch = np.array([1, 1, scene.height])
        self.turn = np.array(
            [
                [-np.sin(around), np.cos(around), 0],
                [
                    -np.sin(up) * np.cos(around),
                    -np.sin(up) * np.sin(around),
                    np.cos(up),
                ],
                [
                    np.cos(up) * np.cos(around),
                    np.cos(up) * np.sin(around),
                    np.sin(up),
                ],
            ]
        )

    def place(self, points: NDArray) -> NDArray:
        """Return right, up, and nearness to the eye."""
        return self.point(np.asarray(points) - self.middle)

    def point(self, vectors: NDArray) -> NDArray:
        """Turn directions, which have no place."""
        return (vectors * self.stretch) @ self.turn.T


class Picture(NamedTuple):
    """The colors, the nearness and the panel of each pixel."""

    colors: NDArray
    near: NDArray
    panel: NDArray


def paint(
    scene: Scene,
    eye: Eye,
    frame: tuple[float, float, float, float],
    width: int,
    hidden: frozenset[str] = frozenset(),
) -> Picture:
    """Draw the panels in a frame: left, right, bottom and top."""
    left, right, bottom, top = frame
    size = width / (right - left)
    height = max(int(round((top - bottom) * size)), 1)
    colors = np.zeros((height, width, 4), dtype=np.uint8)
    colors[..., :3] = 255
    near = np.full((height, width), -np.inf)
    which = np.full((height, width), -1, dtype=np.int16)
    for number, panel in enumerate(scene.panels):
        if panel.group in hidden:
            continue
        rows, columns = panel.image.shape[:2]
        start = eye.place(panel.corner)
        across, down = eye.point(panel.across), eye.point(panel.down)
        if panel.fall is not None:
            sides = start, across, down
            _paint_net(
                number, panel, sides, frame, colors, near, which
            )
            continue
        for i in range(len(start)):
            (x, y, z), a, b = start[i], across[i], down[i]
            area = a[0] * b[1] - a[1] * b[0]
            if abs(area) * size**2 < 1e-3:
                continue
            ends_x = x + np.array([0, a[0], b[0], a[0] + b[0]])
            ends_y = y + np.array([0, a[1], b[1], a[1] + b[1]])
            j0 = max(int((ends_x.min() - left) * size), 0)
            j1 = min(int((ends_x.max() - left) * size) + 2, width)
            i0 = max(int((top - ends_y.max()) * size), 0)
            i1 = min(int((top - ends_y.min()) * size) + 2, height)
            if j0 >= j1 or i0 >= i1:
                continue
            dx = left + (np.arange(j0, j1) + 0.5) / size - x
            dy = top - (np.arange(i0, i1)[:, None] + 0.5) / size - y
            s = (dx * b[1] - dy * b[0]) / area
            t = (dy * a[0] - dx * a[1]) / area
            # Pieces that touch must leave no gap.
            inside = (abs(s - 0.5) <= 0.501) & (abs(t - 0.5) <= 0.501)
            depth = z + s * a[2] + t * b[2]
            inside &= depth > near[i0:i1, j0:j1]
            if not inside.any():
                continue
            u0, u1 = panel.span[i]
            u, v = u0 + s[inside] * (u1 - u0), t[inside]
            found = panel.image[
                np.clip((v * rows).astype(int), 0, rows - 1),
                np.clip((u * columns).astype(int), 0, columns - 1),
            ]
            solid = found[:, 3] > 0
            at = np.nonzero(inside)
            at = (at[0][solid] + i0, at[1][solid] + j0)
            shown = found[solid].astype(float)
            shown[:, :3] *= panel.light[i]
            colors[at] = shown.astype(np.uint8)
            near[at] = depth[inside][solid]
            which[at] = number
    return Picture(colors, near, which)


def _paint_net(
    number: int,
    panel: Panel,
    sides: tuple[NDArray, NDArray, NDArray],
    frame: tuple[float, float, float, float],
    colors: NDArray,
    near: NDArray,
    which: NDArray,
) -> None:
    """Draw many small pieces, hundreds at a time."""
    left, right, _, top = frame
    height, width = near.shape
    size = width / (right - left)
    rows, columns = panel.image.shape[:2]
    start, across, down = sides
    area = across[:, 0] * down[:, 1] - across[:, 1] * down[:, 0]
    ends = np.stack(
        [start, start + across, start + down, start + across + down]
    )
    j0 = np.floor((ends[..., 0].min(axis=0) - left) * size)
    j1 = np.ceil((ends[..., 0].max(axis=0) - left) * size)
    i0 = np.floor((top - ends[..., 1].max(axis=0)) * size)
    i1 = np.ceil((top - ends[..., 1].min(axis=0)) * size)
    seen = (np.abs(area) * size**2 > 1e-3) & (j1 > 0) & (j0 < width)
    seen = np.flatnonzero(seen & (i1 > 0) & (i0 < height))
    if not seen.size:
        return
    wide = int((j1 - j0)[seen].max()) + 1
    tall = int((i1 - i0)[seen].max()) + 1
    many = max(int(4e5 / (wide * tall)), 1)
    for k in range(0, len(seen), many):
        some = seen[k : k + many]
        i = (i0[some, None, None] + np.arange(tall)[:, None]).astype(
            int
        )
        j = (j0[some, None, None] + np.arange(wide)).astype(int)
        c, a, b = (v[some][:, None, None] for v in sides)
        dx = left + (j + 0.5) / size - c[..., 0]
        dy = top - (i + 0.5) / size - c[..., 1]
        whole = area[some, None, None]
        s = (dx * b[..., 1] - dy * b[..., 0]) / whole
        t = (dy * a[..., 0] - dx * a[..., 1]) / whole
        inside = (abs(s - 0.5) <= 0.501) & (abs(t - 0.5) <= 0.501)
        inside &= (i >= 0) & (i < height) & (j >= 0) & (j < width)
        piece, y, x = np.nonzero(inside)
        s, t, c, a, b = (
            s[inside],
            t[inside],
            c[piece],
            a[piece],
            b[piece],
        )
        depth = c[..., 2] + s[:, None, None] * a[..., 2]
        depth = (depth + t[:, None, None] * b[..., 2]).ravel()
        i, j = i[piece, y, 0], j[piece, 0, x]
        piece = some[piece]
        u0, u1 = panel.span[piece].T
        v0, v1 = panel.fall[piece].T
        found = panel.image[
            np.clip(
                (rows * (v0 + t * (v1 - v0))).astype(int), 0, rows - 1
            ),
            np.clip(
                (columns * (u0 + s * (u1 - u0))).astype(int),
                0,
                columns - 1,
            ),
        ]
        good = (depth > near[i, j]) & (found[:, 3] > 0)
        # The nearest one is written last.
        order = np.flatnonzero(good)
        order = order[np.argsort(depth[order], kind="stable")]
        i, j = i[order], j[order]
        shown = found[order].astype(float)
        shown[:, :3] *= panel.light[piece[order], None]
        colors[i, j] = shown.astype(np.uint8)
        near[i, j] = depth[order]
        which[i, j] = number


def put(label: Label, eye: Eye) -> tuple[NDArray, NDArray] | None:
    """Return where a text goes, and the way out of the axes."""
    seen = eye.place(label.places)[:, :2]
    if label.side == "right":
        return seen[seen[:, 0].argmax()], np.zeros(2)
    if label.side not in ("axis", "title"):
        return seen[seen[:, 0].argmin()], np.zeros(2)
    way = seen[0] - seen[1]
    if way[1] > 0:
        return None
    return seen[0], way / max(np.linalg.norm(way), 1e-9)


def bar_length(wide: float) -> float:
    """Return a round length, near one sixth of the figure."""
    size = 10 ** np.floor(np.log10(wide / 6))
    steps = size * np.array([1, 2, 4, 5, 10])
    return float(steps[steps <= wide / 6 + 1e-9][-1])


def visible(
    points: NDArray,
    eye: Eye,
    picture: Picture,
    frame: tuple[float, float, float, float],
) -> list[NDArray]:
    """Return the parts of a line that no panel hides."""
    left, right, bottom, top = frame
    height, width = picture.near.shape
    size = width / (right - left)
    seen = eye.place(points)
    steps = np.linalg.norm(np.diff(seen[:, :2], axis=0), axis=1)
    count = np.maximum((steps * size / 3).astype(int), 1)
    where = np.concatenate(
        [
            i + np.arange(n) / n
            for i, n in enumerate(np.minimum(count, 2000))
        ]
        + [[len(points) - 1.0]]
    )
    whole = np.arange(len(points))
    dense = np.column_stack(
        [np.interp(where, whole, seen[:, k]) for k in range(3)]
    )
    j = np.floor((dense[:, 0] - left) * size).astype(int)
    i = np.floor((top - dense[:, 1]) * size).astype(int)
    inside = (i >= 0) & (i < height) & (j >= 0) & (j < width)
    shown = np.ones(len(dense), dtype=bool)
    # A line that lies on a panel is not hidden by it.
    slack = 0.006 * (right - left)
    shown[inside] = (
        dense[inside, 2] + slack >= picture.near[i[inside], j[inside]]
    )
    ends = np.flatnonzero(np.diff(shown)) + 1
    parts = np.split(np.arange(len(dense)), ends)
    return [dense[p, :2] for p in parts if shown[p[0]] and len(p) > 1]


def limits(
    scene: Scene, eye: Eye
) -> tuple[float, float, float, float]:
    """Return the limits of what is seen, without the empty parts."""
    lines = np.vstack([s.points for s in scene.strokes])
    flat = eye.place(scene.points)[:, :2]
    (x0, y0), (x1, y1) = flat.min(axis=0), flat.max(axis=0)
    size = max(x1 - x0, y1 - y0)
    frame = (x0, x0 + size, y1 - size, y1)
    found = paint(scene, eye, frame, 200).panel >= 0
    j = np.flatnonzero(found.any(axis=0))
    i = np.flatnonzero(found.any(axis=1))
    step = size / 200
    seen = eye.place(lines)[:, :2]
    return (
        min(x0 + j[0] * step, seen[:, 0].min()),
        max(x0 + (j[-1] + 1) * step, seen[:, 0].max()),
        min(y1 - (i[-1] + 1) * step, seen[:, 1].min()),
        max(y1 - i[0] * step, seen[:, 1].max()),
    )


def best_view(scene: Scene) -> tuple[float, float]:
    """Return the angles from which the panels are best seen.

    Each panel counts by its visible part, so that one large section
    in front of all the others is not chosen.
    """
    walls = [
        i for i, p in enumerate(scene.panels) if p.kind != "column"
    ]
    low, high = scene.corners
    reach = np.linalg.norm((high - low) * [1, 1, scene.height]) / 2
    frame = (-reach, reach, -reach, reach)
    best, chosen = -np.inf, (28.0, -60.0)
    full = np.array(
        [
            np.linalg.norm(
                np.cross(
                    scene.panels[i].across * [1, 1, scene.height],
                    scene.panels[i].down * [1, 1, scene.height],
                ),
                axis=1,
            ).sum()
            for i in walls
        ]
    )
    # Several parallel lines need a view from the side, or the figure
    # looks flat.
    faces = []
    for i in walls:
        panel = scene.panels[i]
        if panel.kind == "wall":
            along = panel.across.sum(axis=0)
            faces.append(np.degrees(np.arctan2(along[1], along[0])))
    faces = np.array(faces)
    flat = len(faces) > 1
    # A long section counts more than a short one, but not so much
    # that it hides the others.
    weight = np.sqrt(full)
    for around in range(-165, 181, 15):
        if (
            flat
            and (
                np.abs(np.cos(np.radians(around - faces))) < 0.4
            ).all()
        ):
            continue
        eye = Eye(scene, (28, around))
        found = paint(scene, eye, frame, 130)
        count = np.bincount(
            found.panel[found.panel >= 0], minlength=len(scene.panels)
        )
        part = count[walls] * (2 * reach / 130) ** 2 / full
        # Between equal views, the usual one: from the south.
        usual = 0.02 * np.cos(np.radians(around + 60))
        score = np.average(np.log(part + 0.03), weights=weight)
        score += usual
        if score > best:
            best, chosen = score, (28.0, float(around))
    return chosen
