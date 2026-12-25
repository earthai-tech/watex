"""Draw the picture of the README banner in layers.

The picture is ``docs/design/watex-2.0-docs-hero.svg``. Its surface is
a grid of 42 by 42 cells, so the heights of the ground can be read from
it. The ground is turned by a quarter, because its deepest point was
behind a hill, then everything on it is computed again:

- ``hero-map.svg``, the map at the bottom;
- ``hero-sites.svg``, what stands on the map;
- ``hero-surface.webp``, the colors of the surface;
- ``hero-lines.svg``, all that is drawn on the surface;
- ``hero-loose.svg``, the points around it.

The orange line is a real descent. From the top of a hill, it follows
the gradient of the surface, always at a right angle to the contours,
down to the lowest point of the ground. The marks on it are at equal
times: they are far apart where the ground is steep. The descent and
what it finds repeat together, from one clock (``CLOCK``).

``docs/design/readme-banner.html`` puts the layers on top of each
other. This was the first picture of the home page, which now has a
landscape (``watex-hero.js``).
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from PIL import Image
from scipy.interpolate import RectBivariateSpline

DOCS = Path(__file__).parents[1]
PICTURE = DOCS / "design" / "watex-2.0-docs-hero.svg"
OUTPUT = DOCS / "design" / "banner"
LEFT, TOP, WIDTH, HEIGHT = 25, 80, 900, 540
SCALE = 2

# The map is a parallelogram: its corner, then its two sides.
CORNER = np.array([108.0, 452.0])
SIDES = np.array([[470.0, 104.0], [236.0, -199.0]])
CELLS = 42
CLOCK = 13  # Seconds of a descent, with its result.
ROLL = (0.04, 0.50)  # Part of the clock when the ball rolls.
# This site is moved, because its pin would hide the descent.
ON_THE_WAY = 6


def thin(points, tolerance=0.12):
    """Remove points that do not change the line (Douglas-Peucker)."""
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    along = end - start
    length = np.hypot(*along)
    away = points - start
    if length:
        distance = (
            np.abs(along[0] * away[:, 1] - along[1] * away[:, 0])
            / length
        )
    else:
        distance = np.hypot(*away.T)
    far = distance.argmax()
    if distance[far] <= tolerance:
        return points[[0, -1]]
    first = thin(points[: far + 1], tolerance)
    return np.vstack([first[:-1], thin(points[far:], tolerance)])


def numbers(text):
    """Return the points of a path."""
    values = re.findall(r"-?\d+(?:\.\d+)?", text)
    return np.array(values, dtype=float).reshape(-1, 2)


def shorten(path):
    """Return the same path with fewer points."""
    if "C" in path:
        return path
    parts = []
    for piece in re.findall(r"M[^M]*", path):
        points = thin(numbers(piece))
        text = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        parts.append(f"M{text}{'Z' if 'Z' in piece else ''}")
    return "".join(parts)


def read_shapes():
    """Return the shapes of the picture, in their order."""
    body = PICTURE.read_text(encoding="utf-8").split("</defs>")[1]
    return [
        (tag, dict(re.findall(r'([\w-]+)="([^"]*)"', rest)))
        for tag, rest in re.findall(r"<(path|circle)([^>]*)>", body)
    ]


def draw(tag, shape, name="", style="", **extra):
    """Write a shape, without the attributes that say nothing."""
    shape = shape | extra
    if "d" in shape:
        shape["d"] = shorten(shape["d"])
    if shape.get("stroke") == "none":
        del shape["stroke"]
        shape.pop("stroke-width", None)
    if name:
        shape = {"class": name} | shape
    if style:
        shape["style"] = style
    text = " ".join(f'{key}="{value}"' for key, value in shape.items())
    return f"<{tag} {text}/>"


def save(name, parts, defs="", standalone=False):
    space = ' xmlns="http://www.w3.org/2000/svg"' if standalone else ""
    lines = [
        f'<svg class="wx-layer"{space} aria-hidden="true" '
        f'viewBox="{LEFT} {TOP} {WIDTH} {HEIGHT}">',
        *([f"<defs>{defs}</defs>"] if defs else []),
        *parts,
        "</svg>\n",
    ]
    file = OUTPUT / name
    file.write_text("\n".join(lines), encoding="utf-8")


def gradient(name):
    text = PICTURE.read_text(encoding="utf-8")
    found = re.search(
        rf'<linearGradient id="{name}".*?</linearGradient>', text, re.S
    )
    return found[0].replace(f'id="{name}"', f'id="wx-{name}"')


def on_map(points):
    """Return the place on the picture of points (i, j) of the map."""
    return CORNER + np.asarray(points) / CELLS @ SIDES


def turn(points):
    """Turn points of the picture by a quarter, on the map."""
    i, j = ((points - CORNER) @ np.linalg.inv(SIDES)).T * CELLS
    return on_map(np.c_[j, CELLS - i])


def turn_path(path):
    """Turn a path of the map."""

    def replace(found):
        x, y = turn(np.array([[float(found[1]), float(found[2])]]))[0]
        return f"{x:.2f} {y:.2f}"

    return re.sub(r"(-?[\d.]+) (-?[\d.]+)", replace, path)


class Ground:
    """The surface of the picture, turned by a quarter."""

    def __init__(self, cells):
        nodes = np.arange(CELLS + 1)
        middle = nodes[:-1] + 0.5
        height = np.empty((CELLS + 1, CELLS + 1))
        color = np.empty((CELLS, CELLS, 3))
        for cell in cells:
            corners = numbers(cell["d"])
            # Each node has its own x, which gives its place.
            i, j = self._nodes(corners[:, 0])
            height[i, j] = on_map(np.c_[i, j])[:, 1] - corners[:, 1]
            rgb = re.findall("..", cell["fill"][1:])
            color[i.min(), j.min()] = [int(part, 16) for part in rgb]
        self.height = RectBivariateSpline(
            nodes, nodes, np.rot90(height, 3)
        )
        self.color = [
            RectBivariateSpline(middle, middle, one, kx=1, ky=1)
            for one in np.moveaxis(np.rot90(color, 3), -1, 0)
        ]

    @staticmethod
    def _nodes(x):
        grid = np.indices((CELLS + 1, CELLS + 1)).reshape(2, -1)
        places = on_map(grid.T)[:, 0]
        near = np.abs(places - np.asarray(x)[:, None]).argmin(axis=1)
        return grid[:, near]

    def lift(self, points):
        """Return the place on the picture of points of the ground."""
        points = np.asarray(points, dtype=float)
        place = on_map(points)
        place[:, 1] -= self.height.ev(*points.T)
        return place

    def seen(self, points):
        """Say which points have no hill in front of them."""
        points = np.asarray(points, dtype=float)
        # To the eye, along the ground.
        toward = np.array([SIDES[1, 0], -SIDES[0, 0]])
        toward = toward / np.abs(toward).max()
        steps = np.arange(0.4, 2 * CELLS, 0.15)
        ahead = points[:, None] + steps[:, None] * toward
        inside = ((ahead >= 0) & (ahead <= CELLS)).all(axis=2)
        top = self.lift(ahead.reshape(-1, 2))[:, 1]
        top = np.where(inside, top.reshape(inside.shape), np.inf)
        return top.min(axis=1) >= self.lift(points)[:, 1] - 0.7

    def slope(self, point):
        along = self.height.ev(*point, dx=1)
        return np.array([along, self.height.ev(*point, dy=1)])

    def descend(self, start, step=0.004):
        """Follow the gradient, and give the place at each time."""
        points = [np.asarray(start, dtype=float)]
        for _ in range(4000):
            slope = self.slope(points[-1])
            after = points[-1] - step * slope
            left = after.min() < 0 or after.max() > CELLS
            if left or np.hypot(*slope) < 0.12:
                break
            points.append(after)
        return np.array(points)

    def cells(self, finer=3):
        """Return small cells, the farthest first, and their colors."""
        sides = np.linspace(0, CELLS, CELLS * finer + 1)
        i, j = np.meshgrid(sides[:-1], sides[:-1], indexing="ij")
        order = np.argsort((i - j).ravel(), kind="stable")
        i, j = i.ravel()[order], j.ravel()[order]
        side = 1 / finer
        shapes = np.stack(
            [
                self.lift(np.c_[i + di * side, j + dj * side])
                for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1))
            ],
            axis=1,
        )
        colors = np.stack(
            [c.ev(i + side / 2, j + side / 2) for c in self.color],
            axis=1,
        )
        return shapes, colors.clip(0, 255) / 255


def write(points, closed=False):
    """Write a path."""
    points = thin(np.asarray(points))
    text = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    return f"M{text}{'Z' if closed else ''}"


def visible(ground, points):
    """Write the parts of a line that no hill hides."""
    seen = ground.seen(points)
    cuts = np.flatnonzero(np.diff(seen.astype(int))) + 1
    return "".join(
        write(ground.lift(part))
        for part, shown in zip(
            np.split(points, cuts), np.split(seen, cuts), strict=True
        )
        if shown[0] and len(part) > 1
    )


def save_surface(ground):
    """Draw the small shapes of the surface in one image."""
    size = (WIDTH / 100, HEIGHT / 100)
    fig = plt.figure(figsize=size, dpi=100 * SCALE)
    fig.patch.set_alpha(0)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(
        xlim=(LEFT, LEFT + WIDTH),
        ylim=(TOP + HEIGHT, TOP),
    )
    ax.axis("off")
    shapes, colors = ground.cells()
    ax.add_collection(
        PolyCollection(
            shapes,
            facecolors=colors,
            edgecolors=colors,
            linewidths=0.45 * 0.72,
        )
    )
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
    plt.close(fig)
    image.save(OUTPUT / "hero-surface.webp", quality=82, method=6)


def find_descents(ground):
    """Return the lines from the two hills to the lowest point."""
    n = np.arange(CELLS + 1)
    height = ground.height(n, n)
    inside = height[1:-1, 1:-1]
    around = np.max(
        [
            np.roll(height, (di, dj), (0, 1))[1:-1, 1:-1]
            for di in (-1, 0, 1)
            for dj in (-1, 0, 1)
            if di or dj
        ],
        axis=0,
    )
    tops = np.argwhere(inside > around) + 1
    lowest = np.array(np.unravel_index(height.argmin(), height.shape))
    lines = []
    for top in tops:
        # Beside the top, the ground is flat. Take the direction that
        # arrives, and that is seen along its whole way.
        best = None
        for angle in np.arange(0, 2 * np.pi, np.pi / 12):
            aside = np.array([np.cos(angle), np.sin(angle)])
            line = ground.descend(top + 1.5 * aside)
            if np.hypot(*(line[-1] - lowest)) > 1.5:
                continue
            hidden = (~ground.seen(line[::15])).sum()
            if best is None or (hidden, len(line)) < best[0]:
                best = (hidden, len(line)), line
        lines.append(best[1])
    return lines


def follow(line, number=26):
    """Return the parts of the clock and of the way of the ball."""
    steps = np.hypot(*np.diff(line, axis=0).T)
    way = np.r_[0, steps.cumsum()] / steps.sum()
    # A gradient descent never quite arrives: its first and its last
    # steps are too slow to look at, so the ball keeps a least speed.
    time = np.r_[0, (steps / (steps + 0.35 * steps.max())).cumsum()]
    time /= time[-1]
    clock = np.linspace(0, 1, number)
    return clock, np.interp(clock, time, way)


def write_clock(clock, way, stations):
    """Write the animations that share the clock."""
    begin, end = ROLL
    percent = 100 * (begin + clock * (end - begin))
    ball = "".join(
        f"{p:.1f}%{{offset-distance:{100 * w:.1f}%}}"
        for p, w in zip(percent, way, strict=True)
    )
    trail = "".join(
        f"{p:.1f}%{{stroke-dashoffset:{1 - w:.3f}}}"
        for p, w in zip(percent, way, strict=True)
    )
    marks = []
    for k, place in enumerate(stations):
        p = np.interp(place, way, percent)
        marks.append(
            f"@keyframes wx-mark-{k}{{"
            f"0%,{p:.1f}%{{transform:scale(0)}}"
            f"{p + 1.5:.1f}%{{transform:scale(1.5)}}"
            f"{p + 3:.1f}%,92%{{transform:none;opacity:1}}"
            "98%,100%{opacity:0}}"
            f".wx-mark-{k}{{animation-name:wx-mark-{k}}}"
        )
    return (
        "<style>@media (prefers-reduced-motion:no-preference){"
        f".wx-hero{{--wx-clock:{CLOCK}s}}"
        f"@keyframes wx-roll{{{ball}}}"
        f"@keyframes wx-trail{{0%{{stroke-dashoffset:1}}{trail}}}"
        f"{''.join(marks)}}}</style>"
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shapes = read_shapes()
    is_cell = [s.get("stroke-width") == "0.45" for _, s in shapes]
    first = is_cell.index(True)
    last = len(is_cell) - is_cell[::-1].index(True)
    ground = Ground([shape for _, shape in shapes[first:last]])
    save_surface(ground)

    # The longest line on the picture is the one that the ball follows.
    main_line, other = sorted(
        find_descents(ground),
        key=lambda line: np.ptp(ground.lift(line)[:, 0]),
        reverse=True,
    )
    lowest = main_line[-1]

    # The map, then what stands on it.
    sites, plan, number, places = [], [], -1, []
    for tag, shape in shapes[:first]:
        dashed = "stroke-dasharray" in shape
        if dashed and shape["stroke"] == "#328DAB":
            number += 1
            wait = f"--i:{number}"
            foot = turn(numbers(shape["d"])[:1])
            if number == ON_THE_WAY:
                foot += (78, -4)
            i, j = ((foot - CORNER) @ np.linalg.inv(SIDES))[0] * CELLS
            places.append((i, j))
            top = ground.lift([(i, j)])
            shape["d"] = write(np.vstack([foot, top]))
            sites.append(draw(tag, shape, "wx-link", wait))
        elif dashed:
            sites.append(draw(tag, shape))
        elif tag == "circle":
            x, y = foot[0]
            shape |= {"cx": f"{x:.1f}", "cy": f"{y:.1f}"}
            if shape["r"] == "6":
                sites.append(draw(tag, shape, "wx-ripple", wait))
            sites.append(draw(tag, shape, "wx-site"))
        else:
            if shape["fill"].startswith("url"):
                shape["fill"] = "url(#wx-base)"
            shape["d"] = turn_path(shape["d"])
            plan.append(draw(tag, shape))
    save("hero-map.svg", plan, gradient("base"), standalone=True)

    # The descent on the map, and the way down from the lowest point.
    foot, deep = on_map([lowest])[0], ground.lift([lowest])[0]
    shadow = write(on_map(main_line))
    sites += [
        f'<path class="wx-shadow" pathLength="1" d="{shadow}"/>',
        f'<path class="wx-shaft" pathLength="1" '
        f'd="{write([deep, foot])}"/>',
        '<g class="wx-found" transform="translate'
        f'({foot[0]:.1f} {foot[1]:.1f})">'
        '<ellipse class="wx-wave" rx="17" ry="9"/>'
        '<ellipse class="wx-target" rx="10" ry="5.4"/>'
        '<ellipse class="wx-heart" rx="4" ry="2.2"/></g>',
    ]
    save("hero-sites.svg", sites)

    # The lines of the surface.
    lines, loose, pins, contour = [], [], [], 0
    side = np.linspace(0, CELLS, 253)
    for k in np.linspace(0, CELLS, 14):
        for points in (
            np.c_[np.full_like(side, k), side],
            np.c_[side, np.full_like(side, k)],
        ):
            seen = visible(ground, points)
            lines.append(f'<path class="wx-mesh" d="{seen}"/>')
    for _, shape in shapes[:first]:
        if shape.get("stroke") != "#F2FCFB":
            continue
        seen = ""
        for piece in re.findall(r"M[^M]*", shape["d"]):
            level = (numbers(piece) - CORNER) @ np.linalg.inv(SIDES)
            seen += visible(ground, level * CELLS)
        lines.append(
            f'<path class="wx-contour" style="--i:{contour}" '
            f'd="{seen}"/>'
        )
        contour += 1

    for tag, shape in shapes[last:]:
        stroke = shape["stroke"]
        if stroke == "#276E9C":
            edge = np.vstack(
                [
                    np.c_[0 * side, side],
                    np.c_[side, 0 * side + CELLS],
                    np.c_[0 * side + CELLS, side[::-1]],
                    np.c_[side[::-1], 0 * side],
                ]
            )
            shape["d"] = visible(ground, edge)
            lines.append(draw(tag, shape))
        elif tag == "path" and stroke == "#F8FEFE":
            pins.append([])
            place = ground.lift([places[len(pins) - 1]])[0]
            move = place - numbers(shape["d"])[0]
            shape["d"] = write(numbers(shape["d"]) + move)
            pins[-1].append(draw(tag, shape))
        elif "cx" in shape and "opacity" in shape:
            loose.append(draw(tag, shape, "wx-loose"))
        elif "stroke-dasharray" in shape:
            loose.append(draw(tag, shape))
        elif "cx" in shape and shape["r"] != "3.9":
            if "url" in shape["fill"]:
                shape["fill"] = "url(#wx-accent)"
            x = float(shape["cx"]) + move[0]
            y = float(shape["cy"]) + move[1]
            shape |= {"cx": f"{x:.1f}", "cy": f"{y:.1f}"}
            pins[-1].append(draw(tag, shape))
    for k, pin in enumerate(pins):
        lines += [f'<g class="wx-pin" style="--i:{k}">', *pin, "</g>"]

    # The descents. The marks are at equal times.
    drawn = ground.lift(main_line)
    route = write(drawn)
    way = np.r_[0, np.hypot(*np.diff(drawn, axis=0).T).cumsum()]
    way /= way[-1]
    clock, travel = follow(drawn)
    lines += [
        f'<path class="wx-second" d="{write(ground.lift(other))}"/>',
        f'<g class="wx-profile"><path class="wx-under" d="{route}"/>',
        f'<path class="wx-trail wx-edge" pathLength="1" d="{route}"/>',
        f'<path class="wx-trail" pathLength="1" d="{route}"/></g>',
    ]
    chosen = np.linspace(0, 1, 14)
    stations = np.interp(chosen, np.linspace(0, 1, len(way)), way)
    stations = stations[stations < 0.94]
    for k, place in enumerate(stations):
        x = np.interp(place, way, drawn[:, 0])
        y = np.interp(place, way, drawn[:, 1])
        lines.append(
            f'<circle class="wx-station wx-mark-{k}" cx="{x:.1f}" '
            f'cy="{y:.1f}" r="3.9"/>'
        )
    lines += [
        '<g class="wx-lowest" transform="translate'
        f'({deep[0]:.1f} {deep[1]:.1f})">'
        '<ellipse class="wx-wave" rx="15" ry="7"/>'
        '<ellipse class="wx-wave wx-wave--late" rx="15" ry="7"/>'
        '<g class="wx-well"><path d="M0 0V-34"/>'
        '<circle cy="-42" r="11"/><path class="wx-bead" '
        'd="M0 -50C4 -45 5.6 -42.5 5.6 -40.2A5.6 5.6 0 0 1 '
        '-5.6 -40.2C-5.6 -42.5 -4 -45 0 -50Z"/></g></g>',
        '<circle class="wx-signal" r="6.5" '
        f"style=\"offset-path:path('{route}')\"/>",
        write_clock(clock, travel, stations),
    ]
    save("hero-lines.svg", lines, gradient("accent"))
    save("hero-loose.svg", loose)


if __name__ == "__main__":
    main()
