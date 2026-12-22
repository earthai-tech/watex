"""Cut the picture of the home page into layers that can move.

The picture is ``docs/design/watex-2.0-docs-hero.svg``. Its surface is
made of 1700 small shapes, too many for a browser to move smoothly, so
they become one image. The lines stay drawings, with fewer points:

- ``hero-map.svg``, the map at the bottom;
- ``hero-sites.svg``, the sites on the map and the dashed lines;
- ``hero-surface.webp``, the colors of the surface;
- ``hero-lines.svg``, all that is drawn on the surface;
- ``hero-loose.svg``, the points around it.

``index.rst`` puts them on top of each other, and ``watex-home.css``
moves them.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from PIL import Image

DOCS = Path(__file__).parents[1]
PICTURE = DOCS / "design" / "watex-2.0-docs-hero.svg"
OUTPUT = DOCS / "source" / "_static" / "hero"
LEFT, TOP, WIDTH, HEIGHT = 25, 80, 900, 540
SCALE = 2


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


def save_surface(cells):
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
    colors = [cell["fill"] for cell in cells]
    ax.add_collection(
        PolyCollection(
            [numbers(cell["d"]) for cell in cells],
            facecolors=colors,
            edgecolors=colors,
            linewidths=0.45 * 0.72,
        )
    )
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
    plt.close(fig)
    image.save(OUTPUT / "hero-surface.webp", quality=82, method=6)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shapes = read_shapes()
    is_cell = [s.get("stroke-width") == "0.45" for _, s in shapes]
    first = is_cell.index(True)
    last = len(is_cell) - is_cell[::-1].index(True)
    save_surface([shape for _, shape in shapes[first:last]])

    # The map, then what stands on it.
    sites, ground, number = [], [], -1
    for tag, shape in shapes[:first]:
        dashed = "stroke-dasharray" in shape
        if dashed and shape["stroke"] == "#328DAB":
            number += 1
            wait = f"--i:{number}"
            sites.append(draw(tag, shape, "wx-link", wait))
        elif dashed:
            sites.append(draw(tag, shape))
        elif tag == "circle":
            if shape["r"] == "6":
                sites.append(draw(tag, shape, "wx-ripple", wait))
            sites.append(draw(tag, shape, "wx-site"))
        else:
            if shape["fill"].startswith("url"):
                shape["fill"] = "url(#wx-base)"
            ground.append(draw(tag, shape))
    save("hero-map.svg", ground, gradient("base"), standalone=True)
    save("hero-sites.svg", sites)

    # The lines of the surface.
    lines, loose, pin, contour = [], [], -1, 0
    for tag, shape in shapes[last:]:
        stroke = shape["stroke"]
        if tag == "path" and stroke == "#F4FBFA":
            wait = f"--i:{contour}"
            contour += 1
            lines.append(draw(tag, shape, "wx-contour", wait))
        elif tag == "path" and stroke == "#F8FEFE":
            pin += 1
            lines.append(
                f"{'</g>' if pin else ''}"
                f'<g class="wx-pin" style="--i:{pin}">'
            )
            lines.append(draw(tag, shape))
        elif stroke in ("#174F82", "#F3D098"):
            if stroke == "#174F82":
                lines.append("</g>")
            lines.append(
                draw(tag, shape, "wx-profile", pathLength="1")
            )
            route = shorten(shape["d"])
        elif shape.get("r") == "3.9":
            x = float(shape["cx"])
            wait = f"--i:{(x - 215) / 481:.2f}"
            lines.append(draw(tag, shape, "wx-station", wait))
        elif "cx" in shape and "opacity" in shape:
            loose.append(draw(tag, shape, "wx-loose"))
        elif "stroke-dasharray" in shape:
            loose.append(draw(tag, shape))
        else:
            if "url" in shape["fill"]:
                shape["fill"] = "url(#wx-accent)"
            lines.append(draw(tag, shape))
    lines.append(
        '<circle class="wx-signal" r="6" '
        f"style=\"offset-path:path('{route}')\"/>"
    )
    save("hero-lines.svg", lines, gradient("accent"))
    save("hero-loose.svg", loose)


if __name__ == "__main__":
    main()
