"""Colors and patterns of the rocks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import NamedTuple

from matplotlib.colors import to_hex, to_rgb

from ..utils.validation import normalize_name


class Paint(NamedTuple):
    """How a rock is drawn."""

    color: str
    pattern: str


# Parts of a name, already normalized: a color and a pattern. The
# first line that fits is used, so the special names are first.
_ROCKS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("fill", "remblai"), "#8a8a8a", "x"),
    (("soil", "terrevég", "terreveg"), "#7a5c45", "roots"),
    (("carbonaceous", "carbonne"), "#5d625c", "dashes"),
    (("coal", "charbon", "lignite"), "#2e2e2e", ""),
    (("claystone", "argilite"), "#9a7f66", "dashes"),
    (("mudstone", "mud", "vase"), "#8b9484", "dashes"),
    (("siltstone",), "#c8b592", "dash-dots"),
    (("sandstone", "gres", "grès"), "#ecc982", "dots"),
    (("conglomerate", "conglomérat"), "#d9a86c", "circles"),
    (("clay", "argil"), "#b58f6b", "dashes"),
    (("silt", "limon", "loess"), "#d6c09a", "dash-dots"),
    (("gravel", "gravier", "cobble", "galet"), "#e0b06a", "circles"),
    (("sand", "sable"), "#f5e2a8", "dots"),
    (("laterit", "latérit", "cuirasse"), "#b5532f", "circles"),
    (("saprol", "weather", "alter", "altér"), "#dccbaa", "crosses"),
    (("fractur", "fissur"), "#a9b6c2", "cracks"),
    (("quartzite",), "#efe6d2", "dots"),
    (("breccia", "breche", "brèche"), "#c77f6c", "triangles"),
    (("stockwork",), "#d3c3e0", "cracks"),
    (("vein", "filon", "quartz"), "#f2eef7", "lines"),
    (("granodiorit",), "#d8b7ad", "crosses"),
    (("granit",), "#e6b9ae", "crosses"),
    (("gneiss", "migmatit"), "#c9b3c4", "waves"),
    (("schist", "phyllit", "slate", "shale"), "#8fa08d", "waves"),
    (("limestone", "calcaire", "marble"), "#bfd8e6", "bricks"),
    (("dolomit",), "#c9c6e4", "bricks"),
    (("basalt", "dolerit", "gabbro"), "#6f7f78", "ticks"),
    (("andesit",), "#a9bba0", "ticks"),
    (("tuff",), "#dfe3c4", "triangles"),
    (("porphyr",), "#d99aa5", "crosses"),
    (("rock", "roche", "socle", "bedrock"), "#b5b5b5", "crosses"),
)
# Words that are not rocks: aquifers, alteration, codes.
_OTHERS = ("#8fb8de", "#f2c14e", "#9cc5a1", "#e08e79", "#b8a1cf")
_OTHERS += ("#5f9ea0", "#d9c5a0", "#e3a6c4", "#7f8fa9", "#c3d350")
# Marks for Matplotlib, from the name of a pattern.
HATCHES = {
    "": "",
    "dots": "..",
    "circles": "oo",
    "dashes": "--",
    "dash-dots": "-.",
    "crosses": "++",
    "x": "xx",
    "lines": "||",
    "cracks": "\\\\/",
    "waves": "//",
    "bricks": "-|",
    "triangles": "*",
    "ticks": "|+",
    "roots": "|.",
}


def paint_words(
    words: Iterable[str],
    colors: Mapping[str, str],
    patterns: Mapping[str, str],
    taken: set[str],
) -> dict[str, Paint]:
    """Return a color and a pattern for each word.

    Two words never have the same color, so each one can be read.
    ``taken`` holds the colors of the other columns, and gets these.
    """
    out: dict[str, Paint] = {}
    taken |= {to_hex(c) for c in colors.values()}
    for word in words:
        plain = normalize_name(word)
        color, pattern = None, ""
        for parts, usual, marks in _ROCKS:
            if any(part in plain for part in parts):
                color, pattern = usual, marks
                break
        if color is None:
            free = [c for c in _OTHERS if c not in taken]
            color = free[0] if free else _OTHERS[len(out) % 10]
        if word in colors:
            color = to_hex(colors[word])
        else:
            color = _change(color, taken)
        taken.add(color)
        out[word] = Paint(color, patterns.get(word, pattern))
    return out


def _change(color: str, taken: set[str]) -> str:
    """Return a darker or lighter color when it is already used."""
    base = to_rgb(color)
    light = sum(base) > 1.6
    new = to_hex(color)
    for step in range(1, 12):
        if new not in taken:
            break
        # Darker, then lighter, farther each time.
        turn = 1 if (step % 2 == 1) == light else -1
        part = 0.13 * ((step + 1) // 2)
        end = 0.0 if turn == 1 else 1.0
        new = to_hex([c + (end - c) * part for c in base])
    return new
