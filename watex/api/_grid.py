"""Rules of the grids and of the colors of the axes."""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from ..exceptions import ValidationError

SHAPES = ("tall", "equal", "paper", "fill")
GRIDS = ("dotted", "paper", "gray", "light", "none")
_INK = "#222222"
_DOTS = (0, (1.6, 1.6))

# For each grid: color, width and line of the major lines, then of the
# minor ones, and the frame of the axes. ``layers`` is the color of
# the layers, which must be easy to separate from the lines.
_LOOKS: dict[str, dict[str, Any]] = {
    "dotted": {
        "major": "#4a4a4a",
        "major_width": 1.0,
        "major_line": "-",
        "minor": "#7d7d7d",
        "minor_width": 0.7,
        "minor_line": _DOTS,
        "frame": "box",
    },
    "paper": {
        "major": "#4f646b",
        "major_width": 1.2,
        "major_line": "-",
        "minor": "#d3a26a",
        "minor_width": 0.9,
        "minor_line": "-",
        "frame": "box",
        "layers": "#8e1b8e",
    },
    "gray": {
        "major": "#bdbdbd",
        "major_width": 1.5,
        "major_line": "-",
        "minor": "#cccccc",
        "minor_width": 1.1,
        "minor_line": "-",
        "frame": "corner",
    },
    "light": {
        "major": "#cfcfcf",
        "major_width": 0.9,
        "major_line": "-",
        "minor": "#e7e7e7",
        "minor_width": 0.5,
        "minor_line": "-",
        "frame": "open",
    },
    "none": {"frame": "box"},
}
_COLORS = ("major", "minor", "layers")
_WIDTHS = ("major_width", "minor_width")
_LINES = ("major_line", "minor_line")
_FRAMES = ("box", "corner", "open")
_KEYS = ("style", *_COLORS, *_WIDTHS, *_LINES, "frame")
_PARTS = ("frame", "x", "y")


class Shape(NamedTuple):
    """How a sounding curve fills its two logarithmic axes.

    ``ratio`` is the length of a decade of resistivity over that of a
    decade of AB/2, or None to fill the figure. ``ends`` says where
    the axes start: at a power of ten, near the data, or on the whole
    decades of a printed paper.
    """

    ratio: float | None
    ends: str


_SHAPES = {
    "tall": Shape(1.5, "power"),
    "equal": Shape(1.0, "near"),
    "paper": Shape(1.0, "paper"),
    "fill": Shape(None, "near"),
}


def read_shape(shape: str | float) -> Shape:
    """Return the ratio of the decades, and where they start."""
    if isinstance(shape, str) and shape in _SHAPES:
        return _SHAPES[shape]
    number = isinstance(shape, (int, float))
    if number and not isinstance(shape, bool) and 0.1 <= shape <= 10:
        return Shape(float(shape), "power")
    raise ValidationError(
        f"`shape` must be one of {', '.join(SHAPES)}, or a number "
        f"from 0.1 to 10, got {shape!r}.{_closest(shape, SHAPES)}"
    )


def read_grid(grid: str | Mapping[str, Any]) -> dict[str, Any]:
    """Return the complete look of a grid."""
    if isinstance(grid, str):
        grid = {"style": grid}
    if not isinstance(grid, Mapping):
        raise ValidationError(
            f"`grid` must be one of {', '.join(GRIDS)}, or a dict "
            f"such as {{'style': 'paper', 'minor': 'tan'}}, got "
            f"{grid!r}."
        )
    for name in grid:
        if name not in _KEYS:
            raise ValidationError(
                f"`grid` has no key {name!r}. Its keys are "
                f"{', '.join(_KEYS)}.{_closest(name, _KEYS)}"
            )
    style = grid.get("style", "dotted")
    if style not in GRIDS:
        raise ValidationError(
            f"`grid` must be one of {', '.join(GRIDS)}, got "
            f"{style!r}.{_closest(style, GRIDS)}"
        )
    own = {k: v for k, v in grid.items() if k != "style"}
    base = _LOOKS[style]
    if style == "none" and set(own) - {"frame", "layers"}:
        raise ValidationError(
            "The grid 'none' has no lines to color. Choose another "
            "`style`."
        )
    for name in _COLORS:
        check_color(own.get(name, "k"), f"`grid` key {name!r}")
    for name in _WIDTHS:
        width = own.get(name, 1)
        if (
            not isinstance(width, (int, float))
            or isinstance(width, bool)
            or not width > 0
        ):
            raise ValidationError(
                f"`grid` key {name!r} must be a width above 0, in "
                f"points, got {width!r}."
            )
    if own.get("frame", "box") not in _FRAMES:
        raise ValidationError(
            f"`grid` key 'frame' must be one of {', '.join(_FRAMES)}"
            f", got {own['frame']!r}."
        )
    return {**base, **own}


def read_axis_color(
    color: str | Mapping[str, str],
) -> dict[str, str]:
    """Return the colors of the frame, of x and of y."""
    if not isinstance(color, Mapping):
        check_color(color, "`axis_color`")
        return dict.fromkeys(_PARTS, color)
    for name, value in color.items():
        if name not in _PARTS:
            raise ValidationError(
                f"`axis_color` has no key {name!r}. Its keys are "
                f"{', '.join(_PARTS)}.{_closest(name, _PARTS)}"
            )
        check_color(value, f"`axis_color` key {name!r}")
    return {**dict.fromkeys(_PARTS, _INK), **color}


def _closest(value: Any, options: Iterable[str]) -> str:
    near = difflib.get_close_matches(str(value), options, 1)
    return f" Did you mean {near[0]!r}?" if near else ""


def check_color(value: Any, name: str) -> None:
    from matplotlib import colors as mcolors

    if not mcolors.is_color_like(value):
        raise ValidationError(
            f"{name} must be a color, such as 'navy' or '#1f77b4', "
            f"got {value!r}."
        )
