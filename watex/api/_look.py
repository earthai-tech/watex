"""Rules of the look of the figures, their points and fitted lines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..exceptions import ValidationError
from ._grid import _closest, check_color

LOOKS = ("watex", "x1d", "plain")
_INK = "#222222"
_BLUE = "#1c2fa8"
#: The letters that come with WATex, the same on every computer.
FONT = "WATex Sans"
#: The usual color of the measured points and of the lines.
LINE_COLOR = "#15458f"

# With None, the figure keeps what Matplotlib or the plot chose.
_BASES: dict[str, dict[str, Any]] = {
    "plain": {
        "font": None,
        "font_size": None,
        "axis_color": None,
        "title_color": None,
        "title_weight": None,
        "frame": None,
        "ticks": None,
        "minor_ticks": None,
        "grid": None,
        "grid_color": None,
        "arrows": False,
        "cross": False,
    },
    # Two black axes with arrows, which cross at zero.
    "watex": {
        "font": FONT,
        "font_size": None,
        "axis_color": _INK,
        "title_color": "axis",
        "title_weight": "bold",
        "frame": "open",
        "ticks": "in",
        "minor_ticks": True,
        "grid": "light",
        "grid_color": "#d6dbe8",
        "arrows": True,
        "cross": True,
    },
}
# Blue closed axes with ticks on four sides, as in the programs that
# interpret soundings.
_BASES["x1d"] = {
    **_BASES["watex"],
    "axis_color": _BLUE,
    "frame": "box",
    "arrows": False,
    "cross": False,
}
# What changes in the look "watex" for some figures. A logarithmic
# paper, as that of a sounding, is closed and keeps its own grid.
_KINDS: dict[str, dict[str, Any]] = {
    "open": {},
    "log": {
        "frame": "box",
        "minor_ticks": None,
        "grid": None,
        "grid_color": None,
        "arrows": False,
        "cross": False,
    },
}
_KEYS = ("style", *(k for k in _BASES["plain"] if k != "axis_color"))
_CHOICES = {
    "title_weight": ("normal", "bold"),
    "frame": ("box", "open"),
    "ticks": ("in", "out"),
    "grid": ("full", "light", "none"),
}
_POINTS = ("marker", "size", "color", "edge", "edge_width", "alpha")
# White is not seen on the light colors without an edge.
_READ = {
    "marker": "o",
    "size": 2.2,
    "color": "white",
    "edge": _INK,
    "edge_width": 0.4,
}
# Where the points of a section are, and how they look.
_DOTS: dict[str, dict[str, Any]] = {
    "blocks": {"marker": "o", "size": 1.265, "color": "white"},
    "res2dinv": {"marker": "o", "size": 1.6, "color": "white"},
    "measured": {
        "marker": "o",
        "size": 2.6,
        "color": _INK,
        "edge": "white",
        "edge_width": 0.5,
    },
    "elevation": _READ,
    "depth": _READ,
}
DOTS = tuple(_DOTS)
_FIT = ("color", "width", "line", "equation", "r2", "place")
_PLACES = ("upper left", "upper right", "lower left", "lower right")


def read_look_option(
    look: str | Mapping[str, Any], kind: str = "open"
) -> dict[str, Any]:
    """Return the complete look of the figures of one kind.

    ``kind`` is ``"log"`` for the curve of a sounding and for two
    logarithmic axes, and ``"open"`` for the others.
    """
    if isinstance(look, str):
        look = {"style": look}
    _check_keys(look, _KEYS, "look", "{'ticks': 'out'}")
    style = look.get("style", "watex")
    if style not in LOOKS:
        raise ValidationError(
            f"`look` must be one of {', '.join(LOOKS)}, got "
            f"{style!r}.{_closest(style, LOOKS)}"
        )
    own = {k: v for k, v in look.items() if k != "style"}
    for name, choices in _CHOICES.items():
        _check_choice(own, name, choices, "look")
    for name in ("title_color", "grid_color"):
        if name in own:
            check_color(own[name], f"`look` key {name!r}")
    _check_number(own, "font_size", "look")
    for name in ("minor_ticks", "arrows", "cross"):
        _check_yes_no(own, name, "look")
    if "font" in own:
        _check_font(own["font"])
    kinds = _KINDS[kind] if style == "watex" else {}
    return {**_BASES[style], **kinds, **own}


def read_points(points: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return what the user chose for the points."""
    if points is None:
        return {}
    _check_keys(points, _POINTS, "points", "{'marker': 's'}")
    _check_marks(points, "points")
    return dict(points)


def read_dots(
    dots: bool | str | Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return the points of a section, or None without points."""
    if isinstance(dots, bool):
        if not dots:
            return None
        dots = {}
    elif isinstance(dots, str):
        dots = {"style": dots}
    _check_keys(
        dots,
        ("style", "step", *_POINTS),
        "section_dots",
        "{'style': 'elevation', 'step': 10}",
    )
    style = dots.get("style", "blocks")
    if style not in DOTS:
        raise ValidationError(
            f"`section_dots` must be one of {', '.join(DOTS)}, got "
            f"{style!r}.{_closest(style, DOTS)}"
        )
    _check_marks(dots, "section_dots")
    if dots.get("step") is not None:
        _check_number(dots, "step", "section_dots")
        if style not in ("elevation", "depth"):
            raise ValidationError(
                "`section_dots` key 'step' is for the styles "
                f"'elevation' and 'depth', not for {style!r}."
            )
    return {
        "style": style,
        "step": None,
        "edge": "none",
        "edge_width": 0,
        "alpha": 1,
        **_DOTS[style],
        **dots,
    }


def _check_marks(points: Mapping[str, Any], option: str) -> None:
    """Check the marker, the size and the colors of points."""
    if "marker" in points:
        from matplotlib.markers import MarkerStyle

        try:
            MarkerStyle(points["marker"])
        except ValueError:
            raise ValidationError(
                f"`{option}` key 'marker' must be a marker of "
                "Matplotlib, such as 'o', 's' or '^', got "
                f"{points['marker']!r}."
            ) from None
    for name in ("color", "edge"):
        if name in points:
            check_color(points[name], f"`{option}` key {name!r}")
    _check_number(points, "size", option)
    _check_number(points, "edge_width", option, zero=True)
    _check_number(points, "alpha", option)
    if points.get("alpha", 1) > 1:
        raise ValidationError(
            f"`{option}` key 'alpha' must be at most 1, got "
            f"{points['alpha']!r}."
        )


def read_fit(fit: bool | Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the look of a fitted line, or None without a line."""
    if isinstance(fit, bool):
        fit = {} if fit else None
    if fit is None:
        return None
    _check_keys(fit, _FIT, "fit", "{'color': 'green', 'r2': False}")
    if "color" in fit:
        check_color(fit["color"], "`fit` key 'color'")
    _check_number(fit, "width", "fit")
    _check_choice(fit, "line", ("-", "--", ":", "-."), "fit")
    _check_choice(fit, "place", _PLACES, "fit")
    _check_yes_no(fit, "equation", "fit")
    _check_yes_no(fit, "r2", "fit")
    return {
        "color": "#0b7a3b",
        "width": 2.0,
        "line": "-",
        "equation": True,
        "r2": True,
        "place": "upper left",
        **fit,
    }


def _check_keys(
    given: Any, keys: tuple[str, ...], name: str, example: str
) -> None:
    if not isinstance(given, Mapping):
        raise ValidationError(
            f"`{name}` can be a dict such as {example}, got {given!r}."
        )
    for key in given:
        if key not in keys:
            raise ValidationError(
                f"`{name}` has no key {key!r}. Its keys are "
                f"{', '.join(keys)}.{_closest(key, keys)}"
            )


def _check_choice(
    given: Mapping[str, Any],
    key: str,
    choices: tuple[str, ...],
    name: str,
) -> None:
    if key in given and given[key] not in choices:
        raise ValidationError(
            f"`{name}` key {key!r} must be one of "
            f"{', '.join(choices)}, got {given[key]!r}."
            f"{_closest(given[key], choices)}"
        )


def _check_number(
    given: Mapping[str, Any], key: str, name: str, zero: bool = False
) -> None:
    value = given.get(key, 1)
    good = isinstance(value, (int, float)) and not isinstance(
        value, bool
    )
    if not good or not (value > 0 or (zero and value == 0)):
        raise ValidationError(
            f"`{name}` key {key!r} must be a number "
            f"{'of 0 or more' if zero else 'above 0'}, got {value!r}."
        )


def _check_yes_no(
    given: Mapping[str, Any], key: str, name: str
) -> None:
    if not isinstance(given.get(key, True), bool):
        raise ValidationError(
            f"`{name}` key {key!r} must be True or False, got "
            f"{given[key]!r}."
        )


def _check_font(font: Any) -> None:
    from matplotlib import font_manager

    if font == FONT:
        return
    try:
        if not isinstance(font, str):
            raise ValueError
        font_manager.findfont(font, fallback_to_default=False)
    except ValueError:
        raise ValidationError(
            f"`look` key 'font' must be a font of this computer, such "
            f"as 'Arial', or {FONT!r}, got {font!r}."
        ) from None
