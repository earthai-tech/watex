"""Package options, such as the number of digits shown."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ..exceptions import ValidationError
from ._grid import check_color, read_axis_color, read_grid, read_shape
from ._look import (
    LINE_COLOR,
    read_dots,
    read_fit,
    read_look_option,
    read_points,
)

__all__ = ["get_options", "option_context", "set_options"]

_DEFAULTS: dict[str, Any] = {
    "precision": 4,
    "verbose": 0,
    "section_colors": "res2dinv",
    "ruler_gap": 5.0,
    "section_fill": "contours",
    "section_dots": False,
    "section_whole": False,
    "section_veil": False,
    "section_distance": "top",
    "section_ticks": False,
    "section_boreholes": True,
    "fine_drawing": False,
    "curve_grid": "dotted",
    "curve_shape": "tall",
    "profile_scale": "linear",
    "axis_color": None,
    "line_color": LINE_COLOR,
    "look": "watex",
    "points": None,
    "fit_line": True,
}

SECTION_FILLS = ("contours", "blocks")
SECTION_DISTANCES = ("both", "top")
PROFILE_SCALES = ("linear", "log")


def _yes_no(value: Any) -> bool:
    return isinstance(value, bool)


def _accepted_by(
    read: Callable[[Any], Any], *, none: bool = False
) -> Callable[[Any], bool]:
    """Return a check that follows the rules of ``read``."""

    def check(value: Any) -> bool:
        if value is None:
            return none
        try:
            read(value)
        except ValidationError:
            return False
        return True

    return check


_CHECKS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "precision": (
        lambda v: (
            isinstance(v, int)
            and not isinstance(v, bool)
            and 1 <= v <= 15
        ),
        "an integer from 1 to 15",
    ),
    "verbose": (
        lambda v: isinstance(v, int) and v >= 0,
        "0, 1, 2 or 3 (True is 1)",
    ),
    "section_colors": (
        lambda v: isinstance(v, str) and bool(v),
        "'res2dinv' or the name of a Matplotlib colormap",
    ),
    "ruler_gap": (
        lambda v: (
            isinstance(v, int | float)
            and not isinstance(v, bool)
            and 0 <= v <= 72
        ),
        "a number of points from 0 to 72",
    ),
    "section_fill": (
        lambda v: v in SECTION_FILLS,
        "'contours' or 'blocks'",
    ),
    "section_dots": (
        _accepted_by(read_dots),
        "True, False, 'elevation', 'depth', 'measured', 'res2dinv' "
        "or 'blocks', or a dict with 'style', 'step', 'marker', "
        "'size', 'color', 'edge', 'edge_width' or 'alpha'",
    ),
    "section_whole": (_yes_no, "True or False"),
    "section_veil": (_yes_no, "True or False"),
    "section_distance": (
        lambda v: v in SECTION_DISTANCES,
        "'both' or 'top'",
    ),
    "section_ticks": (_yes_no, "True or False"),
    "section_boreholes": (_yes_no, "True or False"),
    "fine_drawing": (_yes_no, "True or False"),
    "curve_grid": (
        _accepted_by(read_grid),
        "'dotted', 'paper', 'gray', 'light' or 'none', or a dict "
        "that changes one of them",
    ),
    "curve_shape": (
        _accepted_by(read_shape),
        "'tall', 'equal', 'paper' or 'fill', or a number from 0.1 "
        "to 10",
    ),
    "profile_scale": (
        lambda v: v in PROFILE_SCALES,
        "'linear' or 'log'",
    ),
    "axis_color": (
        _accepted_by(read_axis_color, none=True),
        "a color, or a dict of colors for 'frame', 'x' and 'y'",
    ),
    "line_color": (
        _accepted_by(lambda v: check_color(v, "line_color")),
        "a color, such as 'navy' or '#15458f'",
    ),
    "look": (
        _accepted_by(read_look_option),
        "'watex', 'x1d' or 'plain', or a dict that changes one of "
        "them, such as {'style': 'x1d', 'ticks': 'out'}",
    ),
    "points": (
        _accepted_by(read_points, none=True),
        "a dict with 'marker', 'size', 'color', 'edge', 'edge_width' "
        "or 'alpha'",
    ),
    "fit_line": (
        _accepted_by(read_fit),
        "True, False, or a dict with 'color', 'width', 'line', "
        "'equation', 'r2' or 'place'",
    ),
}

# Session values are seen by all threads, block values only by their
# own.
_session: dict[str, Any] = dict(_DEFAULTS)
_block: ContextVar[dict[str, Any] | None] = ContextVar(
    "watex_options", default=None
)


def get_options() -> dict[str, Any]:
    """Return a copy of the current options."""
    return {**_session, **(_block.get() or {})}


def _check(options: dict[str, Any]) -> None:
    for name, value in options.items():
        if name not in _CHECKS:
            raise ValidationError(
                f"Unknown option {name!r}. Options are: "
                f"{', '.join(_DEFAULTS)}."
            )
        valid, expected = _CHECKS[name]
        if not valid(value):
            raise ValidationError(
                f"Option {name!r} must be {expected}, got {value!r}."
            )


def _apply_logging() -> None:
    level = get_options()["verbose"]
    logging.getLogger("watex").setLevel(
        logging.INFO if level else logging.WARNING
    )


def set_options(**options: Any) -> None:
    """Change options for the rest of the session.

    Parameters
    ----------
    precision : int
        Significant digits shown in summaries. Stored values are not
        rounded.
    verbose : int
        What every ``fit`` shows, if its own ``verbose`` is None: 0
        for nothing, 1 for a progress bar and the result, 2 for each
        step and each decision, 3 for the details. From 1, the
        decisions also go to ``logging``.
    section_colors : str
        Colors of the sections: ``"res2dinv"``, or a colormap of
        Matplotlib such as ``"jet"``. With ``"jet_r"``, the low
        values are red.
    ruler_gap : float
        Space between the line of distances and the section under it,
        in points (72 points are one inch). The line follows the hills.
        With 0, it lies on the ground surface.
    section_fill : {"contours", "blocks"}
        Draw a section as smooth zones, or as the blocks of the
        inversion with their exact values.
    section_dots : str, bool or dict
        Rows of small points that help to read a section, none by
        default. ``"elevation"``: straight across the section, at
        round elevations. ``"depth"``: at round depths under the
        ground surface. ``"measured"``: one for each measurement, at
        its pseudo-depth. ``"res2dinv"``: as the sections of
        RES2DINV, where the rows become straight with depth.
        ``"blocks"``, or True: the center of each block. A dict
        changes one of them, such as ``{"style": "elevation", "step":
        10}``. Its keys are ``style``, ``step`` (metres between two
        rows of elevation or depth), and those of ``points``.
    section_whole : bool
        Draw all the blocks, and not only the zone under the
        measurements. The sides are then mostly guessed.
    section_veil : bool
        Make pale what the measurements hardly see.
    section_distance : {"both", "top"}
        With a topography, the distances are on the ground surface
        only (``"top"``). ``"both"`` adds an axis below. Names of
        stations take the place on the surface, so the distances are
        then below.
    section_ticks : bool
        Add small ticks without values between the elevations, or
        the depths, and make their axis a little thicker.
    section_boreholes : bool
        Draw the boreholes that refined a section, from the ground to
        the rock.
    fine_drawing : bool
        Draw the limits of the colors and the ground as smooth
        curves, on sections and on the maps of
        :func:`~watex.plot_map`, for a large print. The ground still
        goes through each electrode, and no color appears that its
        neighbors do not have. It is slower, and it changes the
        drawing only, never the results.
    curve_grid : {"dotted", "paper", "gray", "light", "none"} or dict
        Grid of the sounding curves. ``"dotted"`` has dark lines with
        dots between them, ``"paper"`` is the brown logarithmic
        paper, and ``"gray"`` has plain gray lines. A dict
        changes one of them, such as ``{"style": "paper", "minor":
        "tan"}``. Its keys are ``style``, ``major``,
        ``minor`` and ``layers`` (colors), ``major_width``,
        ``minor_width``, ``major_line``, ``minor_line`` and ``frame``
        (``"box"``, ``"corner"`` or ``"open"``).
    curve_shape : {"tall", "equal", "paper", "fill"} or float
        Shape of the sounding curves on logarithmic axes. With
        ``"tall"``, a decade of resistivity is 1.5 times as long as a
        decade of AB/2, and each axis starts at a power of ten. For
        AB/2, it is the one of the first measurement. With
        ``"equal"``, the decades have the same length. ``"paper"``
        does the same on whole decades, from 0.1 m and 1 ohm.m, as
        a printed logarithmic paper. ``"fill"`` takes all the room of
        the figure. A number is your own ratio, instead of 1.5.
    profile_scale : {"linear", "log"}
        Scale of the resistivity on the profiles. The distance is
        always linear.
    axis_color : color or dict, optional
        Color of the axes, or a dict with ``"frame"``, ``"x"`` and
        ``"y"``. With None, the color of the look.
    line_color : color
        Color of the lines and of the measured points, dark blue by
        default. A figure with several lines has other colors too.
    look : {"watex", "x1d", "plain"} or dict
        Look of all the figures. ``"watex"`` has black axes with
        arrows, which cross at zero, and closed axes for a
        logarithmic paper. ``"x1d"`` closes all the axes in blue, as
        the programs that interpret soundings. ``"plain"`` leaves the
        axes of Matplotlib. A dict changes one of them, such as
        ``{"style": "x1d", "ticks": "out"}``. Its keys are
        ``style``, ``font``, ``font_size``, ``title_color``,
        ``title_weight``, ``frame`` (``"box"`` or ``"open"``),
        ``ticks`` (``"in"`` or ``"out"``), ``minor_ticks``, ``grid``
        (``"full"``, ``"light"`` or ``"none"``), ``grid_color``,
        ``arrows`` and ``cross`` (True or False).
    points : dict, optional
        How to draw the measured points: ``marker``, ``size``,
        ``color``, ``edge``, ``edge_width`` and ``alpha``.
    fit_line : bool or dict
        Draw the line y = ax + b over predicted and measured values,
        with its R2. A dict changes it: ``color``, ``width``,
        ``line``, ``equation``, ``r2`` and ``place`` (a corner, such
        as ``"upper left"``).

    Examples
    --------
    >>> import watex as wx
    >>> wx.set_options(precision=3)
    >>> wx.get_options()["precision"]
    3
    >>> wx.set_options(precision=4)
    """
    _check(options)
    _session.update(options)
    _apply_logging()


@contextmanager
def option_context(**options: Any) -> Iterator[None]:
    """Change options inside a ``with`` block only."""
    _check(options)
    token = _block.set({**(_block.get() or {}), **options})
    _apply_logging()
    try:
        yield
    finally:
        _block.reset(token)
        _apply_logging()
