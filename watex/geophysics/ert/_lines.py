"""Several lines, one under the other, with the same colors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ...api.options import get_options, option_context
from ...api.typing import ArrayLike, Stations
from ...exceptions import ValidationError
from ...plotting import section_levels
from ...utils.validation import check_option
from ._section import ERT

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ._plot import View

__all__ = ["plot_lines"]

# Room of a title alone, in inches.
_TITLE = 0.35


def plot_lines(
    lines: Mapping[str, ERT] | Sequence[ERT],
    kind: str = "section",
    ax: Sequence[Axes] | None = None,
    *,
    columns: int | str = 1,
    levels: ArrayLike | None = None,
    same_colors: bool = True,
    same_scale: bool = True,
    frequency: float | None = None,
    stations: Stations = False,
) -> Figure:
    """Draw several fitted lines in one figure, to compare them.

    A color has the same meaning on all the lines, so you can follow a
    layer from one line to the next.

    Parameters
    ----------
    lines : mapping or sequence
        The fitted :class:`~watex.ERT`, :class:`~watex.IP`,
        :class:`~watex.SIP` or :class:`~watex.SSIP`, from the top to
        the bottom, and from left to right. A mapping gives their
        names, such as ``{"L200": first, "L400": second}``.
    kind : str, default="section"
        What to draw of each line, as in :meth:`ERT.plot
        <watex.ERT.plot>`: ``"section"`` for the resistivity,
        ``"ip"``, ``"phase"``, ``"measured"``...
    ax : sequence of matplotlib Axes, optional
        One for each line, row after row. New ones are created by
        default.
    columns : int or "auto", default=1
        How many lines stand side by side in each row. Six lines give
        three rows with ``columns=2``, and two rows with
        ``columns=3``. ``"auto"`` takes one column up to 4 lines, two
        up to 10, and three for more.
    levels : array-like, optional
        Limits between the colors. By default, they come from the
        values of all the lines.
    same_colors : bool, default=True
        With False, each line has its own colors and its own legend.
    same_scale : bool, default=True
        Give all the lines the same distances and the same height, so
        that 100 m, or 10 m of depth, look the same on each of them.
    frequency : float, optional
        For SIP and SSIP, draw the phases at the nearest frequency
        (Hz).
    stations : bool or mapping, default=False
        Names on the ground, the same for all the lines.

    Returns
    -------
    matplotlib Figure

    Raises
    ------
    ValidationError
        If a line is not fitted, or can not show ``kind``.

    See Also
    --------
    View3D : The same lines at their places, in three dimensions.
    """
    from ._plot import _OVER, _draw, _has_hills, make_panels

    named = _name_lines(lines)
    views = _find_views(named, kind, frequency)
    if len({view.unit for view in views}) > 1 and same_colors:
        raise ValidationError(
            f"The lines do not have the same unit for {kind!r}. Draw "
            "them in two figures, or give `same_colors=False`."
        )
    found = list(named.values())
    columns = _count_columns(columns, len(found))
    if columns > 1:
        # A long title does not fit in a narrow section.
        views = [replace(view, title=_short_title) for view in views]
    if levels is not None:
        limits = [levels] * len(found)
    elif same_colors:
        limits = [_common_levels(found, views)] * len(found)
    else:
        limits = [
            _common_levels([line], [view])
            for line, view in zip(found, views, strict=True)
        ]
    count = len(found)
    # The rows are full, but the last one can have empty places.
    last = columns * ((count - 1) // columns)
    if levels is not None or same_colors:
        scales = [i == last for i in range(count)]
    else:
        scales = [True] * count
    if ax is None:
        rooms = [
            _room_under(scales[i], bool(stations))
            for i in range(0, count, columns)
        ]
        # Flat lines have an axis over them.
        hills = all(map(_has_hills, found)) and views[0].blocks
        axes = make_panels(rooms, columns, _TITLE if hills else _OVER)
        for empty in axes[count:]:
            empty.remove()
    else:
        axes = list(np.ravel(ax))
        if len(axes) != count:
            raise ValidationError(
                f"{count} lines need {count} axes, got {len(axes)}."
            )
    row = 1.0
    if columns > 1 and scales.count(True) == 1:
        # One scale of colors for all the width of the figure.
        left, right = (
            axes[i].get_position() for i in (0, columns - 1)
        )
        row = (right.x1 - left.x0) / left.width
    window = _common_window(found, views) if same_scale else None
    usual = get_options()["section_distance"]
    for i, (name, line) in enumerate(named.items()):
        # The distances are on each ground surface already, so only
        # the last row keeps the axis below.
        bare = _has_hills(line) and i < last
        with option_context(section_distance="top" if bare else usual):
            _draw(
                line,
                views[i],
                axes[i],
                limits[i],
                name,
                stations,
                scales[i],
                window,
                row,
            )
        if i % columns:
            axes[i].set_ylabel("")
    return axes[0].figure


def _name_lines(
    lines: Mapping[str, ERT] | Sequence[ERT],
) -> dict[str, ERT]:
    if isinstance(lines, ERT):
        lines = [lines]
    if isinstance(lines, Mapping):
        named = {str(name): line for name, line in lines.items()}
    else:
        named = {}
        for i, line in enumerate(lines, 1):
            name = getattr(line, "_name", "") or f"Line {i}"
            named[f"{name} ({i})" if name in named else name] = line
    if not named:
        raise ValidationError("`lines` has no line to draw.")
    for name, line in named.items():
        if not isinstance(line, ERT):
            raise ValidationError(
                f"{name!r} is a {type(line).__name__}. Give a fitted "
                "ERT, IP, SIP or SSIP for each line."
            )
        line._check_fitted()
    return named


def _find_views(
    named: dict[str, ERT], kind: str, frequency: float | None
) -> list[View]:
    out = []
    for name, line in named.items():
        known: dict[str, Any] = line._views(frequency)
        if kind not in known and any(
            kind in other._views(frequency) for other in named.values()
        ):
            raise ValidationError(
                f"{name!r} is a {type(line).__name__}, which has no "
                f"{kind!r}. Leave this line out, or draw another "
                "`kind`."
            )
        check_option(kind, tuple(known), "kind")
        out.append(known[kind])
    return out


def _common_levels(lines: list[ERT], views: list[View]) -> ArrayLike:
    """Return the same limits of colors for several lines."""
    from ._plot import _visible

    if views[0].levels is not None:
        # The widest ones, if they depend on the line.
        each = [
            v.levels(line)
            for line, v in zip(lines, views, strict=True)
            if v.levels is not None
        ]
        return max(each, key=np.ptp)
    shown = []
    for line, view in zip(lines, views, strict=True):
        values = np.asarray(view.values(line), dtype=float)
        shown.append(values[_visible(line)] if view.blocks else values)
    return section_levels(np.concatenate(shown), log=views[0].log)


def _common_window(
    lines: list[ERT], views: list[View]
) -> tuple[float, float, float]:
    """Return the first and last distances, and the most height."""
    from ._plot import _covered, _has_hills, _zone

    first, last, most = np.inf, -np.inf, 0.0
    for line, view in zip(lines, views, strict=True):
        place = line.survey_.electrodes["x"].to_numpy()
        first = min(first, place.min())
        last = max(last, place.max())
        x, depth = (_zone if view.blocks else _covered)(line)
        height = float(np.max(depth))
        if view.blocks and _has_hills(line):
            mesh = line.mesh_
            ground = np.interp(x, mesh.x, mesh.elevation)
            top = np.interp(
                np.linspace(place.min(), place.max(), 400),
                mesh.x,
                mesh.elevation,
            ).max()
            height = float(top - (ground - depth).min())
        most = max(most, height)
    return float(first), float(last), most


def _room_under(scale: bool, named: bool) -> float:
    """Return the room under one row, in inches."""
    from ._plot import _AXIS, _SCALE, _UNDER

    return _SCALE if scale else _UNDER + _AXIS * named


def _count_columns(columns: int | str, count: int) -> int:
    if columns == "auto":
        columns = 1 if count <= 4 else 2 if count <= 10 else 3
    if isinstance(columns, str) or columns < 1:
        raise ValidationError(
            "`columns` must be a number from 1, or 'auto', got "
            f"{columns!r}."
        )
    return min(int(columns), count)


def _short_title(line: ERT) -> str:
    return f"RMS = {line.misfit_:.1f}%"
