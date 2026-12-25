"""Arrows at the ends of open axes, and axes that cross at zero."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.artist import Artist, allow_rasterization
from matplotlib.path import Path
from matplotlib.transforms import Bbox, IdentityTransform

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase

# Length and half width of an arrow, and how far the axes go beyond
# zero, in points.
_LONG, _HALF, _BEYOND = 9.0, 3.4, 9.0


class AxisArrows(Artist):
    """The arrows of one figure, found again each time it is drawn.

    A side has an arrow if no line of the frame closes it, so a user
    can still change the frame, the scales and the limits.
    """

    def __init__(self) -> None:
        super().__init__()
        self.set_zorder(2.6)
        self.set_clip_on(False)
        # The layout keeps room for the arrows by itself.
        self.set_in_layout(True)

    def _shapes(self) -> list[tuple[np.ndarray, Any]]:
        ax = self.axes
        point = ax.figure.dpi / 72
        found = []
        for name, end, across, axis in (
            ("bottom", "right", 0, ax.xaxis),
            ("left", "top", 1, ax.yaxis),
        ):
            spine = ax.spines[name]
            # On an axis that goes down, as depth, an arrow at the top
            # would show the wrong way. Without ticks, nothing grows.
            if (
                not spine.get_visible()
                or ax.spines[end].get_visible()
                or axis.get_inverted()
                or not len(axis.get_majorticklocs())
            ):
                continue
            spine._adjust_location()
            line = spine.get_transform().transform(
                spine.get_path().vertices
            )
            tip = line[np.argmax(line[:, across])]
            # It ends with the axis, and never touches the title.
            corners = np.tile(tip, (4, 1))
            corners[:, across] += np.array([0, -1, -1, 0]) * (
                _LONG * point
            )
            corners[:, 1 - across] += np.array([0, 1, -1, 0]) * (
                _HALF * point
            )
            found.append((corners, spine.get_edgecolor()))
        return found

    def get_window_extent(
        self, renderer: RendererBase | None = None
    ) -> Bbox:
        shapes = self._shapes()
        if not shapes:
            return Bbox.null()
        corners = np.concatenate([corners for corners, _ in shapes])
        return Bbox([corners.min(axis=0), corners.max(axis=0)])

    def get_tightbbox(
        self, renderer: RendererBase | None = None
    ) -> Bbox | None:
        return self.get_window_extent() if self._shapes() else None

    @allow_rasterization
    def draw(self, renderer: RendererBase) -> None:
        if not self.get_visible() or not self.axes.axison:
            return
        for corners, color in self._shapes():
            pen = renderer.new_gc()
            pen.set_linewidth(0)
            pen.set_foreground(color)
            renderer.draw_path(
                pen, Path(corners), IdentityTransform(), color
            )
            pen.restore()
        self.stale = False


def set_arrows(ax: Axes, shown: bool) -> None:
    """Add the arrows, or remove them."""
    there = [a for a in ax.artists if isinstance(a, AxisArrows)]
    if shown and not there:
        ax.add_artist(AxisArrows())
    if not shown:
        for arrows in there:
            arrows.remove()


def cross_at_zero(ax: Axes) -> None:
    """Make two axes that begin at zero cross there, as a plus sign."""
    width, height = ax.get_window_extent().size * 72 / ax.figure.dpi
    if min(width, height) < 6 * _BEYOND:
        return
    new = [
        _begin(low, high, least, _BEYOND / size)
        for (low, high), least, size in (
            (ax.get_xlim(), ax.dataLim.x0, width),
            (ax.get_ylim(), ax.dataLim.y0, height),
        )
    ]
    if None in new:
        return
    legend = ax.get_legend()
    crossed = ax.spines["left"].get_position() == ("data", 0)
    inside = legend is not None and legend._bbox_to_anchor is None
    if inside and not crossed:
        # A legend in a corner stays inside the two axes.
        size = legend.prop.get_size_in_points()
        legend.borderaxespad += _BEYOND / size
    # With auto=None, a point added later still changes the limits.
    ax.set_xlim(left=new[0], auto=None)
    ax.set_ylim(bottom=new[1], auto=None)
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("data", 0))
    # The numbers stay under the end of the other axis.
    ax.tick_params(which="both", pad=_BEYOND + 3)


def _begin(
    low: float, high: float, least: float, part: float
) -> float | None:
    """Return the new low limit, or None if zero is not the origin."""
    size = high - low
    if not size > 0 or not -0.08 * size <= low <= 1e-9 * size:
        return None
    # An empty figure has an infinite least value.
    if np.isfinite(least) and least < -1e-9 * size:
        return None
    return -part * high / (1 - part)
