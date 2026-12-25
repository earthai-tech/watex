"""Colors, axes and sections shared by all the figures."""

from ._grid import style_axes
from ._look import set_plot_style
from ._map import plot_map
from ._section import (
    above_ground,
    draw_contours,
    draw_scale,
    plot_section,
    section_colors,
    section_levels,
    station_names,
)
from ._style import (
    DATA,
    FORBIDDEN,
    MARK,
    SECTION,
    fit_log_axis,
    new_axes,
    tidy,
)

__all__ = [
    "DATA",
    "FORBIDDEN",
    "MARK",
    "SECTION",
    "above_ground",
    "draw_contours",
    "draw_scale",
    "fit_log_axis",
    "new_axes",
    "plot_map",
    "plot_section",
    "section_colors",
    "section_levels",
    "set_plot_style",
    "station_names",
    "style_axes",
    "tidy",
]
