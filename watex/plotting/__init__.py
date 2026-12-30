"""Colors, axes and sections shared by all the figures."""

from ._depths import draw_depths
from ._frame import apply_look, draw_fit, points_style
from ._grid import plain_axes, style_axes
from ._look import set_plot_style
from ._map import plot_map
from ._profiles import plot_profiles
from ._section import (
    above_ground,
    draw_contours,
    draw_scale,
    plot_section,
    section_colors,
    section_levels,
    station_names,
)
from ._site import draw_site
from ._style import (
    FORBIDDEN,
    MARK,
    SECTION,
    curve_size,
    data_color,
    fit_log_axis,
    fit_profile_axis,
    new_axes,
    shape_curve,
    show_whole,
    tidy,
)

__all__ = [
    "FORBIDDEN",
    "MARK",
    "SECTION",
    "above_ground",
    "apply_look",
    "curve_size",
    "data_color",
    "draw_contours",
    "draw_depths",
    "draw_fit",
    "draw_scale",
    "draw_site",
    "fit_log_axis",
    "fit_profile_axis",
    "new_axes",
    "plain_axes",
    "plot_map",
    "plot_profiles",
    "plot_section",
    "points_style",
    "section_colors",
    "section_levels",
    "set_plot_style",
    "shape_curve",
    "show_whole",
    "station_names",
    "style_axes",
    "tidy",
]
