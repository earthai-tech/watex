"""Parameter descriptions written once and reused in docstrings.

Use them with :func:`watex.decorators.with_docs`.
"""

from __future__ import annotations

__all__ = ["SHARED_DOCS"]

SHARED_DOCS: dict[str, str] = {
    "data_survey": """
        data : str, path-like or DataFrame
            Field data, or the path of a CSV or Excel file.
        """,
    "columns": """
        columns : dict, optional
            Your column names and the WATex names, for example
            ``{"rho": "resistivity"}``. Common names are found
            automatically.
        """,
    "sheet": """
        sheet : str or int, optional
            Name or position of the Excel sheet. The first one by
            default.
        """,
    "flow_unit": """
        flow_unit : str, default="m3/h"
            Unit of all the flow rates you give and get: ``"m3/s"``,
            ``"m3/h"``, ``"m3/day"``, ``"L/s"`` or ``"L/min"``.
        """,
    "solver": """
        solver : {"watex", "pygimli", "simpeg"}, default="watex"
            Program that computes the voltages. The last two need
            their package: ``pip install "watex[pygimli]"`` or
            ``"watex[simpeg]"``.
        """,
    "verbose": """
        verbose : int, optional
            What ``fit`` shows: 0 for nothing, 1 for a progress bar
            and the result, 2 for each step and each decision, 3 for
            the details. By default, the value of
            :func:`~watex.set_options`, which is 0 at first.
        """,
    "random_state": """
        random_state : int, RandomState instance or None, default=None
            Fix it to get the same result at each run.
        """,
    "levels": """
        levels : array-like, optional
            Limits between the colors. Give the same ones to figures
            that you want to compare.
        """,
    "stations": """
        stations : bool, sequence or mapping, default=False
            Names to write on the ground surface. ``True`` writes S1,
            S2 and so on. Or give one name for each electrode, or the
            position of some places: ``{"BH1": 120}``. If there is no
            room for all the electrodes, some names are skipped.
        """,
    "curve_look": """
        grid : {"dotted", "paper", "gray", "light", "none"} or dict, \
optional
            Grid of the sounding curve. ``"paper"`` is the brown
            logarithmic paper. A dict changes one of them:
            ``{"style": "paper", "minor": "tan"}``. By default, the
            option ``curve_grid`` of :func:`~watex.set_options`.
        shape : {"tall", "equal", "paper", "fill"} or float, optional
            Shape of the curve on two logarithmic axes. ``"tall"``
            draws a decade of resistivity 1.5 times as long as one of
            AB/2, ``"equal"`` as long, ``"paper"`` the same on whole
            decades, and ``"fill"`` takes all the room. A number is
            your own ratio. The results, such as the ohmic area, do
            not depend on it. By default, the option ``curve_shape``
            of :func:`~watex.set_options`.
        axis_color : color or dict, optional
            Color of the axes, or a dict with ``"frame"``, ``"x"`` and
            ``"y"``. By default, the option ``axis_color``.
        """,
    "line_look": """
        smooth : bool or int, default=False
            ``True`` joins the stations with a smooth curve. An odd
            number, such as 3 or 5, averages that many stations
            first. The measured points stay in the figure, and the
            results do not change.
        line_color : color, optional
            Color of the line and its points. By default, the
            option ``line_color``.
        line_style : {"solid", "dashed", "dashdot", "dotted", \
"none"}, default="solid"
            Style of the line. ``"none"`` draws only the points.
        """,
    "profile_scale": """
        yscale : {"linear", "log"}, optional
            Scale of the resistivity. With ``"log"``, the lows of a
            conductive line are easier to see beside high values. The
            results do not change. By default, the option
            ``profile_scale`` of :func:`~watex.set_options`.
        """,
    "axis_color": """
        axis_color : color or dict, optional
            Color of the axes, or a dict with ``"frame"``, ``"x"`` and
            ``"y"``. By default, the option ``axis_color``.
        """,
    "ax": """
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.
        """,
}
