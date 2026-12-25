"""Look of the figures: one set of options for all of them."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib import dates as mdates
from matplotlib import ticker
from matplotlib.figure import FigureBase
from matplotlib.transforms import ScaledTranslation

from ..api._look import LINE_COLOR
from ..compat.sklearn import (
    POSITIVE,
    YES_NO,
    StrOptions,
    check_params,
    closest,
)
from ..exceptions import ValidationError
from ._frame import apply_look, current_look, families
from ._french import FRENCH, FRENCH_MONTHS, FRENCH_NAMES
from ._style import fit_log_axis

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

INK, QUIET = "#222222", "#6b7280"
_MAJOR, _MINOR = "#d9dde3", "#edf0f3"

#: What a color stands for, in every figure.
COLORS = {
    "water": "#2a7de1",
    "matter": "#9a5b13",
    "flux": "#00796b",
    "estimated": "#f0a020",
    "outlet": INK,
    "limit": "#c0392b",
    "none": "#9aa1ab",
}

#: Colors of the names, in this order: neighbours stay different for
#: readers who do not see red or green.
PALETTE = (
    LINE_COLOR,
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
)

_RULES: dict[str, list[Any]] = {
    "title": [str, *YES_NO, None],
    "language": [StrOptions(("en", "fr"))],
    "size": [tuple, list, None],
    "font_size": POSITIVE,
    "line_width": POSITIVE,
    "colors": [Mapping, None],
    "labels": [Mapping, None],
    "legend": [StrOptions(("below", "right", "inside", "none"))],
    "grid": [StrOptions(("full", "light", "none"))],
    "frame": [StrOptions(("auto", "open", "box"))],
    "scale": [StrOptions(("auto", "log", "linear"))],
    "date_format": [str, None],
    "numbers": YES_NO,
    "notes": YES_NO,
    "letters": YES_NO,
    "figure": [FigureBase, None],
}


@dataclasses.dataclass(frozen=True)
class Look:
    """Options that every figure of the rivers understands."""

    title: str | bool | None = None
    language: str = "en"
    size: tuple[float, float] | None = None
    font_size: float = 10.0
    line_width: float = 1.4
    colors: Mapping[str, str] | None = None
    labels: Mapping[str, str] | None = None
    legend: str = "below"
    grid: str = "full"
    frame: str = "auto"
    scale: str = "auto"
    date_format: str | None = None
    numbers: bool = True
    notes: bool = True
    letters: bool = False
    #: Empty figure to fill, for programs with their own windows.
    figure: FigureBase | None = None

    # -- texts ---------------------------------------------------

    def say(self, text: str, **values: Any) -> str:
        """Return a text in the language, or as the user wrote it."""
        own = self.labels or {}
        if text in own:
            text = own[text]
        elif self.language == "fr":
            text = FRENCH[text]
        return text.format(**values) if values else text

    def name(self, text: str) -> str:
        """Return the name of a station, substance or month."""
        own = self.labels or {}
        if text in own:
            return own[text]
        if self.language == "fr":
            return FRENCH_NAMES.get(text, text)
        return text

    def heading(self, text: str) -> str:
        """Return the title of the figure."""
        if self.title is False:
            return ""
        return self.title if isinstance(self.title, str) else text

    # -- colors --------------------------------------------------

    def color(self, role: str) -> str:
        return (self.colors or {}).get(role, COLORS[role])

    def color_of(
        self, names: list[str], palette: tuple[str, ...] = PALETTE
    ) -> dict[str, str]:
        """Give each name its color. The user can choose some."""
        own = self.colors or {}
        return {
            n: own.get(n, palette[k % len(palette)])
            for k, n in enumerate(names)
        }

    # -- figures -------------------------------------------------

    @contextmanager
    def drawing(self) -> Iterator[Look]:
        """Use the size of the text while a figure is made."""
        size = self.font_size
        shared = current_look()
        letters = {}
        if shared["font"] is not None:
            letters["font.family"] = families(shared)
        with plt.rc_context(
            {
                **letters,
                "font.size": size,
                "axes.titlesize": size * 1.1,
                "axes.labelsize": size,
                "xtick.labelsize": size * 0.9,
                "ytick.labelsize": size * 0.9,
                "legend.fontsize": size * 0.9,
                "axes.edgecolor": "#8a919c",
                "axes.linewidth": 0.9,
                "xtick.color": "#4b5563",
                "ytick.color": "#4b5563",
                "axes.labelcolor": INK,
                "hatch.linewidth": 0.8,
            }
        ):
            yield self

    def stack(
        self,
        ratios: tuple[float, ...],
        size: tuple[float, float],
        **options: Any,
    ) -> tuple[Figure, list[Axes]]:
        """Return a figure with axes under each other."""
        figure, axes = self.panels(
            len(ratios), 1, size, height_ratios=ratios, **options
        )
        return figure, list(axes[:, 0])

    def panels(
        self,
        rows: int,
        columns: int,
        size: tuple[float, float],
        **options: Any,
    ) -> tuple[Any, Any]:
        """Return the axes of a new figure, or of that of the user."""
        figure = self.figure
        if figure is None:
            figure = plt.figure(
                figsize=self.size or size, layout="constrained"
            )
        axes = figure.subplots(rows, columns, squeeze=False, **options)
        return figure, axes

    def one(self, ax: Axes | None, size: tuple[float, float]) -> Axes:
        return self.stack((1,), size)[1][0] if ax is None else ax

    def values(self, axis: Any, values: Any) -> None:
        """Choose the scale of an axis from its values."""
        values = np.asarray(values, dtype=float)
        good = values[np.isfinite(values) & (values > 0)]
        log = self.scale == "log" or (
            self.scale == "auto"
            and good.size
            and good.max() / np.median(good) > 8
        )
        if log and good.size:
            fit_log_axis(axis, good)
        elif good.size:
            axis.axes.set(
                **{f"{axis.axis_name}lim": (0, 1.08 * good.max())}
            )

    def finish(
        self,
        ax: Axes,
        title: str = "",
        *,
        legend: bool = True,
        grid: str = "both",
        drop: float = 40,
        columns: int = 5,
        handles: list[Any] | None = None,
    ) -> Axes:
        """Add the title, the grid, the frame and the legend."""
        if title:
            ax.set_title(title, loc="left", color=INK)
        if self.grid != "none":
            ax.grid(axis=grid, which="major", color=_MAJOR, lw=0.8)
            if self.grid == "full":
                for axis in (ax.xaxis, ax.yaxis):
                    if (
                        axis.get_scale() == "linear"
                        and grid in ("both", axis.axis_name)
                        and not isinstance(
                            axis.get_major_locator(),
                            (
                                ticker.FixedLocator,
                                mdates.DateLocator,
                            ),
                        )
                    ):
                        axis.set_minor_locator(
                            ticker.AutoMinorLocator()
                        )
                ax.grid(axis=grid, which="minor", color=_MINOR, lw=0.6)
        ax.set_axisbelow(True)
        boxed = self.frame == "box"
        ax.spines[["top", "right"]].set_visible(boxed)
        if boxed:
            ax.tick_params(
                which="both", direction="in", top=True, right=True
            )
        if legend and self.legend != "none":
            self._add_legend(ax, handles, drop, columns)
        return apply_look(ax, frame=self.frame == "auto", grid=False)

    def _add_legend(
        self,
        ax: Axes,
        handles: list[Any] | None,
        drop: float,
        columns: int,
    ) -> None:
        if handles is None:
            handles = ax.get_legend_handles_labels()[0]
        if not handles:
            return
        options: dict[str, Any] = {"loc": "best", "framealpha": 0.9}
        if self.legend != "inside":
            # A distance in points fits a figure of any size.
            right = self.legend == "right"
            shift = ScaledTranslation(
                (10 if right else 0) / 72,
                (0 if right else -drop * self.font_size / 10) / 72,
                ax.figure.dpi_scale_trans,
            )
            options = {
                "loc": "upper left",
                "bbox_to_anchor": (1, 1) if right else (0, 0),
                "bbox_transform": ax.transAxes + shift,
                "ncols": 1 if right else columns,
                "frameon": False,
                "borderaxespad": 0,
                "handlelength": 1.6,
                "columnspacing": 1.4,
            }
        ax.legend(handles=handles, **options)

    def dates(self, ax: Axes) -> None:
        """Write the dates of an axis."""
        place = mdates.AutoDateLocator(minticks=4, maxticks=10)
        ax.xaxis.set_major_locator(place)
        if self.date_format:
            shape = mdates.DateFormatter(self.date_format)
        elif self.language == "fr":
            shape = _FrenchDates(place)
        else:
            shape = mdates.ConciseDateFormatter(place)
        ax.xaxis.set_major_formatter(shape)

    def note(
        self, ax: Axes, text: str, place: str = "upper left"
    ) -> None:
        """Write the main numbers in a corner of the axes."""
        if not self.notes:
            return
        down, side = place.split()
        ax.annotate(
            text,
            (float(side == "right"), float(down == "upper")),
            xycoords="axes fraction",
            xytext=(
                -9 if side == "right" else 9,
                -9 if down == "upper" else 9,
            ),
            textcoords="offset points",
            ha=side,
            va="top" if down == "upper" else "bottom",
            fontsize=self.font_size * 0.9,
            color=INK,
            linespacing=1.45,
            zorder=8,
            bbox={
                "boxstyle": "round,pad=0.45",
                "fc": "white",
                "ec": _MAJOR,
                "alpha": 0.92,
            },
        )

    def mark(self, axes: Any) -> None:
        """Write (a), (b), (c) on the panels."""
        if not self.letters:
            return
        for k, ax in enumerate(np.ravel(axes)):
            ax.annotate(
                f"({chr(97 + k)})",
                (1, 1),
                xycoords="axes fraction",
                xytext=(0, 4),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontweight="bold",
                color=INK,
            )


class _FrenchDates(mdates.ConciseDateFormatter):
    """Dates with French months. The computer may not have them."""

    def format_ticks(self, values: Any) -> list[str]:
        return [self._read(t) for t in super().format_ticks(values)]

    def get_offset(self) -> str:
        return self._read(super().get_offset())

    @staticmethod
    def _read(text: str) -> str:
        return re.sub(
            r"[A-Z][a-z]{2}",
            lambda m: FRENCH_MONTHS.get(m[0], m[0]),
            text,
        )


_OPTIONS = tuple(f.name for f in dataclasses.fields(Look))
_default = Look()


def set_plot_style(**options: Any) -> None:
    """Choose the look of all the next figures about rivers.

    The same options go to the ``plot`` of one figure, where they win
    over these ones. Without any option, the first look comes back.

    Parameters
    ----------
    title : str or bool, optional
        Your own title, or ``False`` for no title.
    language : {"en", "fr"}, default="en"
        Language of the texts, months and common substances.
    size : tuple of float, optional
        Width and height of the figure, in inches.
    font_size : float, default=10
    line_width : float, default=1.4
    colors : dict, optional
        A color for ``"water"``, ``"matter"``, ``"flux"``,
        ``"estimated"``, ``"outlet"``, ``"limit"`` or ``"none"``, or
        for the name of a station, a substance or a method.
    labels : dict, optional
        Your own words for any text of the figure, such as
        ``{"Flow": "Discharge"}``.
    legend : {"below", "right", "inside", "none"}, default="below"
    grid : {"full", "light", "none"}, default="full"
        ``"full"`` also draws the minor lines.
    frame : {"auto", "open", "box"}, default="auto"
        ``"box"`` closes the axes, as many journals do. ``"auto"``
        follows the option ``look`` of :func:`~watex.set_options`.
    scale : {"auto", "log", "linear"}, default="auto"
        Scale of the concentrations and fluxes.
    date_format : str, optional
        Such as ``"%d/%m/%Y"``.
    numbers : bool, default=True
        Write the values on the bars.
    notes : bool, default=True
        Write the equations, scores and floods.
    letters : bool, default=False
        Write (a), (b), (c) on the panels.

    Examples
    --------
    >>> import watex as wx
    >>> wx.set_plot_style(language="fr", frame="box")
    >>> wx.set_plot_style()
    """
    if "figure" in options:
        raise ValidationError(
            "`figure` is for one figure: give it to `plot`."
        )
    global _default
    _default = _read(Look(), options)


def read_look(options: Mapping[str, Any]) -> Look:
    """Return the look of one figure."""
    return _read(_default, options)


def _read(start: Look, options: Mapping[str, Any]) -> Look:
    for name in options:
        if name not in _OPTIONS:
            raise ValidationError(
                f"`{name}` is not an option of this figure. The look "
                f"has {', '.join(_OPTIONS)}."
                f"{closest(name, _OPTIONS)}"
            )
    check_params(_RULES, options)
    options = dict(options)
    size = options.get("size")
    if size is not None:
        good = len(size) == 2 and all(
            isinstance(v, (int, float)) and v > 0 for v in size
        )
        if not good:
            raise ValidationError(
                "`size` must be a width and a height in inches, such "
                f"as (10, 6), got {size!r}."
            )
    for name, color in (options.get("colors") or {}).items():
        if not mcolors.is_color_like(color):
            raise ValidationError(
                f"`colors` gives {color!r} to {name!r}, which is not "
                "a color. Write a name such as 'navy', or '#1f77b4'."
            )
    return dataclasses.replace(start, **options)
