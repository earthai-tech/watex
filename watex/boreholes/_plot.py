"""Draw the log of a borehole, and boreholes along a line."""

from __future__ import annotations

import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.ticker import (
    MaxNLocator,
    MultipleLocator,
    NullFormatter,
)

from ..api.typing import ArrayLike, NDArray
from ..exceptions import ValidationError
from ..plotting import apply_look, data_color, fit_log_axis
from ..plotting._arrows import set_arrows
from ._check import ROUNDED
from ._rocks import HATCHES, Paint

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Width of a column of colors and of a curve, in inches.
_STRIP, _CURVE, _LEGEND = 0.75, 1.7, 1.9
# Lines of the patterns, and limits between the layers.
_MARKS = "#00000055"
_EDGE = "#3a3a3a"
# A layer thinner than this part of the figure has no name in it.
_READABLE = 0.022


class LogStyle(NamedTuple):
    """The choices of the user for a figure."""

    logs: Sequence[tuple[str, str]] = ()
    bars: Sequence[tuple[str, str]] = ()
    cutoffs: Mapping[tuple[str, str], float] = {}
    units: Mapping[str, str] = {}
    widths: Mapping[str, float] = {}
    names: str = "legend"
    limits: tuple[float, float] | None = None
    step: float | None = None
    height: float = 7.0
    title: str | None = None
    vertical: bool = False


def make_axes(
    figure: Figure | None, widths: Sequence[float], height: float
) -> tuple[Figure, list[Axes]]:
    """Return axes side by side, with these widths (inches).

    In a figure of the user, a part that is too wide stays empty.
    """
    total = sum(widths) + 0.9
    count, ratios = len(widths), list(widths)
    if figure is None:
        figure = plt.figure(
            figsize=(total, height), layout="constrained"
        )
    else:
        if figure.get_layout_engine() is None:
            figure.set_layout_engine("constrained")
        free = figure.get_figwidth() - total
        if free > 0.2:
            ratios.append(free)
    grid = figure.add_gridspec(1, len(ratios), width_ratios=ratios)
    return figure, [
        figure.add_subplot(grid[0, i]) for i in range(count)
    ]


def fill_layer(
    ax: Axes,
    box: tuple[float, float, float, float],
    paint: Paint,
    edge: float = 0.4,
) -> None:
    """Draw a layer: its color, its pattern, then its limits."""
    left, top, width, thick = box
    ax.add_patch(
        Rectangle(
            (left, top),
            width,
            thick,
            facecolor=paint.color,
            edgecolor=_MARKS,
            hatch=HATCHES.get(paint.pattern, paint.pattern),
            linewidth=0,
        )
    )
    if edge:
        for depth in (top, top + thick):
            ax.plot(
                [left, left + width],
                [depth, depth],
                color=_EDGE,
                linewidth=edge,
                solid_capstyle="butt",
            )


def draw_log(
    tables: Mapping[str, pd.DataFrame],
    hole: str,
    shown: Sequence[tuple[str, str]],
    paints: Mapping[tuple[str, str], Mapping[str, Paint]],
    length: float,
    style: LogStyle,
    turn: Callable[[ArrayLike], NDArray],
    figure: Figure | None = None,
) -> Figure:
    """Draw columns of a borehole, side by side."""
    first, last = _read_limits(style.limits, length, turn)
    widths = [
        style.widths.get(
            c, _strip_width(c) if (n, c) in paints else _CURVE
        )
        for n, c in shown
    ]
    legend = bool(paints) and style.names != "inside"
    every = [*widths, _LEGEND] if legend else widths
    figure, axes = make_axes(figure, every, style.height)
    figure.get_layout_engine().set(wspace=0.04, w_pad=0.03)
    held = {}
    for ax, (name, column) in zip(axes, shown, strict=False):
        table = tables[name]
        table = table[table["hole"] == hole]
        ax.set_ylim(last, first)
        if (name, column) in paints:
            found = _draw_words(
                *(ax, table, column, paints[name, column]),
                *(turn, (first, last), style.names),
            )
            held[column] = found
        else:
            _draw_curve(
                ax, table, (name, column), style, turn, (first, last)
            )
        words = (name, column) in paints
        _finish(ax, column, style, ax is axes[0], words)
    for ax in axes[1 : len(shown)]:
        ax.tick_params(labelleft=False)
    if legend:
        _add_legend(axes[-1], held)
    title = hole if style.title is None else style.title
    figure.suptitle(title, x=0.01, ha="left", weight="bold")
    set_font(figure)
    return figure


def _strip_width(column: str) -> float:
    """Return a width (inch) that holds the title of a column."""
    longest = max(len(word) for word in re.split(r"[_\s]+", column))
    return max(_STRIP, 0.1 * longest + 0.05)


def set_font(figure: Figure) -> None:
    """Give the letters of WATex to the texts out of the axes."""
    from ..plotting._frame import current_look, families

    texts = list(figure.texts)
    if figure._suptitle is not None:
        texts.append(figure._suptitle)
    for ax in figure.axes:
        texts += ax.texts
        if ax.get_legend() is not None:
            texts += ax.get_legend().get_texts()
    for text in texts:
        text.set_fontfamily(families(current_look()))


def _read_limits(
    limits: tuple[float, float] | None,
    length: float,
    turn: Callable[[ArrayLike], NDArray],
) -> tuple[float, float]:
    if limits is None:
        return 0.0, float(turn([length])[0])
    try:
        first, last = (float(v) for v in limits)
    except (TypeError, ValueError):
        raise ValidationError(
            "`limits` needs the first and the last depth: (0, 60)."
        ) from None
    if not 0 <= first < last:
        raise ValidationError(
            "`limits` needs two depths of 0 or more, the first one "
            f"above the last. Got {limits!r}."
        )
    return first, last


def _write_title(name: str) -> str:
    return "RQD" if name == "rqd" else name[:1].upper() + name[1:]


def _finish(
    ax: Axes, column: str, style: LogStyle, left: bool, words: bool
) -> None:
    unit = style.units.get(column)
    name = str(column).replace("_", " ")
    name = textwrap.fill(
        _write_title(name),
        9 if words else 18,
        break_long_words=False,
    )
    ax.set_title(
        name + (f"\n({unit})" if unit else ""), fontsize="medium"
    )
    if left:
        down = "Vertical depth" if style.vertical else "Depth"
        ax.set_ylabel(f"{down} (m)")
    ax.yaxis.set_major_locator(
        MaxNLocator(10, steps=[1, 2, 5, 10])
        if style.step is None
        else MultipleLocator(style.step)
    )
    apply_look(ax)
    set_arrows(ax, False)
    ax.spines[:].set_visible(True)
    ax.tick_params(axis="y", right=False)


def _draw_words(
    ax: Axes,
    table: pd.DataFrame,
    column: str,
    paints: Mapping[str, Paint],
    turn: Callable[[ArrayLike], NDArray],
    limits: tuple[float, float],
    names: str,
) -> dict[str, Paint]:
    """Draw layers, and return those that can be seen."""
    table = table[table[column].notna()]
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    if "depth" in table:
        found = {}
        for at, word in zip(
            turn(table["depth"]), table[column], strict=True
        ):
            if limits[0] <= at <= limits[1]:
                ax.plot(
                    *(0.5, at, "o"),
                    color=paints[word].color,
                    markeredgecolor=_EDGE,
                    clip_on=False,
                )
                found[word] = paints[word]
        return found
    start, end = turn(table["from"]), turn(table["to"])
    words = table[column].to_numpy()
    # Layers of the same word that touch are drawn as one.
    new = np.ones(len(words), dtype=bool)
    new[1:] = (words[1:] != words[:-1]) | (
        start[1:] > end[:-1] + ROUNDED
    )
    first = np.flatnonzero(new)
    last = np.append(first[1:], len(words)) - 1
    found = {}
    tall = limits[1] - limits[0]
    for i, j in zip(first, last, strict=True):
        top, bottom = max(start[i], limits[0]), min(end[j], limits[1])
        if bottom <= top:
            continue
        word = words[i]
        found[word] = paints[word]
        thick = bottom - top
        # Many thin layers would be only their black limits.
        edge = 0.4 if thick > 0.004 * tall else 0.0
        fill_layer(ax, (0, top, 1, thick), paints[word], edge)
        if names != "legend" and thick > _READABLE * tall:
            ax.text(
                *(0.5, (top + bottom) / 2, word),
                ha="center",
                va="center",
                fontsize="x-small",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.75,
                    "linewidth": 0,
                    "pad": 1,
                },
            )
    return found


def _draw_curve(
    ax: Axes,
    table: pd.DataFrame,
    key: tuple[str, str],
    style: LogStyle,
    turn: Callable[[ArrayLike], NDArray],
    limits: tuple[float, float],
) -> None:
    values = table[key[1]].to_numpy(float)
    color = data_color()
    layers = "from" in table
    if layers:
        start, end = turn(table["from"]), turn(table["to"])
    else:
        start = end = turn(table["depth"])
    seen = (end >= limits[0]) & (start <= limits[1])
    log = key in style.logs
    good = np.isfinite(values) & seen
    if log:
        good &= values > 0
        ax.set_xscale("log")
    if not good.any():
        ax.set_xticks([])
        ax.text(0.5, 0.5, "no value", transform=ax.transAxes)
        ax.texts[-1].set(ha="center", rotation=90, color="0.5")
        return
    least = values[good].min() if log else min(0, values[good].min())
    if not log and least == 0 and values[good].min() > 0:
        # A curve far from zero is easier to read without it.
        if np.ptp(values[good]) < 0.5 * values[good].max():
            least = values[good].min() - 0.05 * np.ptp(values[good])
    most = values[good].max()
    if log:
        fit_log_axis(ax.xaxis, values[good])
        least, most = ax.get_xlim()
        ax.xaxis.set_major_formatter("{x:g}")
        if most > 10 * least:
            # The column is narrow: only the powers of ten.
            ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xlim(least, most + 0.06 * ((most - least) or 1))
        ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.grid(color="0.75", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)
    cutoff = style.cutoffs.get(key)
    if layers:
        shown = np.where(good, values, np.nan)
        if key in style.bars:
            rich = shown >= (np.inf if cutoff is None else cutoff)
            ax.barh(
                *(start, shown - least, end - start),
                left=least,
                align="edge",
                color=np.where(rich, "#c8452d", color),
                linewidth=0,
            )
        x = np.repeat(shown, 2)
        y = np.column_stack([start, end]).ravel()
        # Without a sample between two layers, the curve stops.
        hole = np.flatnonzero(start[1:] > end[:-1] + ROUNDED) + 1
        x = np.insert(x, 2 * hole, np.nan)
        y = np.insert(y, 2 * hole, np.nan)
    else:
        x, y = np.where(good, values, np.nan), start
    if key not in style.bars or not layers:
        ax.plot(x, y, color=color, linewidth=1.0)
        if cutoff is not None:
            ax.fill_betweenx(
                *(y, cutoff, np.where(x > cutoff, x, np.nan)),
                color="#c8452d",
                alpha=0.55,
                linewidth=0,
            )
    if cutoff is not None:
        ax.axvline(cutoff, color="#c8452d", linewidth=0.9, ls="--")


def _add_legend(
    ax: Axes, held: Mapping[str, Mapping[str, Paint]]
) -> None:
    ax.set_axis_off()
    handles, labels, titles = [], [], []
    for column, paints in held.items():
        titles.append(len(labels))
        handles.append(Patch(alpha=0))
        name = str(column).replace("_", " ")
        labels.append(_write_title(name))
        for word, paint in paints.items():
            handles.append(show_paint(paint))
            labels.append(str(word))
    if not labels:
        return
    legend = ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0, 1),
        frameon=False,
        fontsize="small",
        handlelength=2.0,
        handleheight=1.3,
        borderaxespad=0,
    )
    for i in titles:
        legend.get_texts()[i].set_weight("bold")


def show_paint(paint: Paint) -> Patch:
    """Return the box of a rock for a legend."""
    return Patch(
        facecolor=paint.color,
        edgecolor=_MARKS,
        hatch=HATCHES.get(paint.pattern, paint.pattern),
        linewidth=0,
    )


class Trace(NamedTuple):
    """A borehole on a section."""

    hole: str
    x: NDArray
    level: NDArray
    layers: list[tuple[NDArray, NDArray, Any]]


def draw_along(
    traces: Sequence[Trace],
    paints: Mapping[str, Paint],
    *,
    title: str,
    width: float | None,
    stretch: float | None,
    flat: bool,
    ax: Axes | None,
) -> Axes:
    """Draw boreholes along a line, with their layers."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    every = np.concatenate([t.x for t in traces])
    level = np.concatenate([t.level for t in traces])
    span = max(np.ptp(every), 0.3 * np.ptp(level), 1.0)
    if width is None:
        width = 0.03 * span
    ax.set_xlim(every.min() - 0.08 * span, every.max() + 0.08 * span)
    tall = np.ptp(level) or 1.0
    ax.set_ylim(level.min() - 0.04 * tall, level.max() + 0.12 * tall)
    if stretch is not None:
        ax.set_aspect(stretch)
    found = {}
    for trace in traces:
        for x, y, word in trace.layers:
            corners = np.vstack(
                [
                    np.column_stack([x - width / 2, y]),
                    np.column_stack([x + width / 2, y])[::-1],
                ]
            )
            paint = paints[word]
            found[word] = paint
            ax.add_patch(
                Polygon(
                    corners,
                    facecolor=paint.color,
                    edgecolor=_MARKS,
                    hatch=HATCHES.get(paint.pattern, paint.pattern),
                    linewidth=0,
                )
            )
        edge = {"color": _EDGE, "linewidth": 0.8}
        for side in (-width / 2, width / 2):
            ax.plot(trace.x + side, trace.level, **edge)
        ax.annotate(
            trace.hole,
            (trace.x[0], trace.level[0]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize="small",
            weight="bold",
        )
    order = np.argsort([t.x[0] for t in traces])
    ax.plot(
        [traces[i].x[0] for i in order],
        [traces[i].level[0] for i in order],
        color="0.35",
        linewidth=0.9,
        zorder=0,
    )
    ax.set_xlabel("Distance along the line (m)")
    ax.set_ylabel("Depth (m)" if flat else "Elevation (m)")
    if flat:
        ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
    ax.set_title(title, loc="left")
    names = [w for w in paints if w in found]
    ax.legend(
        [show_paint(found[w]) for w in names],
        names,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        frameon=False,
        fontsize="small",
        handlelength=2.0,
        handleheight=1.3,
        borderaxespad=0,
    )
    apply_look(ax)
    set_arrows(ax, False)
    return ax
