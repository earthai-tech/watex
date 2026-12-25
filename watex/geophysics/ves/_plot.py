from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ...api._grid import read_grid
from ...api.options import get_options
from ...exceptions import ValidationError
from ...plotting import (
    FORBIDDEN,
    MARK,
    curve_size,
    data_color,
    fit_log_axis,
    new_axes,
    plain_axes,
    points_style,
    shape_curve,
    show_whole,
    style_axes,
    tidy,
)
from ...utils.validation import check_option, short

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ._reading import SoundingInterpretation
    from ._sounding import VerticalSounding

_OTHER = "#2f8f83"
_POINTS = {
    "marker": "o",
    "markersize": 6.5,
    "markeredgecolor": "white",
    "markeredgewidth": 0.6,
}
_ALL = ("curve", "model", "ground")
# Width of each view in a figure with several of them (inches).
_WIDTHS = {
    "curve": 6.4,
    "model": 3.4,
    "smooth": 3.4,
    "ground": 2.6,
    "conductance": 2.9,
}
_TALL = 5.6
# Color and signs of each ground.
_GROUNDS = {
    "Soil": ("#c9b18a", ".."),
    "Clay": ("#b9886a", "--"),
    "Sand and clay": ("#dcbf86", "-."),
    "Sand and gravel": ("#f4dc9a", "oo"),
    "Hardpan or dry ground": ("#d08a5b", "||"),
    "Fractured rock": ("#a9c6d8", "xx"),
    "Slightly weathered rock": ("#c2c7cf", "//"),
    "Fresh rock": ("#a3a9b3", "++"),
}
_COLORS = ("#dcbf86", "#a9c6d8", "#d08a5b", "#b7cfa2", "#c2b5d6")
_SIGNS = ("..", "--", "//", "xx", "oo", "||")


def draw_views(
    model: VerticalSounding,
    kind: str | Sequence[str],
    ax: Any,
    xscale: str,
    grid: str | Mapping[str, Any] | None,
    axis_color: str | Mapping[str, str] | None,
    shape: str | float | None = None,
    reading: SoundingInterpretation | None = None,
) -> Axes | Figure:
    """Draw one view, or several in one figure."""
    kinds = list(_ALL) if kind == "all" else kind
    alone = isinstance(kinds, str)
    kinds = [kinds] if alone else list(kinds)
    if not kinds:
        raise ValidationError("`kind` is empty. Name a view.")
    for name in kinds:
        check_option(name, _DRAW, "kind")
    if ax is None and not alone:
        figure, axes = plt.subplots(
            1,
            len(kinds),
            figsize=(sum(_WIDTHS[k] for k in kinds), _TALL),
            width_ratios=[_WIDTHS[k] for k in kinds],
            layout="constrained",
            squeeze=False,
        )
        axes = list(axes[0])
    elif ax is None:
        size = (4.4, 5.8)
        if kinds == ["curve"]:
            size = curve_size(xscale, shape)
        axes = [new_axes(None, size)]
    else:
        axes = list(np.ravel(ax))
        if len(axes) != len(kinds):
            raise ValidationError(
                f"`ax` has {len(axes)} axes for {len(kinds)} view(s)."
            )
    if "ground" in kinds and reading is None:
        reading = model.interpret()
    chosen = get_options()["curve_grid"] if grid is None else grid
    color = read_grid(chosen).get("layers", MARK)
    for name, one in zip(kinds, axes, strict=True):
        if name == "curve":
            _draw_curve(model, one, xscale, shape, color)
        else:
            _DRAW[name](model, one, xscale, reading, color)
        if name == "curve":
            style_axes(one, grid, axis_color)
            continue
        # The grid of the curve is only for the curve.
        plain_axes(
            one,
            "none" if name == "ground" else "light",
            axis_color,
            kind="log" if name == "ground" else "open",
        )
        one.grid(False, which="minor")
    if alone:
        return axes[0]
    depths = [
        a for a, k in zip(axes, kinds, strict=True) if k != "curve"
    ]
    for one in depths[1:]:
        one.set_ylabel("")
    return axes[0].figure


def _draw_curve(
    model: VerticalSounding,
    ax: Axes,
    xscale: str,
    shape: str | float | None,
    color: str,
) -> None:
    ax.set_xscale(xscale)
    spacing = model._curve.index.to_numpy()
    curve = model._curve.to_numpy()

    points = ax.plot(
        spacing,
        curve,
        linestyle="none",
        label="Measured",
        zorder=4,
        **points_style({**_POINTS, "color": data_color()}),
    )
    values = [curve]
    observed, ab2, _, shift, kept = model._used
    out = ~kept
    if out.any():
        spikes = np.exp(observed - shift)[out]
        values.append(spikes)
        points += ax.plot(
            ab2[out],
            spikes,
            linestyle="none",
            marker="o",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor=data_color(),
            markeredgewidth=1.4,
            label="Counts less",
            zorder=4,
        )
    first, last = ab2.min(), ab2.max()
    smooth = np.geomspace(first, last, 100)
    ax.plot(
        smooth,
        model.predict(smooth),
        color=data_color(),
        linewidth=2.2,
        label=f"Model, {model.misfit_:.1f}% misfit",
    )
    show_whole(*points)
    # The layers, with depth on the same axis as AB/2.
    end = max([last, *model.depth_]) * 1.1
    edges = np.array([0.0, *model.depth_, end])
    layers = ax.stairs(
        model.resistivity_,
        edges,
        baseline=None,
        color=color,
        linewidth=2,
        label="Layers",
        zorder=3,
    )
    values.append(model.predict(smooth))
    if np.isfinite(model.ohmic_ratio_):
        start = model.search_depth
        x = np.geomspace(start, spacing[-1], 100)
        y = np.exp(
            np.interp(np.log(x), np.log(spacing), np.log(curve))
        )
        line = y[0] * x / start
        values.append(line)
        ax.plot(
            x,
            line,
            color=FORBIDDEN,
            linestyle="--",
            linewidth=1.8,
            label="Resistive basement",
        )
        ax.fill_between(
            x,
            y,
            line,
            where=line > y,
            interpolate=True,
            color=FORBIDDEN,
            alpha=0.22,
            linewidth=0,
            label="Ohmic area",
        )
    if xscale == "linear":
        values.append(model.resistivity_)
        ax.set_xlim(left=0, right=1.04 * end)
        fit_log_axis(ax.yaxis, np.concatenate(values))
    else:
        # The axis begins with the measurements, as they are read.
        ends = [first, last]
        shape_curve(ax, ends, np.concatenate(values), shape)
        start = ax.get_xlim()[0]
        seen = edges[1:] > start
        values.append(model.resistivity_[seen])
        shape_curve(ax, ends, np.concatenate(values), shape)
        layers.set_data(
            model.resistivity_[seen], [start, *edges[1:][seen]]
        )
        if not seen.all():
            hidden = [short(d) for d in edges[1:][~seen]]
            word = "limits" if len(hidden) > 1 else "limit"
            layers.set_label(
                f"Layers, first {word} at {' and '.join(hidden)} m"
            )
    ax.set_xlabel("AB/2, or depth of the layers (m)")
    ax.set_ylabel("Resistivity (ohm.m)")
    count = len(model.resistivity_)
    title = f"{count} layers" if count > 1 else "1 layer"
    if np.isfinite(model.ohmic_ratio_):
        title += f", ohmic ratio {model.ohmic_ratio_:.2f}"
    # The curve is narrow on two logarithmic axes.
    columns = 4 if xscale == "linear" else 2
    tidy(
        ax,
        title,
        below=-0.27,
        full=True,
        columns=columns,
        look=False,
    )


def _bottom(model: VerticalSounding) -> float:
    """Return the depth where the drawings of the ground end."""
    reached = 0.4 * model.data_["ab2"].max()
    if len(model.depth_):
        reached = max(reached, 1.35 * model.depth_[-1])
    return float(reached)


def _steps(
    rho: np.ndarray, depth: np.ndarray, bottom: float
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.concatenate([[0], depth, [max(bottom, *depth, 0)]])
    return np.repeat(rho, 2), np.repeat(edges, 2)[1:-1]


def _depth_axis(ax: Axes, bottom: float) -> None:
    ax.set_ylim(bottom, 0)
    ax.set_ylabel("Depth (m)")


def _legend(ax: Axes, **options: Any) -> None:
    ax.legend(
        fontsize="small",
        framealpha=0.95,
        edgecolor="none",
        **{"loc": "best", **options},
    )


def _draw_model(
    model: VerticalSounding, ax: Axes, _: str, __: Any, color: str
) -> None:
    """The layers and the other models that fit the data."""
    n = len(model.resistivity_)
    bottom = _bottom(model)
    others = model.equivalents().to_numpy()
    for i, row in enumerate(others):
        rho, thick = row[:n], row[n:-1]
        ax.plot(
            *_steps(rho, np.cumsum(thick), bottom),
            color=_OTHER,
            linewidth=0.8,
            linestyle="--",
            alpha=0.75,
            label=None if i else "Equivalent",
        )
    ax.plot(
        *_steps(model.resistivity_, model.depth_, bottom),
        color=color,
        linewidth=2.4,
        label="Layers",
        zorder=3,
    )
    fit_log_axis(
        ax.xaxis, np.append(others[:, :n], model.resistivity_)
    )
    _finish_model(ax, bottom, "Equivalent models")


def _draw_smooth(
    model: VerticalSounding, ax: Axes, _: str, __: Any, color: str
) -> None:
    """The layers over the smoothest ground."""
    bottom = _bottom(model)
    smooth = model.smooth()
    rho = smooth["resistivity"].to_numpy()
    ax.plot(
        *_steps(rho, smooth["bottom"].to_numpy()[:-1], bottom),
        color=_OTHER,
        linewidth=1.8,
        label=f"Smooth, {smooth.attrs['misfit']:.1f}%",
    )
    ax.plot(
        *_steps(model.resistivity_, model.depth_, bottom),
        color=color,
        linewidth=2.4,
        label=f"Layers, {model.misfit_:.1f}%",
        zorder=3,
    )
    fit_log_axis(ax.xaxis, np.append(rho, model.resistivity_))
    _finish_model(ax, bottom, "Smooth model")


def _finish_model(ax: Axes, bottom: float, title: str) -> None:
    _depth_axis(ax, bottom)
    ax.set_xlabel("Resistivity (ohm.m)")
    ax.set_title(title, loc="left")
    _legend(ax)


def _draw_conductance(
    model: VerticalSounding, ax: Axes, _: str, __: Any, color: str
) -> None:
    """Sum of thickness / resistivity: clay is a gentle slope."""
    bottom = _bottom(model)
    edges = np.concatenate([[0], model.depth_, [bottom]])
    total = np.append(
        0, np.cumsum(np.diff(edges) / model.resistivity_)
    )
    ax.plot(
        total,
        edges,
        color=color,
        linewidth=2.2,
        marker="o",
        markevery=list(range(1, len(edges) - 1)) or [0],
        markersize=5,
    )
    ax.set_xlim(left=0)
    _depth_axis(ax, bottom)
    ax.set_xlabel("Cumulative conductance (S)")
    ax.set_title("Conductance", loc="left")


def draw_ground(
    model: VerticalSounding,
    ax: Axes,
    _scale: str,
    reading: SoundingInterpretation,
    _: str,
) -> None:
    """The column of the ground, with its names and depths."""
    bottom = _bottom(model)
    looks = _looks(reading)
    sure = False
    with plt.rc_context({"hatch.linewidth": 0.7}):
        for _, row in reading.layers.iterrows():
            top, end = row["top"], min(row["bottom"], bottom)
            fill, signs = looks[row["ground"]]
            ax.fill_between(
                [0, 1],
                top,
                end,
                facecolor=fill,
                edgecolor="#4d4d4d",
                hatch=signs,
                linewidth=1.0,
            )
            if end - top > 0.05 * bottom:
                ax.text(
                    0.5,
                    (top + end) / 2,
                    f"{short(row['resistivity'])} ohm.m",
                    ha="center",
                    va="center",
                    fontsize="small",
                    bbox={
                        "fc": "white",
                        "ec": "none",
                        "alpha": 0.88,
                        "pad": 2,
                    },
                )
            gap = row["bottom_high"] - row["bottom_low"]
            if gap > 0.03 * bottom:
                sure = True
                ax.plot(
                    [0.9, 0.9],
                    [row["bottom_low"], row["bottom_high"]],
                    color="black",
                    linewidth=1.6,
                    marker="_",
                    markersize=8,
                )
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    _depth_axis(ax, bottom)
    ax.set_title("Ground", loc="left")
    names = list(dict.fromkeys(reading.layers["ground"]))
    handles = [
        Patch(
            facecolor=looks[n][0],
            hatch=looks[n][1],
            edgecolor="#4d4d4d",
            label=n,
        )
        for n in names
    ]
    if sure:
        line = Line2D(
            [], [], color="black", lw=1.6, label="95% interval"
        )
        handles.append(line)
    _legend(
        ax,
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, -0.02),
        borderaxespad=0,
        handleheight=1.3,
    )


def _looks(reading: SoundingInterpretation) -> dict[str, tuple]:
    names = dict.fromkeys(reading.layers["ground"])
    return {
        name: _GROUNDS.get(
            name,
            (_COLORS[i % len(_COLORS)], _SIGNS[i % len(_SIGNS)]),
        )
        for i, name in enumerate(names)
    }


_DRAW: dict[str, Callable[..., None]] = {
    "curve": _draw_curve,
    "model": _draw_model,
    "smooth": _draw_smooth,
    "ground": draw_ground,
    "conductance": _draw_conductance,
}
