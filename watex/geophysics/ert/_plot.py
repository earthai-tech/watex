from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...api.options import get_options
from ...api.typing import ArrayLike, NDArray, Stations
from ...exceptions import ValidationError
from ...plotting import plot_section, section_levels
from ...utils.validation import check_option

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ...survey import ElectricalSurvey
    from ._section import ERT
    from ._timelapse import TimeLapse

RHO = "Resistivity (ohm.m)"
_AWAY = np.array([-100, -50, -20, -10, -5, 5, 10, 20, 50, 100])

# Sizes of a figure with several views (inches).
_WIDTH, _TALL, _LEFT, _RIGHT = 10.0, 2.2, 0.8, 0.2
_OVER, _UNDER, _AXIS, _SCALE = 0.68, 0.1, 0.5, 1.25


@dataclass(frozen=True)
class View:
    """One way to look at a fitted section.

    Attributes
    ----------
    unit : str
        Text of the scale. Views with the same one share their colors.
    values : callable
        One value for each block, or for each measurement.
    title : callable
        Text after the name of the line.
    blocks : bool
        Whether the values are those of the ground.
    log : bool
        Whether the colors have regular steps in logarithm.
    levels : callable, optional
        Limits between the colors, if they are not found from values.
    points : bool
        Draw one point for each measurement, or for each block when
        some values are missing.
    classes : tuple of (str, str)
        Name and color of each kind, when the values are numbers of
        kinds.
    """

    unit: str
    values: Callable[[Any], ArrayLike]
    title: Callable[[Any], str]
    blocks: bool = False
    log: bool = True
    levels: Callable[[Any], NDArray] | None = None
    points: bool = False
    classes: tuple[tuple[str, str], ...] = ()


def _covered(ert: ERT) -> tuple[NDArray, NDArray]:
    """Return the zone that the measurements describe."""
    survey = ert.survey_
    place = survey.pseudo_position()
    x, depth = place["x"].to_numpy(), place["depth"].to_numpy()
    if survey.buried:
        # The ground between the boreholes, and around the electrodes.
        x = np.append(x, survey.electrodes["x"])
        depth = np.append(depth, survey.depth)
    return x, depth


def _zone(ert: ERT) -> tuple[NDArray, NDArray]:
    """Return corners of the zone that is drawn."""
    if not get_options()["section_whole"]:
        return _covered(ert)
    x = ert.blocks_.x
    # Under a hill, the last row can be deeper than elsewhere.
    last = ert.section_["depth"].to_numpy()[1 - len(x) :].min()
    return np.array([x[0], x[-1]] * 2), np.array([0, 0, last, last])


def _visible(ert: ERT) -> NDArray:
    """Tell which blocks are in the zone that is drawn."""
    if get_options()["section_whole"]:
        return np.ones(len(ert.section_), dtype=bool)
    x, depth = _covered(ert)
    table = ert.section_
    inside = table["x"].between(x.min(), x.max())
    return (inside & (table["depth"] < depth.max())).to_numpy()


def _has_hills(ert: ERT) -> bool:
    return bool(np.ptp(ert.mesh_.elevation) > 0)


def _find_levels(ert: ERT, views: Sequence[View]) -> NDArray:
    """Return the same limits for views of the same unit."""
    if views[0].levels is not None:
        return views[0].levels(ert)
    shown = []
    for view in views:
        values = np.asarray(view.values(ert), dtype=float)
        shown.append(values[_visible(ert)] if view.blocks else values)
    return section_levels(np.concatenate(shown), log=views[0].log)


def _draw(
    ert: ERT,
    view: View,
    ax: Axes | None,
    levels: ArrayLike,
    title: str | None,
    stations: Stations,
    scale: bool = True,
    window: tuple[float, float, float] | None = None,
    span: float = 1.0,
    tight: bool = False,
) -> Axes:
    name, text = title or ert._name, view.title(ert)
    survey = ert.survey_
    pseudo = survey.pseudo_position()
    x, depth = pseudo["x"].to_numpy(), pseudo["depth"].to_numpy()
    options: dict[str, Any] = {"depth_name": "Pseudo-depth (m)"}
    if view.blocks:
        mesh, table = ert.mesh_, ert.section_
        options = {"zone": _zone(ert), "measured": (x, depth)}
        water = ert.survey_.water
        if _has_hills(ert) or water is not None:
            options["ground"] = mesh.x, mesh.elevation
        if water is not None:
            options["water"] = water.depth
        x, depth = table["x"].to_numpy(), table["depth"].to_numpy()
    place = survey.stations
    values = np.asarray(view.values(ert), dtype=float)
    # Between boreholes, many measurements have the same place.
    points = view.points or (survey.buried and not view.blocks)
    whole = view.blocks
    if view.blocks and points:
        # Only what is known is drawn, as zones if it is everything.
        shown = _visible(ert).copy()
        points = bool(np.isnan(values[shown]).any())
        if points:
            shown &= np.isfinite(values)
        whole = (
            not points and get_options()["section_fill"] == "blocks"
        )
        if not whole:
            x, depth, values = x[shown], depth[shown], values[shown]
    if whole:
        side, row = np.meshgrid(ert.blocks_.x, ert.blocks_.depth)
        options["grid"] = side, mesh.height(side, row)
        options["seen"] = _seen(ert)
    ax = plot_section(
        ax,
        x,
        depth,
        values,
        levels,
        label=view.unit,
        title=f"{name}: {text}" if name else text,
        electrodes=place,
        note=(
            f"Electrode spacing {survey.spacing:g} m" if scale else ""
        ),
        points=points,
        scale=scale,
        stations=stations,
        window=window,
        row=span,
        tight=tight,
        classes=view.classes,
        **options,
    )
    if view.blocks and get_options()["section_boreholes"]:
        ground = options.get("ground", (place, np.zeros(len(place))))
        draw_boreholes(ax, *ground, ert.settings_.boreholes)
    if view.blocks:
        draw_buried(ax, survey)
    return ax


def draw_buried(ax: Axes, survey: ElectricalSurvey) -> None:
    """Draw the electrodes of the boreholes."""
    if not survey.buried:
        return
    under = survey.electrodes[survey.depth > 0]
    ax.plot(
        under["x"],
        under["elevation"],
        linestyle="none",
        marker="o",
        markersize=3.5,
        markerfacecolor="#222222",
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=5,
        gid="electrodes",
    )


def draw_boreholes(
    ax: Axes,
    x: NDArray,
    elevation: NDArray,
    boreholes: Sequence[tuple[float, float]],
) -> None:
    """Draw boreholes from the ground surface to the rock."""
    for at, depth in boreholes:
        top = float(np.interp(at, x, elevation))
        # White on both sides, to be seen on any color.
        for color, width in (("white", 4.5), ("#222222", 2)):
            ax.plot(
                [at, at],
                [top, top - depth],
                color=color,
                lw=width,
                solid_capstyle="butt",
                zorder=4,
                gid="borehole",
            )


def _seen(ert: ERT) -> np.ndarray:
    """Return the coverage as the option ``section_veil`` needs it.

    The blocks of the sides and of the bottom go on far away, so
    their coverage is too large: they take that of their neighbors.
    """
    out = ert.section_["coverage"].to_numpy().copy()
    out = out.reshape(-1, len(ert.blocks_.x) - 1)
    if min(out.shape) > 2:
        out[-1] = np.minimum(out[-1], out[-2])
        for side, near in ((0, 1), (-1, -2)):
            out[:, side] = np.minimum(out[:, side], out[:, near])
    return out.ravel()


def _step_view(ert: ERT, name: str) -> View | None:
    """Return the view of one iteration, such as ``step_3``."""
    text = name.removeprefix("step_")
    if text == name or not text.isdigit():
        return None
    number = int(text)
    if not 1 <= number <= len(ert.steps_):
        raise ValidationError(
            f"There is no iteration {number}: the inversion did "
            f"{len(ert.steps_)}."
        )
    return View(
        RHO,
        lambda ert: ert.steps_[number - 1],
        lambda ert: f"Resistivity after iteration {number}",
        blocks=True,
    )


def draw_views(
    ert: ERT,
    known: dict[str, View],
    usual: tuple[str, ...],
    kind: str | Sequence[str],
    ax: Axes | Sequence[Axes] | None,
    levels: ArrayLike | None,
    title: str | None,
    stations: Stations,
) -> Axes | Figure:
    """Draw one view, or several of them in one figure.

    ``usual`` has the names of the views of ``"all"``.
    """
    asked = [kind] if isinstance(kind, str) else kind
    steps = {name: _step_view(ert, str(name)) for name in asked}
    known = known | {k: v for k, v in steps.items() if v is not None}
    if isinstance(kind, str) and kind != "all":
        check_option(kind, ("all", *known), "kind")
        view = known[kind]
        if levels is None:
            levels = _find_levels(ert, [view])
        return _draw(ert, view, ax, levels, title, stations)
    names = usual if isinstance(kind, str) else list(kind)
    if not names:
        raise ValidationError("`kind` has no view to draw.")
    for name in names:
        check_option(name, tuple(known), "kind")
    views = [known[name] for name in names]
    units = [view.unit for view in views]
    if levels is not None and len(set(units)) > 1:
        raise ValidationError(
            "These views have different units, so they can not have "
            "the same `levels`. Draw them one by one to choose them."
        )
    limits = {
        unit: _find_levels(ert, [v for v in views if v.unit == unit])
        if levels is None
        else levels
        for unit in units
    }
    # Neighbors of the same unit share the scale of the last one.
    last = [
        i + 1 == len(units) or units[i + 1] != unit
        for i, unit in enumerate(units)
    ]
    if ax is None:
        axes = _panels(ert, views, last, bool(stations))
    else:
        axes = np.ravel(ax)
        if len(axes) != len(views):
            raise ValidationError(
                f"{len(views)} views need {len(views)} axes, got "
                f"{len(axes)}."
            )
    for one, view, scale in zip(axes, views, last, strict=True):
        _draw(
            ert, view, one, limits[view.unit], title, stations, scale
        )
    return axes[0].figure


def _panels(
    ert: ERT, views: list[View], scales: list[bool], named: bool
) -> list[Axes]:
    """Return axes with the room that each view needs."""
    # Hills have the distances, and an axis below only if asked.
    hills = (
        _has_hills(ert) and get_options()["section_distance"] == "both"
    )
    under = [
        _SCALE
        if scale
        else _UNDER + _AXIS * (named or (view.blocks and hills))
        for view, scale in zip(views, scales, strict=True)
    ]
    over = _OVER + get_options()["ruler_gap"] / 72
    height = sum(under) + len(views) * (over + _TALL)
    fig = plt.figure(figsize=(_WIDTH, height))
    out, top = [], height
    for room in under:
        top -= over + _TALL
        out.append(
            fig.add_axes(
                (
                    _LEFT / _WIDTH,
                    top / height,
                    1 - (_LEFT + _RIGHT) / _WIDTH,
                    _TALL / height,
                )
            )
        )
        top -= room
    return out


def _end(name: str, text: str) -> View:
    return View(
        RHO,
        lambda ert: (ert._explored(), ert.section_[name])[1],
        lambda ert: text,
        blocks=True,
    )


def _factor(ert: ERT) -> ArrayLike:
    ert._explored()
    table = ert.section_
    return np.sqrt(table["high"] / table["low"])


def chance_view(
    chance: ArrayLike,
    above: float | None,
    below: float | None,
    value: str,
) -> View:
    """Return the view of the chance of a range of values."""
    unit = {"resistivity": "ohm.m", "phase": "mrad"}.get(value, "mV/V")
    if above is None:
        limits = f"below {below:g}"
    elif below is None:
        limits = f"above {above:g}"
    else:
        limits = f"from {above:g} to {below:g}"
    return View(
        "Chance (%)",
        lambda ert: 100 * np.asarray(chance),
        lambda ert: f"Chance of a {value} {limits} {unit}",
        blocks=True,
        log=False,
        levels=lambda ert: np.array(
            [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99]
        ),
    )


def date_view(lapse: TimeLapse, name: str, kind: str) -> View:
    """Return the view of one date of a time-lapse survey."""
    if kind.startswith("ip_"):
        return _ip_date_view(lapse, name, kind)
    if kind == "section":
        return View(
            RHO,
            lambda ert: lapse.sections_[name],
            lambda ert: f"Resistivity, {name}",
            blocks=True,
        )
    clear = lapse.clear_[name] if kind == "clear" else None
    return _change_view(
        lapse, name, lapse.changes_, clear, "resistivity"
    )


def _ip_date_view(lapse: TimeLapse, name: str, kind: str) -> View:
    if kind == "ip_section":
        sign = -1 if lapse.ip_ == "phase" else 1
        unit = (
            "Minus phase (mrad)"
            if sign < 0
            else "Chargeability (mV/V)"
        )
        return View(
            unit,
            lambda ert: sign * lapse.ip_sections_[name],
            lambda ert: f"{lapse.ip_.capitalize()}, {name}",
            blocks=True,
            log=False,
        )
    clear = lapse.ip_clear_[name] if kind == "ip_clear" else None
    return _change_view(
        lapse, name, lapse.ip_changes_, clear, lapse.ip_
    )


def _change_view(
    lapse: TimeLapse,
    name: str,
    table: pd.DataFrame,
    clear: pd.Series | None,
    what: str,
) -> View:
    values = table[name]
    if clear is not None:
        values = values.where(clear, 0.0)
    size = float(np.abs(table[lapse.dates_[1:]]).max().max())
    # Steps that are easy to read, the same on both sides of 0.
    step = max(1.0, _round(size / 6))
    ends = step * np.arange(1, 7)
    return View(
        f"Change since {lapse.dates_[0]} (%)",
        lambda ert: values,
        lambda ert: f"Change of the {what}, {name}",
        blocks=True,
        log=False,
        levels=lambda ert: np.concatenate([-ends[::-1], ends]),
    )


def _round(size: float) -> float:
    """Return the first of 1, 2, 5, 10, 20... that is not below."""
    known = np.outer(10.0 ** np.arange(4), [1, 2, 5]).ravel()
    return float(known[np.searchsorted(known, min(size, 5000))])


def _headline(ert: ERT) -> str:
    return (
        f"Resistivity, iteration {ert.n_iter_}, weighted RMS = "
        f"{ert.misfit_:.1f}%, abs. error = {ert.abs_error_:.1f}%"
    )


VIEWS = {
    "measured": View(
        RHO,
        lambda ert: ert.measured_,
        lambda ert: "Measured apparent resistivity",
    ),
    "calculated": View(
        RHO,
        lambda ert: ert.predicted_,
        lambda ert: "Calculated apparent resistivity",
    ),
    "section": View(
        RHO,
        lambda ert: ert.section_["resistivity"],
        _headline,
        blocks=True,
    ),
    "conductivity": View(
        "Conductivity (mS/m)",
        lambda ert: 1000 / ert.section_["resistivity"],
        lambda ert: "Conductivity",
        blocks=True,
    ),
    "coverage": View(
        "Coverage (1 is the best seen block)",
        lambda ert: ert.section_["coverage"],
        lambda ert: "What the measurements can see",
        blocks=True,
        levels=lambda ert: np.geomspace(1e-4, 0.5, 9),
    ),
    "low": _end("low", "Low end of the resistivity (5%)"),
    "median": _end("median", "Middle of the likely sections"),
    "high": _end("high", "High end of the resistivity (95%)"),
    "uncertainty": View(
        "Known within a factor of",
        _factor,
        lambda ert: "Uncertainty of the resistivity",
        blocks=True,
        levels=lambda ert: np.array(
            [1.05, 1.1, 1.2, 1.3, 1.5, 1.7, 2, 2.5, 3, 4, 6, 10]
        ),
    ),
    "misfit": View(
        "Difference (%)",
        lambda ert: 100 * (ert.measured_ / ert.predicted_ - 1),
        lambda ert: "Measured minus calculated resistivity",
        levels=lambda ert: _AWAY,
        points=True,
    ),
}
ALL = ("measured", "calculated", "section")
