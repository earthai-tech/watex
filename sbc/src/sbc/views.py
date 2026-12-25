"""The windows of the center: one for each kind of item."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import (
    AutoMinorLocator,
    MaxNLocator,
    NullFormatter,
)
from PySide6.QtCore import Signal
from PySide6.QtGui import QAction, QCursor
from PySide6.QtWidgets import QMenu

from watex import View3D, get_options, option_context, plot_lines
from watex.api._grid import read_grid
from watex.exceptions import ValidationError, WatexError
from watex.geophysics.erp._plot import draw_line
from watex.geophysics.ves._plot import draw_ground as draw_column
from watex.plotting import (
    MARK,
    data_color,
    draw_scale,
    fit_log_axis,
    fit_profile_axis,
    plot_map,
    section_colors,
    section_levels,
    shape_curve,
    show_whole,
    style_axes,
)

from . import calculations
from .canvas import (
    _LEAST,
    _OVER,
    UNDER_AXIS,
    UNDER_SCALE,
    FigureView,
)
from .contents import quantity_title
from .help import SETTINGS
from .interpretation import as_fitted, plan_boreholes, read_item
from .project import (
    CrossSection,
    Fence,
    FieldMap,
    LayerModel,
    Line,
    Profile,
    Project,
    Sounding,
)

_MASKED, _OTHER = "#b5b5b5", "#2f8f83"
_MAJOR, _MINOR = "#cfcfcf", "#e7e7e7"
# How near the mouse must be to a layer to take it, in pixels.
_REACH = 7
# Kinds of draw_views that have the unit of a resistivity.
_RHO = {
    *("section", "measured_resistivity", "calculated_resistivity"),
}

#: Views of a line: the name in watex, and the text for the person.
ERT_VIEWS = {
    "measured": "Measured apparent resistivity",
    "calculated": "Calculated apparent resistivity",
    "section": "Resistivity of the ground",
    "madf": "MADF, unusual ground",
    "misfit": "Misfit of the resistivity",
    "coverage": "What the measurements see",
}
IP_VIEWS = {
    "measured_resistivity": "Measured apparent resistivity",
    "calculated_resistivity": "Calculated apparent resistivity",
    "section": "Resistivity of the ground",
    "madf": "MADF, unusual ground",
    "measured": "Measured polarization",
    "calculated": "Calculated polarization",
    "ip": "Polarization of the ground",
    "normalized": "Normalized polarization",
    "ore": "Kinds of ground, for ore",
    "metal_factor": "Metal factor",
    "misfit": "Misfit of the resistivity",
    "ip_misfit": "Misfit of the polarization",
    "coverage": "What the measurements see",
}
SIP_VIEWS = {
    "measured_resistivity": "Measured apparent resistivity",
    "calculated_resistivity": "Calculated apparent resistivity",
    "section": "Resistivity of the ground",
    "madf": "MADF, unusual ground",
    "measured": "Measured phase",
    "calculated": "Calculated phase",
    "phase": "Phase of the ground",
    "normalized": "Normalized polarization",
    "ore": "Kinds of ground, for ore",
    "metal_factor": "Metal factor",
    "misfit": "Misfit of the resistivity",
    "coverage": "What the measurements see",
}
_COLE = {
    "relaxation_time": "Relaxation time",
    "chargeability": "Chargeability (Cole-Cole)",
    "frequency_exponent": "Frequency exponent",
}
_VIEWS = {
    "ERT": ERT_VIEWS,
    "IP": IP_VIEWS,
    "SIP": SIP_VIEWS,
    "SSIP": SIP_VIEWS,
}
USUAL = {
    "ERT": ["measured", "calculated", "section"],
    "IP": ["section", "ip"],
    "SIP": ["section", "phase"],
    "SSIP": ["section", "phase"],
}
# Views of the ground. The others are pseudosections.
_GROUND = {
    *("section", "ip", "phase", "normalized", "coverage"),
    *("ore", "metal_factor", "madf"),
    "relaxation",
    *_COLE,
}
#: Room of the axis of distances under a section, in inches.
_NO_AXIS = 0.36
#: Room of a title alone, and of colors close to a section.
_TITLE, _NEAR = 0.3, 0.78


def _shown_method(line: Line) -> str:
    # The result has its own method, whatever is chosen now.
    found = line.result
    return line.method if found is None else type(found).__name__


def known_views(line: Line) -> dict[str, str]:
    """Return the views that a line can show, with their names."""
    known = _VIEWS[_shown_method(line)]
    result = line.result
    table = getattr(result, "section_", ())
    if (
        "relaxation" in table
        and (table["relaxation"] != "unknown").any()
    ):
        known = known | {"relaxation": "Short or long relaxation"}
    if getattr(result, "known_", 0) > 0:
        return known | _COLE
    return known


def chosen_views(line: Line) -> list[str]:
    known = known_views(line)
    chosen = [name for name in line.views or [] if name in known]
    return chosen or USUAL[_shown_method(line)]


def in_words(text: str) -> str:
    """Return a message of watex with the names that SBC shows.

    watex speaks to people who write Python: ``plot('misfit')`` and
    ```max_iter```.
    """

    def view(found: re.Match) -> str:
        name = IP_VIEWS.get(found[1])
        return found[0] if name is None else f"the section {name!r}"

    def setting(found: re.Match) -> str:
        known = SETTINGS.get(found[1])
        return found[0] if known is None else repr(known[0])

    text = re.sub(r"plot\('(\w+)'\)", view, text)
    return re.sub(r"`(\w+)`", setting, text)


def _grid(ax: Axes) -> None:
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "linear":
            axis.set_minor_locator(AutoMinorLocator())
    ax.grid(which="major", color=_MAJOR, linewidth=0.9)
    ax.grid(which="minor", color=_MINOR, linewidth=0.5)
    ax.set_axisbelow(True)


class SoundingView(FigureView):
    """The curve on the left, and the layers on the right.

    The layers follow the mouse: drag a vertical side to change a
    resistivity, or a horizontal one to change a depth.
    """

    edited = Signal()
    asked_split = Signal(int)
    asked_join = Signal(int)

    def __init__(self, sounding: Sounding, parent=None) -> None:
        super().__init__(parent)
        self.item = sounding
        self.log_spacing = True
        self.equivalents: list[LayerModel] = []
        self.locked = False
        self._drag: tuple[str, int] | None = None
        self._before: LayerModel | None = None
        connect = self.canvas.mpl_connect
        connect("button_press_event", self._press)
        connect("motion_notify_event", self._move)
        connect("button_release_event", self._release)

    def draw(self) -> None:
        shown = self.item.show_ground and self.item.model is not None
        shown = shown and not self.item.used().empty
        left, right, *others = self.figure.subplots(
            1,
            3 if shown else 2,
            width_ratios=(1.75, 1, 0.75)[: 2 + shown],
        )
        # Orange layers are hard to see on the brown paper.
        look = read_grid(get_options()["curve_grid"])
        mark = look.get("layers", MARK)
        self._curve_ax, self._layer_ax = left, right
        self._curves = []
        self._layers = None
        data = self.item.data
        scale = "log" if self.log_spacing else "linear"
        good = (data["ab2"] > 0) & (data["resistivity"] > 0)
        used = data[good & data["use"]]
        masked = data[good & ~data["use"]]
        left.set_title(self._title(), loc="left", fontsize="medium")
        left.set_xlabel("AB/2 (m)")
        left.set_ylabel("Apparent resistivity (ohm.m)")
        right.set_xlabel("Resistivity (ohm.m)")
        right.set_ylabel("Depth (m)")
        if used.empty:
            for ax in (left, right):
                ax.set_xticks([])
                ax.set_yticks([])
            left.text(
                0.5,
                0.5,
                "Write AB/2 and the resistivity in the table below",
                transform=left.transAxes,
                ha="center",
                color="#666666",
            )
            return
        for rows, color, label in (
            (masked, _MASKED, "Not used"),
            (used, data_color(), "Measured"),
        ):
            if len(rows):
                points = left.plot(
                    rows["ab2"],
                    rows["resistivity"],
                    linestyle="none",
                    marker="s",
                    markersize=5.5,
                    markerfacecolor="none",
                    markeredgewidth=1.5,
                    color=color,
                    label=label,
                )
                show_whole(*points)
        values = [data["resistivity"][good]]
        model = self.item.model
        if model is not None:
            for i, other in enumerate(self.equivalents):
                line = self._step_line(other)
                right.plot(
                    *line,
                    color=_OTHER,
                    linewidth=0.7,
                    linestyle="--",
                    alpha=0.7,
                    label=None if i else "Equivalent",
                )
            for x, y in self._model_curves():
                (one,) = left.plot(
                    x,
                    y,
                    color=mark,
                    linewidth=2,
                    label=None if self._curves else "Calculated",
                )
                self._curves.append(one)
                values.append(y)
            (self._layers,) = right.plot(
                *self._step_line(model),
                color=mark,
                linewidth=2.2,
                label="Layers",
                zorder=3,
            )
            shown = [model.resistivity]
            shown += [m.resistivity for m in self.equivalents]
            fit_log_axis(right.xaxis, np.concatenate(shown))
        else:
            right.set_xscale("log")
            fit_log_axis(right.xaxis, data["resistivity"][good])
            right.text(
                0.5,
                0.5,
                "Press Invert to find\nthe layers",
                transform=right.transAxes,
                ha="center",
                color="#666666",
            )
        shown = np.concatenate(values)
        if scale == "log":
            shape_curve(left, data["ab2"][good], shown)
        else:
            left.set_xlim(0, 1.04 * data["ab2"][good].max())
            fit_log_axis(left.yaxis, shown)
        right.set_ylim(self._bottom(), 0)
        style_axes(left)
        # Only the curve is read on a logarithmic grid.
        style_axes(right, "light")
        right.grid(False, which="minor")
        for ax in (left, right):
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize="small", framealpha=0.85)
        for ax in others:
            found = read_item(self.item)
            draw_column(as_fitted(self.item), ax, "", found, "")
            style_axes(ax, "none")
            ax.set_ylim(right.get_ylim())
            ax.set_ylabel("")
            ax.set_title("Ground", loc="left", fontsize="medium")
            # The layers have less room now.
            right.xaxis.set_minor_formatter(NullFormatter())

    def describe(self, event) -> str:
        if event.inaxes is self._curve_ax:
            return f"AB/2 {event.xdata:.4g} m, {event.ydata:.4g} ohm.m"
        if event.inaxes is not self._layer_ax:
            return f"Depth {event.ydata:.4g} m"
        return f"Depth {event.ydata:.4g} m, {event.xdata:.4g} ohm.m"

    def _title(self) -> str:
        item = self.item
        if item.model is None:
            return item.name
        misfit = calculations.misfit(item, item.model)
        layers = item.model.n_layers
        return f"{item.name}: {layers} layers, RMS {misfit:.1f}%"

    def _bottom(self) -> float:
        """Return the depth at the end of the axis."""
        model = self.item.model
        deep = 0.4 * self.item.data["ab2"].max()
        if model is not None and len(model.thickness):
            deep = max(deep, 1.3 * model.depth[-1])
        return float(deep)

    def _step_line(self, model: LayerModel) -> tuple:
        edges = np.concatenate([[0.0], model.depth])
        # Far below the axis, so that a zoom does not find its end.
        last = max(edges[-1], self._bottom()) * 10
        y = np.repeat(np.append(edges, last), 2)[1:-1]
        return np.repeat(model.resistivity, 2), y

    def _model_curves(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return one curve, or one for each MN."""
        item = self.item
        data = item.data[item.data["ab2"] > 0]
        parts = [(None, data["ab2"])]
        if item.array == "schlumberger" and data["mn2"].notna().all():
            parts = list(data.groupby("mn2")["ab2"])
        out = []
        for mn2, ab2 in parts:
            low, high = ab2.min(), ab2.max()
            x = np.unique(np.geomspace(low, max(high, low * 1.02), 60))
            mn = None if mn2 is None else np.full(len(x), mn2)
            out.append(
                (x, calculations.respond(item, item.model, x, mn))
            )
        return out

    def _follow_model(self) -> None:
        """Move the lines without drawing the rest again."""
        curves = self._model_curves()
        for line, (x, y) in zip(self._curves, curves, strict=True):
            line.set_data(x, y)
        self._layers.set_data(*self._step_line(self.item.model))
        self._curve_ax.set_title(
            self._title(), loc="left", fontsize="medium"
        )
        self.canvas.draw_idle()

    def _find(self, event) -> tuple[str, int] | None:
        """Return the side of a layer under the mouse."""
        model = self.item.model
        if (
            model is None
            or self.locked
            or event.inaxes is not self._layer_ax
            or str(self.toolbar.mode)
        ):
            return None
        place = self._layer_ax.transData.transform
        edges = [0.0, *model.depth, self._bottom() * 10]
        rho = model.resistivity
        for i, depth in enumerate(model.depth):
            ends = sorted((rho[i], rho[i + 1]))
            (x0, y), (x1, _) = place(
                [(ends[0], depth), (ends[1], depth)]
            )
            inside = x0 - _REACH <= event.x <= x1 + _REACH
            if inside and abs(event.y - y) <= _REACH:
                return "depth", i
        for i, value in enumerate(rho):
            x, _ = place((value, edges[i]))
            inside = edges[i] <= event.ydata <= edges[i + 1]
            if inside and abs(event.x - x) <= _REACH:
                return "resistivity", i
        return None

    def _press(self, event) -> None:
        if event.button == 3 and event.inaxes is not None:
            self._menu(event)
            return
        found = self._find(event)
        if event.button == 1 and found is not None:
            self._drag, self._before = found, self.item.model

    def _move(self, event) -> None:
        if self._drag is None:
            side = self._find(event)
            cursors = {"depth": 1, "resistivity": 2}
            self._point(cursors.get(side[0], 0) if side else 0)
            return
        if event.inaxes is not self._layer_ax:
            return
        what, i = self._drag
        model = self.item.model
        rho, depth = model.resistivity.copy(), model.depth
        if what == "resistivity":
            rho[i] = event.xdata
        else:
            above = depth[i - 1] if i else 0.0
            under = depth[i + 1] if i + 1 < len(depth) else np.inf
            least = 0.02 * max(depth[i], 0.1)
            depth[i] = np.clip(
                event.ydata, above + least, under - least
            )
        self.item.model = model.edited(rho, np.diff(depth, prepend=0))
        self._follow_model()

    def _release(self, event) -> None:
        if self._drag is None:
            return
        self._drag = None
        after, before = self.item.model, self._before
        if after is before:
            return
        # The whole movement is one step for Undo.
        self.item.model = before
        self.item.set_model(after)
        self.edited.emit()

    def _point(self, kind: int) -> None:
        from PySide6.QtCore import Qt

        if str(self.toolbar.mode):
            return
        shape = (
            Qt.CursorShape.ArrowCursor,
            Qt.CursorShape.SizeVerCursor,
            Qt.CursorShape.SizeHorCursor,
        )[kind]
        self.canvas.setCursor(QCursor(shape))

    def _menu(self, event) -> None:
        model = self.item.model
        inside = event.inaxes is self._layer_ax
        if model is None or self.locked or not inside:
            return
        layer = int(np.searchsorted(model.depth, event.ydata))
        menu = QMenu(self)
        split = QAction(f"Split layer {layer + 1}", menu)
        split.triggered.connect(lambda: self.asked_split.emit(layer))
        join = QAction(f"Delete layer {layer + 1}", menu)
        join.triggered.connect(lambda: self.asked_join.emit(layer))
        join.setEnabled(model.n_layers > 1)
        menu.addActions([split, join])
        menu.popup(QCursor.pos())


class ProfileView(FigureView):
    """A profile, its anomaly and the drilling station."""

    def __init__(self, profile: Profile, parent=None) -> None:
        super().__init__(parent)
        self.item = profile

    def draw(self) -> None:
        ax = self.figure.subplots()
        item = self.item
        smooth = {0: False, 1: True}.get(item.smooth, item.smooth)
        color = item.line_color or None
        if item.result is not None:
            drawn = read_item(item) if item.show_all else item.result
            drawn.plot(
                ax,
                smooth=smooth,
                line_color=color,
                line_style=item.line_style,
            )
            # Room for the legend that watex puts under the axes.
            title = ax.get_title(loc="left")
            ax.set_title(f"{self.item.name}: {title}", loc="left")
            ax.legend(fontsize="small", framealpha=0.85)
        else:
            line = (smooth, color, item.line_style)
            draw_line(item.used(), ax, line)
            fit_profile_axis(ax, item.used()["resistivity"])
            ax.set_title(self.item.name, loc="left")
            ax.set_xlabel("Station (m)")
            ax.set_ylabel("Apparent resistivity (ohm.m)")
            style_axes(ax, "light")

    def describe(self, event) -> str:
        return f"Station {event.xdata:.4g} m, {event.ydata:.4g} ohm.m"


class MapView(FigureView):
    """A map of the lines, or of the boreholes."""

    def __init__(self, item: FieldMap, parent=None) -> None:
        super().__init__(parent)
        self.item = item

    def draw(self) -> None:
        item, rows = self.item, self.item.used()
        name = item.quantity
        if len(rows) < 3:
            self.write("A map needs at least three places")
            return
        placed = {"easting", "longitude"} & set(rows)
        if not placed:
            rows = rows.rename(
                columns={"line": "easting", "station": "northing"}
            )
        title = quantity_title(name)
        rows = rows.rename(columns={name: title})
        log = name in ("resistivity", "flow")
        log = log and (rows[title] > 0).all()
        colors, _ = section_colors(np.arange(17.0))
        # More names than this hide one another.
        few = not item.has_lines and len(rows) <= 15
        label = "site" if few and "site" in rows else None
        ax = plot_map(
            rows,
            color=title,
            log=log,
            surface=item.has_lines,
            cmap=colors,
            label=label,
            ax=self.figure.add_subplot(),
        )
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(item.name, loc="left")
        self._places = ax.collections[-1].get_offsets().data
        self._rows = rows
        if not placed:
            ax.set_xlabel("Line (m)")
            ax.set_ylabel("Station (m)")

    def describe(self, event) -> str:
        """Name the nearest place, and its value."""
        far = self._places - (event.xdata, event.ydata)
        row = self._rows.iloc[np.hypot(*far.T).argmin()]
        name = row.get("site")
        if self.item.has_lines:
            name = f"Line {row.get('line', row.get('easting')):g}, "
            name += f"{row.get('station', row.get('northing')):g} m"
        title = quantity_title(self.item.quantity)
        return f"{name}: {title} {row[title]:.4g}"


class LineView(FigureView):
    """The sections of a line, one over the other.

    ``asked_spectrum`` has the distance and the depth of a place of
    the ground, and ``asked_signal`` the electrodes A and M of a
    measurement. ``asked_zone`` has a place too, to write there what
    is known.
    """

    follows_size = True
    asked_spectrum = Signal(float, float)
    asked_signal = Signal(float, float)
    asked_zone = Signal(float, float)

    def __init__(self, line: Line, parent=None) -> None:
        super().__init__(parent)
        self.item = line
        self._shown: dict[Axes, str] = {}
        self.canvas.mpl_connect("button_press_event", self._press)

    def draw(self) -> None:
        self._shown = {}
        item = self.item
        found = item.result
        with option_context(
            section_fill=item.fill,
            section_dots=item.dots,
            section_whole=item.whole,
            section_veil=item.veil,
            section_distance="top" if item.top_only else "both",
            section_ticks=item.small_ticks,
            section_boreholes=item.drilled,
        ):
            if found is None:
                self._draw_measured()
            else:
                self._draw_found()

    def _draw_measured(self) -> None:
        survey = self.item.survey.select(self.item.use)
        kinds = ["resistivity"]
        kinds += [
            k for k in ("chargeability", "phase") if k in survey.data
        ][:1]
        hills = self.item.has_hills
        room = [UNDER_SCALE] * len(kinds) + [UNDER_AXIS] * hills
        axes = self.stack(room)
        for ax, kind in zip(axes, kinds, strict=False):
            survey.plot(kind, ax)
            ax.set_title(
                f"{self.item.name}: measured {kind}",
                loc="left",
                fontsize="medium",
            )
        if hills:
            draw_ground(
                axes[-1],
                survey.topography,
                survey.electrodes,
                limits=axes[0].get_xlim(),
            )

    def _draw_found(self) -> None:
        item = self.item
        method = _shown_method(item)
        names = chosen_views(item)
        units = [_unit(method, name) for name in names]
        under = [
            UNDER_AXIS if following == unit else UNDER_SCALE
            for unit, following in zip(
                units, [*units[1:], None], strict=True
            )
        ]
        if item.top_only and item.has_hills and not item.stations:
            under = [
                room - _NO_AXIS if name in _GROUND else room
                for name, room in zip(names, under, strict=True)
            ]
        axes = self.stack(under)
        options = {}
        if "ore" in names:
            # The figure uses the limits of the last call.
            item.result.ore_indicators(
                polarized=item.polarized_over,
                conductive=item.conductive_under,
            )
        if method in ("SIP", "SSIP"):
            options["frequency"] = item.frequency
        last = len(getattr(item.result, "steps_", ()))
        early = item.step is not None and item.step < last
        self._shown = dict(zip(axes, names, strict=True))
        others = {
            ax: f"step_{item.step}" if early and n == "section" else n
            for ax, n in self._shown.items()
            if n != "madf"
        }
        if others:
            item.result.plot(
                [*others.values()],
                [*others],
                title=item.name,
                stations=item.stations,
                **options,
            )
        for ax in self._shown.keys() - others.keys():
            self._draw_madf(ax)
        fit_titles(self.figure)

    def _draw_madf(self, ax: Axes) -> None:
        item = self.item
        item.find_unusual().plot(
            "score",
            ax,
            smooth=item.madf_smooth,
            points=item.madf_points,
            contours=item.madf_contours,
            colors=item.madf_colors or None,
            title=item.name,
            stations=item.stations,
        )

    def describe(self, event) -> str:
        return _read_place(event)

    def _press(self, event) -> None:
        if event.button != 3 or self.toolbar.mode:
            return
        menu = QMenu(self)
        for text, run in self.offers(event):
            menu.addAction(text).triggered.connect(run)
        if not menu.isEmpty():
            menu.popup(QCursor.pos())

    def offers(self, event) -> list[tuple[str, Callable[[], None]]]:
        """Return what can be seen at a place: texts and actions."""
        name = self._shown.get(event.inaxes)
        method = _shown_method(self.item)
        if name is None:
            return []
        x, depth = event.xdata, self._depth(event)
        known = []
        if name in _GROUND:
            known.append(
                (
                    f"The ground is known at {x:.4g} m, {depth:.3g} m "
                    "deep...",
                    lambda *_: self.asked_zone.emit(x, depth),
                )
            )
        if method not in ("SIP", "SSIP"):
            return known
        if name in _GROUND:
            return [
                *known,
                (
                    f"Spectrum at {x:.4g} m, {depth:.3g} m deep",
                    lambda *_: self.asked_spectrum.emit(x, depth),
                ),
            ]
        if method != "SSIP":
            return []
        survey = self.item.result.survey_
        place = survey.pseudo_position()
        size = np.ptp(place, axis=0)
        away = np.hypot(
            (place["x"] - x) / size["x"],
            (place["depth"] - depth) / size["depth"],
        )
        row = survey.to_frame().iloc[int(away.argmin())]
        a, m = float(row["a"]), float(row["m"])
        return [
            (
                f"Signal of the measurement A {a:g} m, M {m:g} m",
                lambda *_: self.asked_signal.emit(a, m),
            )
        ]

    def _depth(self, event) -> float:
        if not event.inaxes.get_ylabel().startswith("Elevation"):
            return abs(event.ydata)
        mesh = self.item.result.mesh_
        top = np.interp(event.xdata, mesh.x, mesh.elevation)
        return max(float(top - event.ydata), 0.0)


def fit_titles(figure: Figure) -> None:
    """Make the titles that are too long smaller."""
    for ax in figure.axes:
        words = ax.get_title(loc="left")
        for text in ax.findobj(Text) if words else ():
            if text.get_text() != words:
                continue
            wide = text.get_window_extent().width
            ratio = 1.03 * ax.bbox.width / wide
            if ratio < 1:
                text.set_fontsize(max(text.get_fontsize() * ratio, 7))


def _read_place(event) -> str:
    """Return the distance and the height under the mouse."""
    name = event.inaxes.get_ylabel() or "Depth (m)"
    value = event.ydata
    if not name.startswith("Elevation"):
        value = abs(value)
    name = name.removesuffix(" (m)")
    return f"Distance {event.xdata:.4g} m, {name} {value:.4g} m"


def _kind_of(line: Line, quantity: str) -> str | None:
    """Return the view of a line with a quantity, if it has one."""
    if line.result is None:
        return None
    if quantity == "resistivity":
        return "section"
    method = _shown_method(line)
    if method == "IP":
        return "ip" if line.result.ip_ == quantity else None
    known = known_views(line)
    return quantity if quantity in known else None


def draw_ground(
    ax: Axes,
    ground: pd.DataFrame,
    electrodes: pd.DataFrame,
    *,
    limits: tuple[float, float] | None = None,
) -> None:
    """Draw the surface of the ground, and the electrodes on it."""
    low = ground["elevation"].min()
    room = max(np.ptp(ground["elevation"]), 1.0)
    # Outside of its points, the ground is taken as flat.
    x = np.unique([*ground["x"], *electrodes["x"]])
    height = np.interp(x, ground["x"], ground["elevation"])
    ax.fill_between(x, height, low - 0.2 * room, color="#e8dcc8")
    ax.plot(x, height, color="#7a5c3a", linewidth=1.5)
    ax.plot(
        electrodes["x"],
        electrodes["elevation"],
        linestyle="none",
        marker="v",
        markersize=4,
        color=data_color(),
    )
    ax.set_ylim(low - 0.2 * room, low + 1.2 * room)
    if limits is not None:
        ax.set_xlim(limits)
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Elevation (m)")
    ax.set_title("Topography", loc="left", fontsize="medium")
    _grid(ax)


def _unit(method: str, name: str) -> str:
    if name in ("misfit", "ip_misfit", "coverage", "normalized"):
        return name
    if name in ("ore", "metal_factor", "madf") or name in _COLE:
        return name
    if method == "ERT" or name in _RHO:
        return "rho"
    return "ip"


class DrawnView(FigureView):
    """A figure that a function draws, for a window beside."""

    def __init__(
        self, function: Callable[[Axes], None], parent=None
    ) -> None:
        super().__init__(parent)
        self._function = function

    def draw(self) -> None:
        self._function(self.figure.add_subplot())


class FenceView(FigureView):
    """Several lines, in three dimensions or on one page.

    ``asked_line`` has the name of a section that was double-clicked.
    """

    follows_size = True
    asked_line = Signal(str)

    def __init__(
        self, fence: Fence, project: Project, parent=None
    ) -> None:
        super().__init__(parent)
        self.item, self.project = fence, project
        self.made: View3D | None = None
        self._key: Any = None
        self._places: dict[Axes, str] = {}
        self.canvas.mpl_connect("button_press_event", self._open_line)
        self.canvas.mpl_connect(
            "button_release_event", lambda event: self._keep_turn()
        )

    def _draw_block(self) -> None:
        item = self.item
        if item.result is None:
            self.write(
                "Press Invert in 3D (F5) first. It uses all the lines "
                "together."
            )
            return
        block = item.result.block_
        name = item.quantity
        if name not in block.values:
            self.write(
                "The inversion in 3D gives the resistivity only."
            )
            return
        ax = self.figure.add_subplot(projection="3d")
        block.plot(
            ax=ax,
            name=name,
            cut=item.cut,
            height=item.height,
            view=tuple(item.block_turn or (28, -60)),
        )
        if item.inverted != item.places():
            self.figure.text(
                0.5,
                0.97,
                "The places changed after this inversion",
                ha="center",
                va="top",
                color="#c92a2a",
                fontsize="small",
            )

    def _draw_bodies(self) -> None:
        item = self.item
        found = item.bodies
        if found is None or item.bodies_of[0] != id(item.result):
            self.write(
                "Press Invert in 3D (F5) first. It uses all the lines "
                "together."
                if item.result is None
                else "Write the limits of a body in the settings, "
                "then press Find the bodies."
            )
            return
        if not found.n_bodies_:
            self.write("No body was found. Change the limits.")
            return
        ax = self.figure.add_subplot(projection="3d")
        found.plot(
            ax=ax,
            holes=plan_boreholes(item),
            height=item.height,
            view=tuple(item.block_turn or (28, -60)),
        )
        if item.bodies_of != item.body_key():
            self.figure.text(
                0.5,
                0.97,
                "The limits changed: press Find the bodies again",
                ha="center",
                va="top",
                color="#c92a2a",
                fontsize="small",
            )

    def _best_columns(
        self, count: int, over: float, each: bool
    ) -> int:
        """Return the fewest columns that show all the lines.

        A narrow section can not be read, so a window that is too
        small gets a scroll bar instead of more columns.
        """
        wide = self.figure.get_figwidth()
        tall = self.scroll.viewport().height() / self.figure.dpi
        tall *= self.canvas.devicePixelRatioF()
        # A little more than the least height, to read them well.
        row = _LEAST + 0.2 + over + (_NEAR if each else 0.08)
        last = 0.0 if each else _NEAR
        for columns in (1, 2, 3):
            rows = -(-count // columns)
            if tall >= last + row * rows:
                return columns
            if wide / (columns + 1) < 4:
                break
        return columns

    def _open_line(self, event) -> None:
        name = self._places.get(event.inaxes)
        if name and event.dblclick and not self.toolbar.mode:
            self.asked_line.emit(name)

    def _draw_stack(self) -> None:
        """Draw the sections one under the other."""
        item = self.item
        known = {s.name: s for s in self.project.lines_of(item)}
        chosen = [
            known[n]
            for n in item.ordered()
            if n in known and n not in item.hidden
        ]
        if not chosen:
            self.write("Choose at least one line to show.")
            return
        lines, kinds, missing = {}, set(), []
        for line in chosen:
            kind = _kind_of(line, item.quantity)
            if kind is None:
                missing.append(line.name)
            else:
                lines[line.name] = line.result
                kinds.add(kind)
        if not lines:
            self.write(
                "Invert the lines first (F6)."
                if all(s.result is None for s in chosen)
                else f"These lines do not have the {item.quantity}."
            )
            return
        if len(kinds) > 1:
            self.write(
                "These lines have different methods. Show the "
                "resistivity, or hide some of them."
            )
            return
        hills = all(
            np.ptp(r.mesh_.elevation) > 0 for r in lines.values()
        )
        gap = get_options()["ruler_gap"] / 72
        over = _TITLE if hills else _OVER + gap
        each = item.own_colors or item.legend == "each"
        columns = min(
            item.columns or self._best_columns(len(lines), over, each),
            len(lines),
        )
        rows = -(-len(lines) // columns)
        # Only the last row can have an axis under it.
        axis = _NO_AXIS * (hills and not item.top_only)
        under = [_NEAR if each else 0.08] * (rows - 1)
        under.append(_NEAR + axis)
        axes = self.stack(under, columns=columns, over=over)
        for ax in axes[len(lines) :]:
            ax.remove()
        axes = axes[: len(lines)]
        self._places = dict(zip(axes, lines, strict=True))
        with option_context(
            section_fill=item.fill,
            section_distance="top" if item.top_only else "both",
            section_ticks=item.small_ticks,
            section_boreholes=item.drilled,
        ):
            plot_lines(
                lines,
                kinds.pop(),
                axes,
                columns=columns,
                legend="each" if each else "one",
                same_colors=not item.own_colors,
                same_scale=item.same_scale,
            )
        fit_titles(self.figure)
        if missing:
            self.figure.text(
                0.99,
                0.005,
                "Not inverted, or without this quantity: "
                + ", ".join(missing),
                ha="right",
                va="bottom",
                color="#c92a2a",
                fontsize="small",
            )

    def _options(self) -> dict[str, Any]:
        item = self.item
        shown = [n for n in self.made.lines if n not in item.hidden]
        slices = item.shown == "slices"
        return {
            "kind": item.shown,
            "lines": shown,
            "depths": item.read_depths() if slices else None,
            "view": item.turn,
            "distances": item.distances,
            **(item.layout() if item.shown == "fence" else {}),
        }

    def _make(self) -> str:
        """Prepare the lines, and return what is missing."""
        item, places = self.item, self.item.used()
        lines = {}
        for line in self.project.lines_of(item):
            path = places[places["line"] == line.name]
            if line.result is not None and len(path) > 1:
                lines[line.name] = (line.result, path)
        volume = None
        if item.shown == "site" and item.result is not None:
            # One inversion of all the lines, if it is up to date.
            block = item.result.block_
            current = item.inverted == item.places()
            if current and item.quantity in block.values:
                volume = block
        if not lines and volume is None:
            return (
                "Invert the lines first (F6), and give at least two "
                "points for each one."
            )
        # The figure can turn without reading the lines again.
        key = (
            tuple((n, id(r)) for n, (r, _) in lines.items()),
            places.to_csv(),
            item.quantity,
            item.height,
            None
            if item.boreholes is None
            else item.boreholes.to_csv(),
            id(volume),
        )
        if key != self._key:
            self._key = None
            self.made = View3D(
                lines if volume is None else volume,
                boreholes=item.boreholes,
                topography=item.heights(),
                name=item.quantity,
                height=item.height,
            )
            self._key = key
        if all(n in item.hidden for n in self.made.lines):
            return "Choose at least one line to show."
        return ""

    def draw(self) -> None:
        self._places = {}
        if self.item.shown == "stack":
            self._draw_stack()
            return
        # The sections one under the other can need a scroll bar.
        self.canvas.setMinimumHeight(0)
        if self.item.shown == "block":
            self._draw_block()
            return
        if self.item.shown == "bodies":
            self._draw_bodies()
            return
        try:
            missing = self._make()
        except WatexError as error:
            missing = str(error)
        if missing:
            self.write(missing)
            return
        # The colors under the figure need the same height in any
        # window.
        under = min(1.05 / self.figure.get_figheight(), 0.4)
        ax = self.figure.add_axes((0.03, under, 0.94, 0.97 - under))
        try:
            self.made.plot(ax=ax, **self._options())
        except WatexError as error:
            self.figure.clear()
            self.write(str(error))
            return
        if self.item.guessed:
            ax.text(
                0.5,
                0,
                "The lines are side by side: give their places",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                color="#c92a2a",
                fontsize="small",
            )

    def save_page(self, path: str) -> None:
        """Write a web page that anyone can turn."""
        if self.item.shown in ("block", "stack", "bodies"):
            raise ValidationError(
                "The web page shows sections at their places, or "
                "maps. Choose one of them in the settings, or save a "
                "picture."
            )
        missing = self._make()
        if missing:
            raise ValidationError(missing)
        self.made.save(path, title=self.item.name, **self._options())

    def _drawing(self) -> Any:
        axes = self.figure.axes
        return getattr(axes[0], "_watex_view", None) if axes else None

    def _keep_turn(self) -> None:
        turns = self.item.shown in ("block", "bodies")
        if turns and self.figure.axes:
            ax = self.figure.axes[0]
            turn = [float(ax.elev), float(ax.azim)]
            if turn != list(self.item.block_turn or (28, -60)):
                self.item.block_turn = turn
                # The open corner comes in front again.
                self.refresh()
            return
        drawing = self._drawing()
        if drawing is not None and drawing.turned:
            self.item.turn = [float(v) for v in drawing.view]
            if self.item.shown == "site":
                # The open corner comes in front again.
                self.refresh()

    def describe(self, event) -> str:
        if self.item.shown == "stack":
            return _read_place(event)
        drawing = self._drawing()
        if drawing is None:
            return ""
        return drawing.read(event.xdata, event.ydata)


class SectionView(FigureView):
    """Soundings side by side: the measurements, then the layers."""

    follows_size = True

    def __init__(
        self, section: CrossSection, project: Project, parent=None
    ) -> None:
        super().__init__(parent)
        self.item, self.project = section, project

    def draw(self) -> None:
        soundings = [
            s
            for s in self.project.members(self.item)
            if len(s.used()) > 1
        ]
        if len(soundings) < 2:
            self.write("A section needs at least two soundings")
            return
        placed = all(s.position is not None for s in soundings)
        x = np.array(
            [s.position for s in soundings]
            if placed
            else range(len(soundings)),
            dtype=float,
        )
        if placed and np.unique(x).size < len(x):
            self.write("Two soundings have the same position")
            return
        # Each sounding has a column, to the middle of the next one.
        middle = (x[1:] + x[:-1]) / 2
        edges = np.concatenate(
            [[2 * x[0] - middle[0]], middle, [2 * x[-1] - middle[-1]]]
        )
        layers = [
            s.model.resistivity
            for s in soundings
            if s.model is not None
        ]
        axes = self.stack([UNDER_SCALE] * (2 if layers else 1))
        gap = get_options()["ruler_gap"]
        # The ground has more contrast than what is measured, so each
        # one has its own colors.
        self._draw_curves(
            axes[0],
            soundings,
            x,
            section_levels(
                np.concatenate(
                    [s.used()["resistivity"] for s in soundings]
                )
            ),
        )
        if layers:
            self._draw_layers(
                axes[1],
                soundings,
                edges,
                section_levels(np.concatenate(layers)),
            )
        for ax in axes:
            ax.set_xlim(edges[0], edges[-1])
            ax.set_xticks(x, [s.name for s in soundings])
            ax.tick_params(labelsize="small")
            if placed:
                over = ax.secondary_xaxis("top")
                over.tick_params(labelsize="small", pad=1)
                over.spines["top"].set_position(("outward", gap))
                ax.spines["top"].set_visible(False)
        title = "Apparent resistivity"
        title += "" if placed else " (positions not given)"
        axes[0].set_title(
            f"{self.item.name}: {title}",
            loc="left",
            fontsize="medium",
            pad=18 + gap if placed else 6,
        )

    def _draw_curves(self, ax, soundings, x, levels) -> None:
        curves = []
        for one in soundings:
            rows = one.used()
            curves.append(
                np.log(rows["resistivity"]).groupby(rows["ab2"]).mean()
            )
        low = max(c.index.min() for c in curves)
        high = min(c.index.max() for c in curves)
        draw_scale(ax, levels, "Apparent resistivity (ohm.m)")
        ax.set_ylabel("AB/2 (m)")
        ax.set_yscale("log")
        if low >= high:
            ax.text(
                0.5,
                0.5,
                "These soundings have no AB/2 in common",
                transform=ax.transAxes,
                ha="center",
            )
            return
        depth = np.geomspace(low, high, 80)
        grid = np.column_stack(
            [
                np.interp(np.log(depth), np.log(c.index), c.to_numpy())
                for c in curves
            ]
        )
        colors, _ = section_colors(levels)
        ends = np.concatenate([[1e-9], levels, [1e12]])
        ax.contourf(
            x,
            depth,
            np.exp(grid),
            levels=ends,
            colors=[colors(i) for i in range(len(ends) - 1)],
        )
        fit_log_axis(ax.yaxis, depth)
        ax.set_ylim(high, low)
        for place, curve in zip(x, curves, strict=True):
            shown = curve.index[
                (curve.index >= low) & (curve.index <= high)
            ]
            ax.plot(
                np.full(len(shown), place),
                shown,
                "k.",
                markersize=2.5,
                clip_on=False,
            )

    def _draw_layers(self, ax, soundings, edges, levels) -> None:
        colors, norm = section_colors(levels)
        draw_scale(ax, levels, "Resistivity of the layers (ohm.m)")
        deepest = [
            s.model.depth[-1]
            for s in soundings
            if s.model is not None and len(s.model.thickness)
        ]
        bottom = 1.4 * max(deepest, default=10.0)
        # With all the elevations, the depths become heights.
        high = all(s.elevation is not None for s in soundings)
        lowest = -bottom
        if high:
            lowest = min(s.elevation for s in soundings) - bottom
        for i, one in enumerate(soundings):
            left, wide = edges[i], edges[i + 1] - edges[i]
            ground = one.elevation if high else 0.0
            if one.model is None:
                ax.text(
                    left + wide / 2,
                    (ground + lowest) / 2,
                    "Not inverted",
                    ha="center",
                    color="#666666",
                )
                continue
            tops = [ground, *(ground - one.model.depth), lowest]
            for j, rho in enumerate(one.model.resistivity):
                top, end = tops[j], tops[j + 1]
                color = colors(norm(rho))
                ax.add_patch(
                    Rectangle(
                        (left, end),
                        wide,
                        top - end,
                        facecolor=color,
                        edgecolor="black",
                        linewidth=0.6,
                    )
                )
                if top - end < 0.06 * bottom:
                    continue
                light = np.dot(color[:3], (0.3, 0.59, 0.11)) > 0.5
                ax.text(
                    left + wide / 2,
                    (top + end) / 2,
                    f"{rho:.0f}" if rho >= 100 else f"{rho:.3g}",
                    ha="center",
                    va="center",
                    fontsize="small",
                    color="black" if light else "white",
                )
        ax.set_ylabel("Elevation (m)" if high else "Depth (m)")
        if high:
            top = max(s.elevation for s in soundings)
            ax.set_ylim(lowest, top + 0.05 * (top - lowest))
        else:
            ax.set_ylim(lowest, 0)
            ax.yaxis.set_major_formatter(lambda y, _: f"{abs(y):g}")
        ax.set_title(
            "Layers (ohm.m)", loc="left", fontsize="medium", pad=18
        )

    def describe(self, event) -> str:
        name = event.inaxes.get_ylabel().removesuffix(" (m)")
        value = event.ydata
        if name == "Depth":
            value = abs(value)
        return f"{name} {value:.4g} m"
