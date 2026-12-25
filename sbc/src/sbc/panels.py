"""Settings of an item, on the right, and the import dialog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWhatsThis,
    QWidget,
)

from watex.survey import SpreadSpectrumSurvey
from watex.utils.validation import (
    COLUMN_ALIASES,
    normalize_name,
    short,
)

from .contents import describe_arrays, quantity_title
from .help import SETTINGS, setting
from .project import (
    CrossSection,
    Fence,
    FieldMap,
    Item,
    Line,
    Profile,
    Project,
    Sounding,
)
from .reading import FIELDS
from .tables import DataTable, read_number, write_number
from .views import chosen_views, known_views


class HelpButton(QToolButton):
    """A "?" that explains one setting."""

    def __init__(self, topic: str, parent=None) -> None:
        super().__init__(parent)
        self.topic = topic
        self.setObjectName("help")
        self.setText("?")
        self.setToolTip(setting(topic))
        self.setAccessibleName(f"Help: {SETTINGS[topic][0]}")
        self.clicked.connect(self.explain)

    def explain(self) -> None:
        place = self.mapToGlobal(self.rect().bottomLeft())
        QWhatsThis.showText(place, setting(self.topic), self)


def with_help(widget: QWidget, topic: str) -> QWidget:
    """Return the widget with its "?" on the right."""
    out = QWidget()
    box = QHBoxLayout(out)
    box.setContentsMargins(0, 0, 0, 0)
    box.addWidget(widget, 1)
    box.addWidget(HelpButton(topic))
    return out


class Panel(QScrollArea):
    """Base of the settings: rows that write into an item.

    ``changed`` has the name of the setting. ``asked`` is for the
    large button.
    """

    changed = Signal(str)
    asked = Signal()
    refused = Signal(str)

    def __init__(self, item: Item, parent=None) -> None:
        super().__init__(parent)
        self.item = item
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        inside = QWidget()
        self.box = QVBoxLayout(inside)
        self.setWidget(inside)

    def group(self, title: str) -> QFormLayout:
        frame = QGroupBox(title)
        form = QFormLayout(frame)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.box.addWidget(frame)
        return form

    def row(
        self,
        form: QFormLayout,
        widget: QWidget,
        topic: str,
        title: str | None = None,
    ) -> None:
        """Add a setting with its name and its "?"."""
        if isinstance(widget, QCheckBox):
            form.addRow(with_help(widget, topic))
            return
        title = title or SETTINGS[topic][0]
        form.addRow(title, with_help(widget, topic))

    def button(self, text: str) -> None:
        button = QPushButton(text)
        button.setObjectName("run")
        button.clicked.connect(self.asked)
        self.box.addWidget(button)

    def _set(self, name: str, value: Any) -> None:
        if getattr(self.item, name) != value:
            setattr(self.item, name, value)
            self.changed.emit(name)

    def choice(self, name: str, options: dict[Any, str]) -> QComboBox:
        out = QComboBox()
        for value, text in options.items():
            out.addItem(text, value)
        out.setCurrentIndex(out.findData(getattr(self.item, name)))
        out.currentIndexChanged.connect(
            lambda: self._set(name, out.currentData())
        )
        return out

    def whole(self, name: str, low: int, high: int) -> QSpinBox:
        out = QSpinBox(minimum=low, maximum=high)
        out.setValue(getattr(self.item, name))
        out.valueChanged.connect(lambda v: self._set(name, v))
        return out

    def decimal(
        self, name: str, low: float, high: float, **options: Any
    ) -> QDoubleSpinBox:
        out = QDoubleSpinBox(minimum=low, maximum=high, **options)
        out.setValue(getattr(self.item, name))
        out.valueChanged.connect(lambda v: self._set(name, v))
        return out

    def percent(self, name: str) -> QDoubleSpinBox:
        out = QDoubleSpinBox(
            minimum=0.1, maximum=50, decimals=1, suffix=" %"
        )
        out.setValue(100 * getattr(self.item, name))
        out.valueChanged.connect(
            lambda v: self._set(name, round(v / 100, 6))
        )
        return out

    def tick(self, name: str, text: str) -> QCheckBox:
        out = QCheckBox(text)
        out.setChecked(getattr(self.item, name))
        out.toggled.connect(lambda v: self._set(name, v))
        return out

    def number(
        self,
        name: str,
        empty: str,
        *,
        least: float = -np.inf,
        most: float = np.inf,
    ) -> QLineEdit:
        """Return a box where nothing means the usual value."""
        out = QLineEdit(write_number(getattr(self.item, name)))
        out.setPlaceholderText(empty)

        def store() -> None:
            value = read_number(out.text())
            if value is None or value < least or value > most:
                self.refused.emit(
                    f"{out.text()!r} is not a good value here."
                )
                out.setText(write_number(getattr(self.item, name)))
                return
            self._set(name, None if value != value else value)

        out.editingFinished.connect(store)
        return out


class SoundingPanel(Panel):
    def __init__(self, item: Sounding, parent=None) -> None:
        super().__init__(item, parent)
        form = self.group("Sounding")
        arrays = {"schlumberger": "Schlumberger", "wenner": "Wenner"}
        self.row(form, self.choice("array", arrays), "array")
        self.row(
            form,
            self.number("position", "not given"),
            "position",
            "Position on the line (m)",
        )
        self.row(
            form,
            self.number("elevation", "not given"),
            "elevation",
            "Elevation (m)",
        )
        form = self.group("Inversion")
        self.layers = self.whole("n_layers", 1, 8)
        self.row(form, self.layers, "n_layers")
        self.row(form, self.percent("error"), "error")
        self.button("Invert")
        form = self.group("Interpretation")
        self.row(
            form,
            self.tick("show_ground", "Column of the ground"),
            "show_ground",
        )
        self.box.addStretch()


_SMOOTH = {
    0: "Straight between the stations",
    1: "Smooth curve",
    **{n: f"Average of {n} stations" for n in (3, 5, 7, 9)},
}
_LINE_COLORS = {
    "": "Blue",
    "navy": "Navy",
    "darkgreen": "Green",
    "crimson": "Red",
    "purple": "Purple",
    "black": "Black",
}
_LINE_STYLES = {
    "solid": "Solid",
    "dashed": "Dashed",
    "dashdot": "Dashes and dots",
    "dotted": "Dotted",
    "none": "Points only",
}


class ProfilePanel(Panel):
    def __init__(self, item: Profile, parent=None) -> None:
        super().__init__(item, parent)
        form = self.group("Drilling station")
        self.row(
            form,
            self.number("station", "the best"),
            "station",
            "Station (m)",
        )
        places = QLineEdit(item.constraints)
        places.setPlaceholderText("120 waste site; 250 road")
        places.editingFinished.connect(
            lambda: self._set("constraints", places.text())
        )
        self.row(form, places, "constraints", "No drilling at (m)")
        self.row(
            form,
            self.number("buffer", "3 dipoles", least=0),
            "buffer",
            "Distance to keep (m)",
        )
        ways = {"shoulders": "Shoulders", "watex1": "WATex 0.3"}
        self.row(form, self.choice("method", ways), "anomaly")
        self.button("Find the station")
        self.results = QLabel()
        self.results.setWordWrap(True)
        self.group("Result").addRow(self.results)
        form = self.group("Interpretation")
        self.row(
            form,
            self.tick("show_all", "All the anomalies and zones"),
            "show_all",
        )
        self.row(form, self.percent("min_drop"), "min_drop")
        form = self.group("Look of the line")
        self.row(form, self.choice("smooth", _SMOOTH), "smooth")
        self.row(
            form, self.choice("line_color", _LINE_COLORS), "line_color"
        )
        self.row(
            form, self.choice("line_style", _LINE_STYLES), "line_style"
        )
        self.box.addStretch()
        self.show_result()

    def show_result(self) -> None:
        found = self.item.result
        if found is None:
            self.results.setText("Not calculated yet")
            return
        rows = (
            ("Station", f"{found.station_:g} m"),
            ("Resistivity", f"{found.resistivity_:.4g} ohm.m"),
            ("Width", f"{found.power_:g} m"),
            ("Magnitude", f"{found.magnitude_:.4g} ohm.m"),
            ("Shape", found.shape_),
            ("Type", found.type_),
            ("Pseudo-fracturing index", f"{found.sfi_:.2f}"),
        )
        self.results.setText(
            "<table cellpadding='2'>"
            + "".join(
                f"<tr><td>{n}</td><td><b>{v}</b></td></tr>"
                for n, v in rows
            )
            + "</table>"
        )


_METHODS = {
    "ERT": "Resistivity (ERT)",
    "IP": "Resistivity and IP",
    "SIP": "Spectral IP (SIP)",
    "SSIP": "Spread-spectrum IP (SSIP)",
}

#: Where the MADF is, with the sections that are ticked.
_PLACES = {
    "no": "Not shown",
    "under": "Under the resistivity",
    "alone": "Alone",
    "others": "With other sections",
}


class LinePanel(Panel):
    """Settings of a line.

    ``asked_ground`` opens the topography, ``asked_settings`` the
    finer settings, and ``asked_b`` has another place of the far
    electrode.
    """

    asked_ground = Signal()
    asked_b = Signal(object)
    asked_settings = Signal()

    def __init__(self, item: Line, parent=None) -> None:
        super().__init__(item, parent)
        recorded = isinstance(item.data, SpreadSpectrumSurvey)
        form = self.group("Line")
        self.row(
            form,
            QLabel(describe_arrays(item.survey)),
            "line_array",
        )
        self._make_ground()
        if recorded:
            form = self.group("Recordings")
            self._b = self.number("b", "very far")
            self.row(form, self._b, "b", "Electrode B (m)")
            self._recorded = [
                self.whole("n_bands", 2, self._most_bands()),
                self.tick("remove_coupling", "Remove the coupling"),
            ]
            for widget, topic in zip(
                self._recorded,
                ("n_bands", "remove_coupling"),
                strict=True,
            ):
                self.row(form, widget, topic)
        form = self.group("Inversion")
        options = {name: _METHODS[name] for name in item.methods}
        self.row(form, self.choice("method", options), "method")
        styles = {"smooth": "Smooth", "blocky": "Sharp (blocky)"}
        self.row(form, self.choice("style", styles), "style")
        self.row(form, self.percent("error"), "error")
        self._phase_error = None
        if {"SIP", "SSIP"} & set(item.methods):
            self._phase_error = self.decimal(
                "phase_error", 0.1, 100, decimals=1, suffix=" mrad"
            )
            self.row(form, self._phase_error, "phase_error")
        flat = self.decimal(
            "flatness", 0.1, 10, decimals=2, singleStep=0.25
        )
        self.row(form, flat, "flatness")
        self.row(
            form,
            self.number("depth", "automatic", least=0.1),
            "depth",
            "Depth (m)",
        )
        self.row(form, self.whole("max_iter", 1, 50), "max_iter")
        self.row(
            form,
            self.tick("robust", "Less weight to doubtful data"),
            "robust",
        )
        self._speeds = QComboBox()
        self.row(form, self._speeds, "speed")
        self._speeds.currentIndexChanged.connect(self._choose_speed)
        more = QPushButton()
        more.clicked.connect(self.asked_settings)
        self._more = more
        form.addRow(more)
        self.show_settings()
        self.button("Invert")
        self._views = QGroupBox("Sections to show")
        self._boxes = QVBoxLayout(self._views)
        self.box.addWidget(self._views)
        self._make_madf()
        self._make_kinds()
        self._make_look()
        self.box.addStretch()
        self.show_method()
        self.show_views()

    def _make_madf(self) -> None:
        form = self.group("MADF, unusual ground")
        self._place = QComboBox()
        for value, text in _PLACES.items():
            self._place.addItem(text, value)
        self._place.activated.connect(self._place_madf)
        self.row(form, self._place, "madf_place")
        targets = {
            "both": "Low and high resistivity",
            "low": "Low resistivity",
            "high": "High resistivity",
        }
        self.row(
            form, self.choice("madf_target", targets), "madf_target"
        )
        self.row(form, self.percent("madf_share"), "madf_share")
        over = self.number(
            "madf_over", "automatic", least=0.01, most=0.99
        )
        self.row(form, over, "madf_over")
        smooth = self.decimal(
            "madf_smooth", 0, 3, decimals=1, singleStep=0.1
        )
        self.row(form, smooth, "madf_smooth")
        colors = {
            "": "Gray to red",
            "jet": "Jet",
            "turbo": "Turbo",
            "viridis": "Viridis",
            "Reds": "White to red",
        }
        self.row(
            form, self.choice("madf_colors", colors), "madf_colors"
        )
        for name, text in (
            ("madf_points", "Red points on the anomalies"),
            ("madf_contours", "Lines of equal score"),
        ):
            self.row(form, self.tick(name, text), name)

    def _place_madf(self) -> None:
        """Put the MADF alone, under the resistivity, or nowhere."""
        views = {
            "under": ["section", "madf"],
            "alone": ["madf"],
            "no": [n for n in chosen_views(self.item) if n != "madf"],
        }.get(self._place.currentData())
        if views is not None:
            self._set("views", views)
        self.show_views()

    def _show_place(self) -> None:
        views = chosen_views(self.item)
        place = "others"
        if "madf" not in views:
            place = "no"
        elif views == ["madf"]:
            place = "alone"
        elif views == ["section", "madf"]:
            place = "under"
        self._place.setCurrentIndex(self._place.findData(place))

    def _make_kinds(self) -> None:
        form = self.group("Kinds of ground, for ore")
        unit = (
            "mV/V"
            if "chargeability" in self.item.survey.data
            else "mrad"
        )
        for name, text in (
            ("polarized_over", f"Polarized over ({unit})"),
            ("conductive_under", "Conductive under (ohm.m)"),
        ):
            box = self.number(name, "automatic", least=0.001)
            self.row(form, box, name, text)
        self._kinds = form.parentWidget()

    def _make_look(self) -> None:
        form = self.group("Look of the sections")
        fills = {"contours": "Smooth colors", "blocks": "Blocks"}
        self.row(form, self.choice("fill", fills), "fill")
        for name, text in (
            ("dots", "Small white points"),
            ("whole", "All the blocks"),
            ("veil", "Pale where the data see little"),
            ("top_only", "Distances at the top only"),
            ("small_ticks", "Small ticks on the elevations"),
            ("drilled", "Boreholes down to the rock"),
        ):
            self.row(form, self.tick(name, text), name)

    def show_settings(self) -> None:
        """Show the speed, and how many other settings are chosen."""
        speeds = {
            "fast": "Fast, wide blocks",
            "usual": "Usual",
            "fine": "Fine, narrow blocks",
        }
        now = self.item.speed
        if now not in speeds:
            speeds[now] = "Chosen by you"
        self._speeds.blockSignals(True)
        self._speeds.clear()
        for name, text in speeds.items():
            self._speeds.addItem(text, name)
        self._speeds.setCurrentIndex(self._speeds.findData(now))
        self._speeds.blockSignals(False)
        other = set(self.item.settings.to_dict()) - {"boreholes"}
        if now in speeds and now != "chosen":
            other -= {"block_width", "cells"}
        count = f" ({len(other)} changed)" if other else ""
        self._more.setText(f"Blocks, known zones, limits...{count}")

    def _choose_speed(self) -> None:
        self._set("speed", self._speeds.currentData())
        self.show_settings()

    def _set(self, name: str, value: Any) -> None:
        if name != "b":
            super()._set(name, value)
        elif value != self.item.b:
            # The data are processed again, and this can be refused.
            self.asked_b.emit(value)
            self._b.setText(write_number(self.item.b))

    def _most_bands(self) -> int:
        return len(self.item.data.frequency) // 2

    def _make_ground(self) -> None:
        form = self.group("Topography")
        ground = self.item.survey.topography
        text = "Flat ground"
        if self.item.has_hills:
            height = ground["elevation"]
            text = (
                f"{len(ground)} points, from {height.min():.5g} to "
                f"{height.max():.5g} m"
            )
        button = QPushButton("Open or change...")
        button.clicked.connect(self.asked_ground)
        form.addRow(with_help(QLabel(text), "topography"))
        form.addRow(button)

    def show_method(self) -> None:
        """Turn off what the chosen method does not use."""
        method = self.item.method
        if self._phase_error is not None:
            self._phase_error.setEnabled(method in ("SIP", "SSIP"))
        for widget in getattr(self, "_recorded", ()):
            widget.setEnabled(method == "SSIP")
        self._kinds.setVisible(method != "ERT")

    def show_views(self) -> None:
        """Offer the views of the result, or of the method."""
        while self._boxes.count():
            old = self._boxes.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        known, chosen = known_views(self.item), chosen_views(self.item)
        self._show_place()
        self._ticks = {}
        for i, (name, text) in enumerate(known.items()):
            box = QCheckBox(text)
            box.setChecked(name in chosen)
            box.toggled.connect(self._choose_views)
            self._ticks[name] = box
            self._boxes.addWidget(
                with_help(box, "views") if i == 0 else box
            )
        found = self.item.result
        if type(found).__name__ in ("SIP", "SSIP"):
            every = {None: "Phases of all the frequencies"} | {
                float(f): f"Phases at {f:.3g} Hz"
                for f in found.frequency_
            }
            if self.item.frequency not in every:
                self.item.frequency = None
            choice = self.choice("frequency", every)
            choice.setCurrentIndex(
                list(every).index(self.item.frequency)
            )
            self._boxes.addWidget(with_help(choice, "frequency"))
        steps = len(getattr(found, "steps_", ()))
        if steps > 1:
            every = {None: "Resistivity: last iteration"} | {
                n: f"Resistivity: iteration {n}"
                for n in range(1, steps)
            }
            if self.item.step not in every:
                self.item.step = None
            choice = self.choice("step", every)
            choice.setCurrentIndex([*every].index(self.item.step))
            self._boxes.addWidget(with_help(choice, "step"))
        self._boxes.addWidget(
            with_help(
                self.tick("stations", "Names of the electrodes"),
                "stations",
            )
        )

    def _choose_views(self) -> None:
        self._set(
            "views",
            [n for n, box in self._ticks.items() if box.isChecked()],
        )
        self._show_place()


class SectionPanel(Panel):
    def __init__(
        self, item: CrossSection, project: Project, parent=None
    ) -> None:
        super().__init__(item, parent)
        form = self.group("Soundings of the section")
        self._ticks = {}
        for sounding in project.of_kind("sounding"):
            box = QCheckBox(sounding.name)
            box.setChecked(sounding.name in item.members)
            box.toggled.connect(self._choose)
            self._ticks[sounding.name] = box
            form.addRow(box)
        note = QLabel(
            "Give each sounding its position on the line to see the "
            "true distances. Otherwise they are at equal distances. "
            "With an elevation for each one, the layers follow the "
            "ground."
        )
        note.setWordWrap(True)
        self.box.addWidget(note)
        self.box.addStretch()

    def _choose(self) -> None:
        self._set(
            "members",
            [n for n, box in self._ticks.items() if box.isChecked()],
        )


class MapPanel(Panel):
    def __init__(self, item: FieldMap, parent=None) -> None:
        super().__init__(item, parent)
        form = self.group("Map")
        names = {c: quantity_title(c) for c in item.quantities}
        self.row(form, self.choice("quantity", names), "quantity")
        if item.has_degrees:
            text = "Longitudes are west of Greenwich"
            self.row(form, self.tick("west", text), "west")
        if item.has_lines and "resistivity" in item.data:
            self.button("Make a profile of each line")
        self.box.addStretch()


class FencePanel(Panel):
    """Settings of the lines in 3D.

    ``asked_places`` and ``asked_boreholes`` open a file, and
    ``asked_bodies`` looks for the bodies to drill.
    """

    asked_places = Signal()
    asked_bodies = Signal()
    asked_boreholes = Signal()

    def __init__(
        self, item: Fence, project: Project, parent=None
    ) -> None:
        self._groups: dict[str, QFormLayout] = {}
        super().__init__(item, parent)
        form = self.group("Figure")
        kinds = {
            "fence": "Sections at their places",
            "stack": "Sections on one page",
            "slices": "Maps at some depths",
            "site": "Surface, sections and volume",
            "block": "Block of the ground",
            "bodies": "Bodies and boreholes",
        }
        self.row(form, self.choice("shown", kinds), "fence_shown")
        names = {
            "resistivity": "Resistivity",
            "chargeability": "Chargeability",
            "phase": "Minus phase",
        }
        if item.quantity not in names:
            item.quantity = "resistivity"
        self.row(
            form, self.choice("quantity", names), "fence_quantity"
        )
        depths = QLineEdit(item.depths)
        depths.setPlaceholderText("five usual ones")
        depths.editingFinished.connect(
            lambda: self._store_depths(depths)
        )
        self.row(form, depths, "fence_depths", "Depths (m)")
        self.row(
            form,
            self.number("height", "automatic", least=0.1),
            "fence_height",
            "Heights, times larger",
        )
        cut = self.tick("cut", "Open the front corner of the block")
        self.row(form, cut, "fence_cut")
        self._make_lines(project)
        form = self.group("Sections on one page")
        columns = {
            0: "Automatic, fits the window",
            1: "One under the other",
            2: "Two in each row",
            3: "Three in each row",
            4: "Four in each row",
        }
        self.row(
            form, self.choice("columns", columns), "fence_columns"
        )
        legends = {
            "each": "Under each section",
            "one": "Only one, at the bottom",
        }
        self.row(form, self.choice("legend", legends), "fence_legend")
        fills = {"contours": "Smooth colors", "blocks": "Blocks"}
        self.row(form, self.choice("fill", fills), "fill")
        for name, text, topic in (
            ("same_scale", "Same distances", "fence_same_scale"),
            ("own_colors", "Colors of each line", "fence_own_colors"),
            ("top_only", "Distances at the top only", "top_only"),
            (
                "small_ticks",
                "Small ticks on the elevations",
                "small_ticks",
            ),
            ("drilled", "Boreholes down to the rock", "drilled"),
        ):
            self.row(form, self.tick(name, text), topic)
        form = self.group("Sections side by side")
        apart = {
            "true": "True distance",
            "auto": "Automatic, well spaced",
            "chosen": "Chosen below",
        }
        self.row(form, self.choice("apart", apart), "fence_apart")
        self.row(
            form,
            self.number("spacing", "true", least=0.1),
            "fence_spacing",
            "Distance to draw (m)",
        )
        align = {
            "map": "At their places",
            "start": "Starts side by side",
            "middle": "Middles side by side",
            "end": "Ends side by side",
        }
        self.row(form, self.choice("align", align), "fence_align")
        self.row(
            form,
            self.number("bottom", "all", least=0.1),
            "fence_bottom",
            "Down to (m)",
        )
        frames = {
            "ruler": "Ruler of the heights",
            "box": "Box with coordinates and scale",
            "none": "Nothing",
        }
        self.row(form, self.choice("frame", frames), "fence_frame")
        hills = self.tick("hills", "Follow the topography")
        self.row(form, hills, "fence_hills")
        ticks = self.tick("distances", "Distances on the lines")
        self.row(form, ticks, "fence_distances")
        form = self.group("On the map")
        for text, topic, signal in (
            (
                "Read the places of the lines...",
                "fence_places",
                self.asked_places,
            ),
            (
                "Read boreholes...",
                "fence_boreholes",
                self.asked_boreholes,
            ),
        ):
            button = QPushButton(text)
            button.clicked.connect(signal)
            form.addRow(with_help(button, topic))
        form = self.group("One inversion of all the lines")
        styles = {"smooth": "Smooth", "blocky": "Sharp (blocky)"}
        self.row(form, self.choice("style", styles), "style")
        self.row(form, self.percent("error"), "error")
        flat = self.decimal(
            "flatness", 0.1, 10, decimals=2, singleStep=0.25
        )
        self.row(form, flat, "flatness")
        self.row(
            form,
            self.number("depth", "automatic", least=0.1),
            "depth",
            "Depth (m)",
        )
        self.row(form, self.whole("max_iter", 1, 50), "max_iter")
        run = QPushButton("Invert in 3D")
        run.setObjectName("run")
        run.clicked.connect(self.asked)
        form.addRow(with_help(run, "fence_volume"))
        self._make_bodies()
        self.box.addStretch()
        self._show_used()

    def _make_bodies(self) -> None:
        form = self.group("Bodies to drill")
        block = getattr(self.item.result, "block_", None)
        if block is not None:
            units = {"resistivity": "ohm.m", "chargeability": "mV/V"}
            middle = ", ".join(
                f"{short(np.nanmedian(block.values[name]))} {unit}"
                for name, unit in units.items()
                if name in block.values
            )
            form.addRow(QLabel(f"Middle of the block: {middle}"))
        for name, empty, text in (
            ("least_ip", "no limit", "Chargeability over (mV/V)"),
            ("most_ip", "no limit", "Chargeability under (mV/V)"),
            (
                "least_resistivity",
                "no limit",
                "Resistivity over (ohm.m)",
            ),
            (
                "most_resistivity",
                "no limit",
                "Resistivity under (ohm.m)",
            ),
            ("density", "no tonnage", "Density (t/m³)"),
        ):
            box = self.number(name, empty, least=0.001)
            self.row(form, box, name, text)
        dip = self.decimal("dip", 30, 90, decimals=0, suffix="°")
        self.row(form, dip, "dip")
        run = QPushButton("Find the bodies")
        run.setObjectName("run")
        run.clicked.connect(self.asked_bodies)
        form.addRow(with_help(run, "fence_bodies"))

    def group(self, title: str) -> QFormLayout:
        form = super().group(title)
        self._groups[title] = form
        return form

    def _set(self, name: str, value: Any) -> None:
        super()._set(name, value)
        if name == "shown":
            self._show_used()

    def _show_used(self) -> None:
        """Hide the settings that the chosen figure does not use."""
        shown = self.item.shown
        page = shown == "stack"
        for title, used in (
            ("Sections on one page", page),
            ("Sections side by side", shown in ("fence", "site")),
            ("On the map", not page),
            ("One inversion of all the lines", not page),
            ("Bodies to drill", shown in ("block", "bodies")),
        ):
            self._groups[title].parentWidget().setVisible(used)
        form = self._groups["Figure"]
        for row, used in (
            (2, shown == "slices"),
            (1, shown != "bodies"),
            (3, not page),
            (4, shown == "block"),
        ):
            form.setRowVisible(row, used)

    def _store_depths(self, box: QLineEdit) -> None:
        old, self.item.depths = self.item.depths, box.text().strip()
        try:
            depths = self.item.read_depths() or [0]
            wrong = min(depths) < 0
        except ValueError:
            wrong = True
        if wrong:
            self.refused.emit(
                f"{box.text()!r} is not a list of depths. Write "
                "them as: 5 10 20."
            )
            self.item.depths = old
            box.setText(old)
        elif self.item.depths != old:
            self.changed.emit("depths")

    def _make_lines(self, project: Project) -> None:
        """Offer the lines, to hide them or to change their order."""
        form = self.group("Lines to show")
        item = self.item
        known = {line.name for line in project.lines_of(item)}
        self.lines = QListWidget()
        self.lines.setDragDropMode(
            QListWidget.DragDropMode.InternalMove
        )
        for name in item.ordered():
            if name not in known:
                continue
            row = QListWidgetItem(name, self.lines)
            row.setFlags(
                (row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                & ~Qt.ItemFlag.ItemIsDropEnabled
            )
            shown = name not in item.hidden
            row.setCheckState(
                Qt.CheckState.Checked
                if shown
                else Qt.CheckState.Unchecked
            )
        size = self.lines.sizeHintForRow(0) if known else 0
        self.lines.setFixedHeight(min(len(known), 8) * size + 8)
        self.lines.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.lines.itemChanged.connect(self._choose)
        self.lines.model().rowsMoved.connect(self._store_order)
        form.addRow(with_help(self.lines, "fence_lines"))
        both = QHBoxLayout()
        for text, step in (("Up", -1), ("Down", 1)):
            button = QPushButton(text)
            button.clicked.connect(
                lambda *_, step=step: self.move_line(step)
            )
            both.addWidget(button)
        form.addRow(both)

    def _rows(self) -> list[QListWidgetItem]:
        return [self.lines.item(i) for i in range(self.lines.count())]

    def move_line(self, step: int) -> None:
        """Move the selected line up (-1) or down (1)."""
        old = self.lines.currentRow()
        new = old + step
        if old < 0 or not 0 <= new < self.lines.count():
            return
        self.lines.blockSignals(True)
        self.lines.insertItem(new, self.lines.takeItem(old))
        self.lines.setCurrentRow(new)
        self.lines.blockSignals(False)
        self._store_order()

    def _store_order(self, *_) -> None:
        self._set("order", [row.text() for row in self._rows()])

    def _choose(self, *_) -> None:
        self._set(
            "hidden",
            [
                row.text()
                for row in self._rows()
                if row.checkState() == Qt.CheckState.Unchecked
            ],
        )


_KINDS = {
    "sounding": "Sounding (VES)",
    "profile": "Profile (ERP)",
    "map": "Map of parallel lines (gradient)",
    "boreholes": "Table of boreholes",
    "line": "Line of electrodes (ERT, IP, SIP)",
}
_FIELD_NAMES = {
    "ab2": "AB/2 or AB (m)",
    "mn2": "MN/2 or MN (m)",
    "resistivity": "Apparent resistivity (ohm.m)",
    "station": "Station (m)",
    "easting": "Easting (m)",
    "northing": "Northing (m)",
    "resistance": "Resistance (ohm)",
    "chargeability": "Chargeability (mV/V)",
    "phase": "Phase (mrad)",
    "error": "Error (part of the value)",
    "line": "Line",
    "site": "Borehole or village",
    "inflow": "Depths of the water inflows (m)",
    "longitude": "Longitude (degrees)",
    "latitude": "Latitude (degrees)",
    "flow": "Flow",
    **{
        name: quantity_title(name)
        for name in (
            *("potential", "voltage", "current", "elevation"),
            *("depth", "weathered", "bedrock", "static_level"),
            "pump_depth",
        )
    },
    "frequency": "Frequency (Hz), for SIP",
    **{p: f"Electrode {p.upper()} (m)" for p in "abmn"},
}


#: What the distances of a sounding can be, and the full ones.
_SPACINGS = {
    "AB/2 and MN/2": (),
    "AB/2 and MN": ("mn2",),
    "AB and MN": ("ab2", "mn2"),
}


def _usual_names(field: str) -> set[str]:
    """Return how a column is often called, also for a full AB."""
    known = {field, *COLUMN_ALIASES.get(field, ())}
    return known | {field[:2]} if field in ("ab2", "mn2") else known


class ImportDialog(QDialog):
    """Ask what a file holds, when SBC can not tell."""

    def __init__(
        self, path: Path, table: Any, reason: str, parent=None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Open {path.name}")
        self.resize(620, 560)
        self._columns = list(table)
        box = QVBoxLayout(self)
        why = QLabel(reason)
        why.setWordWrap(True)
        box.addWidget(why)
        view = QTableView()
        model = DataTable({c: str(c) for c in table}, parent=self)
        model.show(table.head(50))
        view.setModel(model)
        box.addWidget(view)
        self.kind = QComboBox()
        for value, text in _KINDS.items():
            self.kind.addItem(text, value)
        self.kind.currentIndexChanged.connect(self._ask)
        form = QFormLayout()
        form.addRow("This file holds a", self.kind)
        box.addLayout(form)
        self._form = QFormLayout()
        box.addLayout(self._form)
        self.spacing = QComboBox()
        for text, full in _SPACINGS.items():
            self.spacing.addItem(text, full)
        names = {normalize_name(c) for c in table}
        if "mn" in names:
            # IPI2Win and many field sheets have AB/2 beside MN.
            self.spacing.setCurrentIndex(2 if "ab" in names else 1)
        self._half = QFormLayout()
        self._half.addRow("Distances of the table", self.spacing)
        box.addLayout(self._half)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self._ask()

    def _ask(self) -> None:
        while self._form.rowCount():
            self._form.removeRow(0)
        self._choices = {}
        needed, others = FIELDS[self.kind.currentData()]
        for name in (*needed, *others):
            choice = QComboBox()
            choice.addItem("Find it" if name in needed else "", None)
            for column in self._columns:
                choice.addItem(str(column), column)
                if normalize_name(column) in _usual_names(name):
                    choice.setCurrentIndex(choice.count() - 1)
            self._choices[name] = choice
            self._form.addRow(_FIELD_NAMES[name], choice)
        self._half.setRowVisible(
            self.spacing, self.kind.currentData() == "sounding"
        )

    def columns(self) -> dict[Any, str]:
        """Return the choices as watex wants them."""
        out = {}
        for name, choice in self._choices.items():
            if choice.currentData() is None:
                continue
            if name in self.spacing.currentData():
                name = name[:2]
            out[choice.currentData()] = name
        return out
