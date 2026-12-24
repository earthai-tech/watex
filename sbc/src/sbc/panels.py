"""Settings of an item, on the right, and the import dialog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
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
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWhatsThis,
    QWidget,
)

from watex.survey import SpreadSpectrumSurvey
from watex.utils.validation import COLUMN_ALIASES, normalize_name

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
from .rivers import BUDGET_VIEWS, Basin, River, substances_of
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

    def choice(self, name: str, options: dict[str, str]) -> QComboBox:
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
        self, name: str, empty: str, *, least: float | None = None
    ) -> QLineEdit:
        """Return a box where nothing means the usual value."""
        out = QLineEdit(write_number(getattr(self.item, name)))
        out.setPlaceholderText(empty)

        def store() -> None:
            value = read_number(out.text())
            if value is None or (least is not None and value < least):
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
        self.box.addStretch()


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


class LinePanel(Panel):
    """Settings of a line.

    ``asked_ground`` opens the topography, and ``asked_b`` has
    another place of the far electrode.
    """

    asked_ground = Signal()
    asked_b = Signal(object)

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
        self.button("Invert")
        self._views = QGroupBox("Sections to show")
        self._boxes = QVBoxLayout(self._views)
        self.box.addWidget(self._views)
        self.box.addStretch()
        self.show_method()
        self.show_views()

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

    def show_views(self) -> None:
        """Offer the views of the result, or of the method."""
        while self._boxes.count():
            old = self._boxes.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        known, chosen = known_views(self.item), chosen_views(self.item)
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

    ``asked_places`` and ``asked_boreholes`` open a file.
    """

    asked_places = Signal()
    asked_boreholes = Signal()

    def __init__(
        self, item: Fence, project: Project, parent=None
    ) -> None:
        super().__init__(item, parent)
        form = self.group("Figure")
        kinds = {
            "fence": "Sections",
            "slices": "Maps at some depths",
            "block": "Block of the ground",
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
        form = self.group("Lines to show")
        self._ticks = {}
        for line in project.lines_of(item):
            box = QCheckBox(line.name)
            box.setChecked(line.name not in item.hidden)
            box.toggled.connect(self._choose)
            first = not self._ticks
            self._ticks[line.name] = box
            form.addRow(
                with_help(box, "fence_lines") if first else box
            )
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
        self.box.addStretch()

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

    def _choose(self) -> None:
        self._set(
            "hidden",
            [
                n
                for n, box in self._ticks.items()
                if not box.isChecked()
            ],
        )


_LANGUAGES = {"en": "English", "fr": "French"}
_MONTHS = dict(
    enumerate(
        (
            *("January", "February", "March", "April", "May"),
            *("June", "July", "August", "September", "October"),
            *("November", "December"),
        ),
        1,
    )
)


class _DrawnPanel(Panel):
    """What a river and a budget have in common: their figure."""

    def _make_figure(self, views: dict[str, str]) -> None:
        form = self.group("Figure")
        self.shown = self.choice("shown", views)
        self.row(form, self.shown, "river_shown")
        self.row(
            form, self.choice("language", _LANGUAGES), "river_language"
        )
        title = QLineEdit(self.item.title)
        title.setPlaceholderText(self.item.name)
        title.editingFinished.connect(
            lambda: self._set("title", title.text().strip())
        )
        self.row(form, title, "river_title")

    def _ticks_of(
        self, form: QFormLayout, names: list[str], topic: str
    ) -> dict[str, QCheckBox]:
        """Offer the stations of ``members``."""
        out: dict[str, QCheckBox] = {}
        for name in names:
            box = QCheckBox(name)
            box.setChecked(name in self.item.members)
            box.toggled.connect(self._choose)
            form.addRow(box if out else with_help(box, topic))
            out[name] = box
        return out

    def _choose(self) -> None:
        self._set(
            "members",
            [n for n, box in self._ticks.items() if box.isChecked()],
        )


class RiverPanel(_DrawnPanel):
    """Settings of a station.

    ``asked_samples`` and ``asked_contaminants`` open a file, and
    ``asked_basin`` compares the stations.
    """

    asked_samples = Signal()
    asked_contaminants = Signal()
    asked_basin = Signal()

    def __init__(
        self, item: River, project: Project, parent=None
    ) -> None:
        super().__init__(item, parent)
        self._make_figure(item.views())
        self._pick()
        if item.has_series:
            self._make_gaps(project)
        form = self.group("Other files")
        if "turbidity" in item.data:
            known = item.samples
            self._reader(
                *(form, "Read the samples...", "river_samples"),
                self.asked_samples,
                "" if known is None else f"{len(known)} samples",
            )
        known = item.contaminants
        self._reader(
            *(form, "Read the contaminants...", "river_contaminants"),
            self.asked_contaminants,
            "" if known is None else f"{len(known)} analyses",
        )
        self.button("Calculate")
        if len(project.rivers()) > 1:
            compare = QPushButton("Compare the stations")
            compare.clicked.connect(self.asked_basin)
            self.box.addWidget(compare)
        self.box.addStretch()

    def _reader(self, form, text, topic, signal, found) -> None:
        button = QPushButton(text)
        button.clicked.connect(signal)
        form.addRow(with_help(button, topic))
        if found:
            form.addRow(QLabel(found))

    def _make_gaps(self, project: Project) -> None:
        form = self.group("Missing data")
        fill = self.tick("fill", "Estimate the missing values")
        self.row(form, fill, "river_fill")
        ways = {
            "auto": "The best one",
            "rating": "From the flow (power law)",
            "season": "From the season only",
            "trees": "From all the columns (trees)",
        }
        parts = [
            self.choice("method", ways),
            self.number("max_gap", "all of them", least=0.1),
        ]
        self.row(form, parts[0], "river_method")
        self.row(form, parts[1], "river_gap", "Longest gap (days)")
        for part in parts:
            part.setEnabled(self.item.fill)
            fill.toggled.connect(part.setEnabled)
        others = [
            r.name
            for r in project.of_kind("river")
            if r is not self.item and r.has_series
        ]
        if others:
            form.addRow(QLabel("Stations that can help"))
        self._ticks = self._ticks_of(form, others, "river_helpers")
        form = self.group("Year")
        months = self.choice("year_start", _MONTHS)
        self.row(form, months, "river_year")

    def _pick(self) -> None:
        self.shown.blockSignals(True)
        place = self.shown.findData(self.item.view())
        self.shown.setCurrentIndex(place)
        self.shown.blockSignals(False)

    def show_views(self) -> None:
        """Offer the figures that the results still allow."""
        self.shown.blockSignals(True)
        self.shown.clear()
        for name, text in self.item.views().items():
            self.shown.addItem(text, name)
        self.shown.blockSignals(False)
        self._pick()


class BasinPanel(_DrawnPanel):
    """Settings of a budget between stations."""

    def __init__(
        self, item: Basin, project: Project, parent=None
    ) -> None:
        super().__init__(item, parent)
        self._make_figure(BUDGET_VIEWS)
        form = self.group("Stations")
        rivers = project.rivers()
        names = list(rivers)
        places = {"": "Choose it"} | {n: n for n in names}
        self.outlet = self.choice("outlet", places)
        self.row(form, self.outlet, "basin_outlet")
        form.addRow(QLabel("Stations upstream"))
        self._ticks = self._ticks_of(form, names, "basin_members")
        self.outlet.currentIndexChanged.connect(self._mark_outlet)
        self._mark_outlet()
        form = self.group("Budget")
        used = {*item.members, item.outlet} - {""}
        known = substances_of([rivers[n] for n in used if n in rivers])
        if item.substance and item.substance not in known:
            known.append(item.substance)
        options = {"": "Suspended matter"}
        options |= {n: n[0].upper() + n[1:] for n in known}
        self.row(
            form, self.choice("substance", options), "basin_substance"
        )
        months = self.choice("year_start", _MONTHS)
        self.row(form, months, "river_year")
        self.button("Calculate")
        self.box.addStretch()

    def _mark_outlet(self) -> None:
        """The station downstream can not be one of the inputs."""
        for name, box in self._ticks.items():
            box.setEnabled(name != self.item.outlet)


_KINDS = {
    "sounding": "Sounding (VES)",
    "profile": "Profile (ERP)",
    "map": "Map of parallel lines (gradient)",
    "boreholes": "Table of boreholes",
    "line": "Line of electrodes (ERT, IP, SIP)",
    "river": "River station (flow, suspended matter)",
    "contaminants": "Contaminants of a river",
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
    "site": "Borehole, village or station",
    "date": "Date",
    "end": "End of the sample",
    "concentration": "Suspended matter (mg/L)",
    "turbidity": "Turbidity (NTU)",
    "rain": "Rain (mm)",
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
