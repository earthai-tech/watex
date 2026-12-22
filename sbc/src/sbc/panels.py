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
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from .project import (
    CrossSection,
    Item,
    Line,
    Profile,
    Project,
    Sounding,
)
from .reading import FIELDS
from .tables import DataTable, read_number, write_number
from .views import ERT_VIEWS, IP_VIEWS, USUAL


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
        form.addRow(
            "Array",
            self.choice(
                "array",
                {"schlumberger": "Schlumberger", "wenner": "Wenner"},
            ),
        )
        form.addRow(
            "Position on the line (m)",
            self.number("position", "not given"),
        )
        form = self.group("Inversion")
        self.layers = self.whole("n_layers", 1, 8)
        form.addRow("Layers", self.layers)
        form.addRow("Error of the data", self.percent("error"))
        self.button("Invert")
        self.box.addStretch()


class ProfilePanel(Panel):
    def __init__(self, item: Profile, parent=None) -> None:
        super().__init__(item, parent)
        form = self.group("Drilling station")
        form.addRow("Station (m)", self.number("station", "the best"))
        places = QLineEdit(item.constraints)
        places.setPlaceholderText("120 waste site; 250 road")
        places.editingFinished.connect(
            lambda: self._set("constraints", places.text())
        )
        form.addRow("No drilling at (m)", places)
        form.addRow(
            "Distance to keep (m)",
            self.number("buffer", "3 dipoles", least=0),
        )
        form.addRow(
            "Measure of the anomaly",
            self.choice(
                "method",
                {"shoulders": "Shoulders", "watex1": "WATex 0.3"},
            ),
        )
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


class LinePanel(Panel):
    def __init__(self, item: Line, parent=None) -> None:
        super().__init__(item, parent)
        form = self.group("Inversion")
        options = {"ERT": "Resistivity (ERT)"}
        if item.is_polarized:
            options["IP"] = "Resistivity and IP"
        form.addRow("Method", self.choice("method", options))
        form.addRow(
            "Limits of the zones",
            self.choice(
                "style",
                {"smooth": "Smooth", "blocky": "Sharp (blocky)"},
            ),
        )
        form.addRow("Error of the data", self.percent("error"))
        flat = QDoubleSpinBox(
            minimum=0.1, maximum=10, decimals=2, singleStep=0.25
        )
        flat.setValue(item.flatness)
        flat.setToolTip(
            "More than 1 for horizontal layers, less than 1 for "
            "vertical structures such as fractures"
        )
        flat.valueChanged.connect(lambda v: self._set("flatness", v))
        form.addRow("Flatness", flat)
        form.addRow(
            "Depth (m)", self.number("depth", "automatic", least=0.1)
        )
        form.addRow("Iterations", self.whole("max_iter", 1, 50))
        form.addRow(
            self.tick("robust", "Less weight to doubtful data")
        )
        self.button("Invert")
        self._views = QGroupBox("Sections to show")
        self._boxes = QVBoxLayout(self._views)
        self.box.addWidget(self._views)
        self.box.addStretch()
        self.show_views()

    def show_views(self) -> None:
        """Offer the views of the result, or of the method."""
        while self._boxes.count():
            self._boxes.takeAt(0).widget().deleteLater()
        found = self.item.result
        method = type(found).__name__ if found else self.item.method
        known = IP_VIEWS if method == "IP" else ERT_VIEWS
        chosen = [n for n in self.item.views or [] if n in known]
        chosen = chosen or USUAL[method]
        self._ticks = {}
        for name, text in known.items():
            box = QCheckBox(text)
            box.setChecked(name in chosen)
            box.toggled.connect(self._choose_views)
            self._ticks[name] = box
            self._boxes.addWidget(box)
        self._boxes.addWidget(
            self.tick("stations", "Names of the electrodes")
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
            "true distances. Otherwise they are at equal distances."
        )
        note.setWordWrap(True)
        self.box.addWidget(note)
        self.box.addStretch()

    def _choose(self) -> None:
        self._set(
            "members",
            [n for n, box in self._ticks.items() if box.isChecked()],
        )


_KINDS = {
    "sounding": "Sounding (VES)",
    "profile": "Profile (ERP)",
    "line": "Line of electrodes (ERT, IP)",
}
_FIELD_NAMES = {
    "ab2": "AB/2 (m)",
    "mn2": "MN/2 (m)",
    "resistivity": "Apparent resistivity (ohm.m)",
    "station": "Station (m)",
    "easting": "Easting (m)",
    "northing": "Northing (m)",
    "resistance": "Resistance (ohm)",
    "chargeability": "Chargeability (mV/V)",
    "phase": "Phase (mrad)",
    "error": "Error (part of the value)",
    **{p: f"Electrode {p.upper()} (m)" for p in "abmn"},
}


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
        self.full = QCheckBox("The spacings are AB and MN, not half")
        box.addWidget(self.full)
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
            self._choices[name] = choice
            self._form.addRow(_FIELD_NAMES[name], choice)
        self.full.setVisible(self.kind.currentData() == "sounding")

    def columns(self) -> dict[Any, str]:
        """Return the choices as watex wants them."""
        out = {}
        for name, choice in self._choices.items():
            if choice.currentData() is None:
                continue
            if self.full.isChecked() and name in ("ab2", "mn2"):
                name = name[:2]
            out[choice.currentData()] = name
        return out
