"""Finer settings of an inversion, and the check of its errors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from scipy.spatial import cKDTree

import watex as wx
from watex.exceptions import WatexError

from .help import SETTINGS
from .panels import HelpButton, with_help
from .project import Line
from .tables import read_number, write_number
from .views import DrawnView, in_words

_USUAL = wx.SectionSettings()
_TERRAINS = {
    "follow": "Parallel to the ground surface",
    "flatten": "Horizontal with depth",
    "slope": "Parallel to the general slope",
}
#: Settings of one number: their name, and the text of an empty box.
_BLOCKS = {
    "block_width": f"{_USUAL.block_width:g}",
    "first_row": f"{_USUAL.first_row:g}",
    "row_growth": f"{_USUAL.row_growth:g}",
    "cells": f"{_USUAL.cells}",
}
_SOLVE = {
    "smoothing": f"{_USUAL.smoothing:g}",
    "deep_smoothing": f"{_USUAL.deep_smoothing:g}",
    "start": "middle of the measurements",
    "enough": "automatic",
}
_IP_STYLES = {
    None: "As the resistivity",
    "smooth": "Smooth",
    "blocky": "Sharp limits",
}
_ZONE = (
    *("ohm.m", "From", "To", "Top"),
    *("Bottom", "Error %", "IP", "Sharp"),
)
#: The settings that hold several numbers.
_SEVERAL = ("rows", "bounds", "ip_bounds")
_ROCK = ("Distance (m)", "Depth of the rock (m)", "ohm.m, if known")
_BORDER = ("Border", "Distance (m)", "Depth (m)")
_FILTER = "Settings of an inversion (*.json)"


class _Rows(QTableWidget):
    """A small table that the person fills. ``edited`` tells it."""

    edited = Signal()

    def __init__(
        self,
        titles: tuple[str, ...],
        ticks: int = 0,
        optional: int = 0,
    ) -> None:
        super().__init__(0, len(titles))
        self.setHorizontalHeaderLabels(titles)
        head = self.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.verticalHeader().setDefaultSectionSize(24)
        self._numbers = len(titles) - ticks
        #: The last numbers that can stay empty.
        self._optional = optional
        self.itemChanged.connect(lambda _: self.edited.emit())

    def add(self, values: tuple[Any, ...]) -> None:
        self.blockSignals(True)
        row = self.rowCount()
        self.insertRow(row)
        for column, value in enumerate(values):
            cell = QTableWidgetItem()
            if column < self._numbers:
                cell.setText(write_number(value))
            else:
                on = Qt.CheckState.Checked
                cell.setCheckState(
                    on if value else Qt.CheckState.Unchecked
                )
                cell.setFlags(
                    cell.flags() & ~Qt.ItemFlag.ItemIsEditable
                )
            self.setItem(row, column, cell)
        self.blockSignals(False)

    def drop(self) -> None:
        chosen = {i.row() for i in self.selectedIndexes()}
        for row in sorted(chosen, reverse=True):
            self.removeRow(row)
        self.edited.emit()

    def rows(self) -> list[list[Any]]:
        """Return the rows. An empty row is left out."""
        out = []
        for row in range(self.rowCount()):
            texts = [
                self.item(row, c).text().strip()
                for c in range(self._numbers)
            ]
            if not any(texts):
                continue
            values = [read_number(text) for text in texts]
            needed = values[: self._numbers - self._optional]
            if None in values or any(v != v for v in needed):
                raise ValueError(
                    f"Row {row + 1} of the table is not complete."
                )
            ticks = [
                self.item(row, c).checkState() == Qt.CheckState.Checked
                for c in range(self._numbers, self.columnCount())
            ]
            out.append(values + ticks)
        return out


class RockWindow(QDialog):
    """Depths of the rock that boreholes found along the line."""

    def __init__(self, given: Any, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Rock found in boreholes")
        self.resize(460, 380)
        self._use = given
        box = QVBoxLayout(self)
        head = QHBoxLayout()
        head.addWidget(QLabel("One row for each borehole"))
        head.addStretch()
        head.addWidget(HelpButton("rock"))
        box.addLayout(head)
        self.places = _Rows(_ROCK, optional=1)
        self.places.add(("", "", ""))
        box.addWidget(self.places)
        line = QHBoxLayout()
        add, drop = (
            QPushButton("Add a borehole"),
            QPushButton("Delete"),
        )
        add.clicked.connect(lambda: self.places.add(("", "", "")))
        drop.clicked.connect(lambda: self.places.drop())
        for button in (add, drop):
            button.setAutoDefault(False)
            line.addWidget(button)
        line.addStretch()
        box.addLayout(line)
        form = QFormLayout()
        self.reach = QLineEdit()
        self.reach.setPlaceholderText("10 electrode spacings")
        form.addRow("Used on each side, up to (m)", self.reach)
        box.addLayout(form)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #b3400a;")
        box.addWidget(self.note)
        kinds = QDialogButtonBox.StandardButton
        buttons = QDialogButtonBox(kinds.Ok | kinds.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)

    def accept(self) -> None:
        """Give the depths, or say what is wrong."""
        try:
            table = pd.DataFrame(
                self.places.rows(),
                columns=["x", "rock_depth", "resistivity"],
            )
            text = self.reach.text().strip()
            reach = read_number(text) if text else None
            if text and (reach is None or not reach > 0):
                raise ValueError(f"{text!r} is not a distance.")
            self._use(table, reach)
        except (WatexError, ValueError) as error:
            self.note.setText(in_words(str(error)))
            return
        super().accept()


class SettingsWindow(QDialog):
    """Choose the blocks, and write what is known of the ground.

    The figure shows the blocks as they are written. ``accepted``
    comes with ``settings`` and ``everywhere``: True to use them for
    the other lines too.
    """

    refused = Signal(str)

    def __init__(
        self,
        item: Line,
        folder: str = "",
        *,
        others: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.item, self.folder = item, folder
        self.settings = item.settings
        self._corners: list[Any] = []
        self._holes: tuple[Any, ...] = ()
        self.setWindowTitle(
            f"Settings of the inversion of {item.name}"
        )
        self.resize(1080, 600)
        self._wait = QTimer(self, singleShot=True, interval=350)
        self._wait.timeout.connect(self.show_blocks)

        self.boxes: dict[str, QLineEdit] = {}
        self.tabs = QTabWidget()
        self.tabs.setMaximumWidth(480)
        self.tabs.addTab(self._make_blocks(), "Blocks")
        self.tabs.addTab(self._make_solve(), "Calculation")
        self.tabs.addTab(self._make_known(), "What is known")
        self.figure = DrawnView(self._draw)
        middle = QHBoxLayout()
        middle.addWidget(self.tabs)
        middle.addWidget(self.figure, 1)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.everywhere = QCheckBox(
            "Use them for the other lines too, without what is known "
            "here"
        )
        self.everywhere.setVisible(others)
        bottom = QHBoxLayout()
        for text, run in (
            ("Open settings...", self.open_file),
            ("Save settings...", self.save_file),
            ("Usual settings", lambda: self.fill(_USUAL)),
        ):
            button = QPushButton(text)
            button.setAutoDefault(False)
            button.clicked.connect(lambda *_, run=run: run())
            bottom.addWidget(button)
        bottom.addStretch()
        kinds = QDialogButtonBox.StandardButton
        buttons = QDialogButtonBox(kinds.Ok | kinds.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._good = buttons.button(kinds.Ok)
        bottom.addWidget(buttons)
        box = QVBoxLayout(self)
        box.addLayout(middle, 1)
        box.addWidget(self.note)
        box.addWidget(self.everywhere)
        box.addLayout(bottom)
        self.fill(self.settings)

    # The boxes

    def _box(self, form: QFormLayout, name: str, empty: str) -> None:
        box = QLineEdit()
        box.setPlaceholderText(empty)
        box.textChanged.connect(lambda _: self._wait.start())
        self.boxes[name] = box
        form.addRow(SETTINGS[name][0], with_help(box, name))

    def _page(self) -> tuple[QWidget, QFormLayout]:
        page = QWidget()
        form = QFormLayout(page)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        return page, form

    def _make_blocks(self) -> QWidget:
        page, form = self._page()
        for name, empty in _BLOCKS.items():
            self._box(form, name, empty)
        self._box(form, "rows", "automatic, or 1 2.5 5 9 15")
        self.terrain = QComboBox()
        for value, text in _TERRAINS.items():
            self.terrain.addItem(text, value)
        self.terrain.currentIndexChanged.connect(
            lambda _: self._wait.start()
        )
        self.terrain.setEnabled(self.item.has_hills)
        form.addRow(
            SETTINGS["terrain"][0], with_help(self.terrain, "terrain")
        )
        return page

    def _make_solve(self) -> QWidget:
        page, form = self._page()
        for name, empty in _SOLVE.items():
            self._box(form, name, empty)
        self._box(form, "bounds", "none, or 10 5000")
        self._box(form, "ip_smoothing", f"{_USUAL.ip_smoothing:g}")
        self._box(form, "ip_bounds", "none, or 0 100")
        self.ip_style = QComboBox()
        for value, text in _IP_STYLES.items():
            self.ip_style.addItem(text, value)
        self.ip_style.currentIndexChanged.connect(
            lambda _: self._wait.start()
        )
        form.addRow(
            SETTINGS["ip_style"][0],
            with_help(self.ip_style, "ip_style"),
        )
        polarized = len(self.item.methods) > 1
        for box in (
            self.boxes["ip_smoothing"],
            self.boxes["ip_bounds"],
            self.ip_style,
        ):
            box.setEnabled(polarized)
        return page

    def _make_known(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        rock = QPushButton("Rock found in boreholes...")
        rock.setAutoDefault(False)
        rock.clicked.connect(self.ask_rock)
        box.addWidget(with_help(rock, "rock"))
        self.zones = _Rows(_ZONE, ticks=1, optional=1)
        self.borders = _Rows(_BORDER)
        for topic, table, row, text in (
            (
                "zones",
                self.zones,
                lambda: ("", "", "", "", "", 10.0, "", False),
                "Add a zone",
            ),
            ("borders", self.borders, self._next_point, "Add a point"),
        ):
            head = QHBoxLayout()
            head.addWidget(QLabel(SETTINGS[topic][0]))
            head.addStretch()
            head.addWidget(HelpButton(topic))
            box.addLayout(head)
            table.edited.connect(self._wait.start)
            box.addWidget(table)
            line = QHBoxLayout()
            add, drop = QPushButton(text), QPushButton("Delete")
            add.clicked.connect(
                lambda *_, t=table, row=row: t.add(row())
            )
            drop.clicked.connect(lambda *_, t=table: t.drop())
            for button in (add, drop):
                button.setAutoDefault(False)
                line.addWidget(button)
            line.addStretch()
            box.addLayout(line)
        return page

    def ask_rock(self) -> RockWindow:
        """Ask the depths of the rock, and write what follows."""
        self.rock = RockWindow(self.add_rock, self)
        self.rock.open()
        return self.rock

    def add_rock(
        self, places: pd.DataFrame, reach: float | None = None
    ) -> None:
        """Write a border at the top of the rock, and its zones."""
        survey = self.item.survey.select(self.item.use)
        self.fill(self.read().with_rock(survey, places, reach=reach))

    def _next_point(self) -> tuple[Any, ...]:
        last = self.borders.rowCount() - 1
        name = self.borders.item(last, 0).text() if last >= 0 else "1"
        return name, "", ""

    def fill(self, settings: wx.SectionSettings) -> None:
        """Write settings in the boxes."""
        for name, box in self.boxes.items():
            value = getattr(settings, name)
            if value == getattr(_USUAL, name):
                text = ""
            elif isinstance(value, tuple):
                text = " ".join(f"{v:g}" for v in value)
            else:
                text = write_number(value)
            box.setText(text)
        self.terrain.setCurrentIndex(
            self.terrain.findData(settings.terrain)
        )
        self.ip_style.setCurrentIndex(
            list(_IP_STYLES).index(settings.ip_style)
        )
        for table in (self.zones, self.borders):
            table.setRowCount(0)
        self._holes = settings.boreholes
        # A table can not show the corners of any shape.
        self._corners = [z for z in settings.zones if z.corners]
        for zone in settings.zones:
            if not zone.corners:
                self.add_zone(zone)
        for number, line in enumerate(settings.borders, 1):
            for x, depth in line:
                self.borders.add((number, x, depth))
        self.show_blocks()

    def add_zone(self, zone: wx.KnownZone) -> None:
        """Write one more zone in the table."""
        self.zones.add(
            (
                *(zone.resistivity, *zone.x, *zone.depth),
                *(100 * zone.error, zone.polarization, zone.sharp),
            )
        )

    def read(self) -> wx.SectionSettings:
        """Return what is written. A wrong value is an error."""
        given: dict[str, Any] = {
            "terrain": self.terrain.currentData(),
            "ip_style": self.ip_style.currentData(),
        }
        for name, box in self.boxes.items():
            text = box.text().strip()
            if not text:
                continue
            parts = [text]
            if name in _SEVERAL:
                parts = text.replace(";", " ").split()
            values = [read_number(part) for part in parts]
            if any(v is None or v != v for v in values):
                raise ValueError(
                    f"{SETTINGS[name][0]}: {text!r} is not a number."
                )
            if name in _SEVERAL:
                given[name] = values
            else:
                value = values[0]
                whole = name == "cells" and value == int(value)
                given[name] = int(value) if whole else value
        given["zones"] = [
            wx.KnownZone(
                rho,
                x=(left, right),
                depth=(top, bottom),
                error=error / 100,
                sharp=sharp,
                polarization=None if ip != ip else ip,
            )
            for rho, left, right, top, bottom, error, ip, sharp in (
                self.zones.rows()
            )
        ] + self._corners
        lines: dict[float, list[Any]] = {}
        for number, x, depth in self.borders.rows():
            lines.setdefault(number, []).append((x, depth))
        given["borders"] = list(lines.values())
        # Without its point in a border, a borehole does nothing.
        points = {point for line in lines.values() for point in line}
        given["boreholes"] = [h for h in self._holes if h in points]
        return wx.SectionSettings(**given)

    # The figure

    def show_blocks(self) -> None:
        """Draw the blocks of what is written, or say what is wrong."""
        self._wait.stop()
        try:
            settings = self.read()
            line = self.item.make_inversion(settings=settings)
            survey = self.item.survey.select(self.item.use)
            # Drawn on nothing first: the old figure stays if it fails.
            parts = line._cut(survey, settings)
        except (WatexError, ValueError) as error:
            self.note.setText(in_words(str(error)))
            self.note.setStyleSheet("color: #b3400a;")
            self._good.setEnabled(False)
            return
        self.settings, self._line = settings, line
        self._survey, blocks = survey, parts[1]
        self._good.setEnabled(True)
        self.note.setStyleSheet("")
        self.note.setText(self._remark(blocks))
        self.figure.refresh()

    def _remark(self, blocks: Any) -> str:
        count = (len(blocks.x) - 1) * (len(blocks.depth) - 1)
        data = len(self._survey)
        text = (
            f"{count} blocks for {data} measurements, down to "
            f"{blocks.depth[-1]:.3g} m."
        )
        if count > 6 * data:
            text += (
                " There are many more blocks than measurements: the "
                "section is not more exact, only slower."
            )
        if self._corners:
            text += (
                f" {len(self._corners)} known zones of another shape "
                "come from a file, and stay."
            )
        return text

    def _draw(self, ax: Any) -> None:
        self._line.plot_blocks(self._survey, ax)

    # Files and end

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open settings", self.folder, _FILTER
        )
        if path:
            self.load(path)

    def load(self, path: str | Path) -> None:
        try:
            self.fill(wx.SectionSettings.read(path))
        except (WatexError, TypeError) as error:
            self.refused.emit(in_words(str(error)))

    def save_file(self) -> None:
        name = str(Path(self.folder) / "settings.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save settings", name, _FILTER
        )
        if path:
            self.save(path)

    def save(self, path: str | Path) -> None:
        self.show_blocks()
        if not self._good.isEnabled():
            self.refused.emit(self.note.text())
            return
        try:
            self.settings.save(path)
        except OSError as error:
            self.refused.emit(f"The settings were not saved: {error}")

    def accept(self) -> None:
        self.show_blocks()
        if self._good.isEnabled():
            super().accept()


def _neighbors(survey: Any) -> np.ndarray:
    """Return the pairs of measurements that see nearly the same."""
    place = survey.pseudo_position()[["x", "depth"]].to_numpy()
    step = np.median(np.diff(np.sort(survey.electrodes["x"])))
    return (
        cKDTree(place).query_pairs(1.1 * step, output_type="ndarray").T
    )


class ErrorsWindow(QDialog):
    """How far each measurement is from the section.

    ``asked_reject`` has the rows of the table that are above the
    limit.
    """

    asked_reject = Signal(object)

    def __init__(self, item: Line, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(
            f"Errors of the measurements of {item.name}"
        )
        self.resize(760, 480)
        self.result = item.result
        self.away = np.asarray(item.result.differences_)
        self.rows = np.flatnonzero(item.use)
        self.near = _neighbors(item.result.survey_)
        top = QHBoxLayout()
        top.addWidget(QLabel("Largest difference to accept (%)"))
        self.limit = QLineEdit(f"{self.usual_limit():g}")
        self.limit.setMaximumWidth(90)
        self.limit.textChanged.connect(lambda _: self.refresh())
        top.addWidget(self.limit)
        self.alone = QCheckBox("Keep neighbors that agree")
        self.alone.setChecked(True)
        self.alone.toggled.connect(lambda _: self.refresh())
        top.addWidget(with_help(self.alone, "errors"))
        top.addStretch()
        self.reject_rows = QPushButton()
        self.reject_rows.setAutoDefault(False)
        self.reject_rows.clicked.connect(self._ask)
        top.addWidget(self.reject_rows)
        self.figure = DrawnView(
            lambda ax: self.result.plot_errors(self.value, ax)
        )
        box = QVBoxLayout(self)
        box.addLayout(top)
        box.addWidget(self.figure, 1)
        self.refresh()

    def usual_limit(self) -> float:
        """Return a limit that at most 2 percent of the data pass."""
        most = np.percentile(self.away, 98)
        return float(np.ceil(max(10, 6 * np.median(self.away), most)))

    @property
    def value(self) -> float | None:
        value = read_number(self.limit.text())
        return value if value is not None and value > 0 else None

    def far(self) -> np.ndarray:
        """Return the rows of the table to leave out.

        A bad contact spoils one measurement. If its neighbors are as
        far, and on the same side, the ground is the cause.
        """
        if self.value is None or len(self.rows) != len(self.away):
            return np.empty(0, dtype=int)
        far = self.away > self.value
        if self.alone.isChecked():
            found = self.result
            measured = found.survey_.to_frame()[
                "resistivity"
            ].to_numpy()
            side = far * np.sign(measured - found.predicted_)
            one, other = self.near
            same = side[one] * side[other] > 0
            far[one[same]] = far[other[same]] = False
        return self.rows[far]

    def refresh(self) -> None:
        count = len(self.far())
        self.reject_rows.setText(
            f"Do not use these {count} measurements"
            if count
            else "Nothing to leave out"
        )
        self.reject_rows.setEnabled(0 < count < len(self.rows))
        self.figure.refresh()

    def _ask(self) -> None:
        self.asked_reject.emit(self.far())
        self.close()
