"""The window where the ground of a line is read or written."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from watex.exceptions import WatexError
from watex.io._table import read_table

from .panels import HelpButton, with_help
from .project import Line
from .reading import clean_ground, read_ground
from .tables import DataTable, read_number
from .views import DrawnView, draw_ground

_TITLES = {"x": "Distance (m)", "elevation": "Elevation (m)"}
_FILTER = (
    "Tables (*.csv *.txt *.dat *.xlsx *.xlsm *.xls);;All files (*)"
)


def ask_sheet(
    path: Path, parent: QWidget | None = None
) -> tuple[str | None, bool]:
    """Return the sheet to open, and False if the person gives up."""
    if path.suffix.lower() not in (".xlsx", ".xlsm", ".xls"):
        return None, True
    with pd.ExcelFile(path) as book:
        names = [str(name) for name in book.sheet_names]
    if len(names) == 1:
        return names[0], True
    return QInputDialog.getItem(
        parent, path.name, "Sheet to open", names, editable=False
    )


def read_points(text: str) -> pd.DataFrame | None:
    """Read two columns that were copied. None if they are not."""
    rows = []
    for line in text.strip().splitlines():
        # A comma can be a decimal mark, so it separates last.
        parts = re.split(r"[\t;]|\s+", line.strip())
        parts = [p for p in parts if p]
        if len(parts) == 1:
            parts = line.split(",")
        values = [read_number(p.strip(",")) for p in parts]
        if len(values) == 2 and None not in values:
            rows.append(values)
        elif rows:
            return None
    if not rows:
        return None
    return pd.DataFrame(rows, columns=list(_TITLES), dtype=float)


class TopographyDialog(QDialog):
    """Read, write and see the ground of a line.

    After it is accepted, ``values`` has what the line needs.
    """

    refused = Signal(str)

    def __init__(
        self, item: Line, folder: str = "", parent=None
    ) -> None:
        super().__init__(parent)
        self.item, self.folder = item, folder
        self.setWindowTitle(f"Topography of {item.name}")
        self.resize(860, 560)
        given = item.ground
        if given is None and np.ptp(item.own_ground["elevation"]) > 0:
            given = item.own_ground
        if given is None or np.ptp(given["elevation"]) == 0:
            given = pd.DataFrame(columns=list(_TITLES), dtype=float)
        self.points = given.reset_index(drop=True)

        self._file: tuple[Path, str | None] | None = None
        box = QVBoxLayout(self)
        top = QHBoxLayout()
        for text, run in (
            ("Open a file...", self.open_file),
            ("Paste", self.paste),
        ):
            button = QPushButton(text)
            button.clicked.connect(lambda *_, run=run: run())
            top.addWidget(button)
        self._chosen = {}
        self._columns = QWidget()
        inside = QHBoxLayout(self._columns)
        inside.setContentsMargins(0, 0, 0, 0)
        for name, title in _TITLES.items():
            inside.addWidget(QLabel(title.removesuffix(" (m)")))
            choice = QComboBox()
            choice.currentIndexChanged.connect(self._read_columns)
            self._chosen[name] = choice
            inside.addWidget(choice)
        self._columns.hide()
        top.addWidget(self._columns)
        top.addStretch()
        top.addWidget(HelpButton("topography"))
        box.addLayout(top)

        middle = QHBoxLayout()
        left = QVBoxLayout()
        self.table = DataTable(
            _TITLES, tuple(_TITLES), self._write, self
        )
        self.table.refused.connect(self.refused)
        self.view = QTableView()
        self.view.setModel(self.table)
        self.view.setMaximumWidth(280)
        QShortcut(QKeySequence.StandardKey.Paste, self, self.paste)
        left.addWidget(self.view)
        rows = QHBoxLayout()
        for text, run in (
            ("Add a row", self.add_row),
            ("Delete rows", self.delete_rows),
            ("Flat ground", self.clear),
        ):
            button = QPushButton(text)
            button.clicked.connect(lambda *_, run=run: run())
            rows.addWidget(button)
        left.addLayout(rows)
        middle.addLayout(left)
        self.figure = DrawnView(self._draw)
        middle.addWidget(self.figure, 1)
        box.addLayout(middle)

        self.slope = QCheckBox("Distances measured on the slope")
        self.slope.setChecked(item.along_ground)
        box.addWidget(with_help(self.slope, "along_ground"))
        self.note = QLabel()
        self.note.setWordWrap(True)
        box.addWidget(self.note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self._show()

    @property
    def values(self) -> dict[str, Any]:
        """What :meth:`Line.change` needs."""
        points = self.points.dropna()
        if points.empty:
            own = self.item.own_ground
            flat = None
            if np.ptp(own["elevation"]) > 0:
                flat = own.assign(elevation=0.0)
            return {"ground": flat, "along_ground": False}
        return {
            "ground": clean_ground(points),
            "along_ground": self.slope.isChecked(),
        }

    def accept(self) -> None:
        try:
            _ = self.values
        except WatexError as error:
            self.refused.emit(str(error))
            return
        super().accept()

    # The points

    def _show(self) -> None:
        self.table.show(self.points)
        self.figure.refresh()
        self.note.setText(self._remark())

    def _remark(self) -> str:
        points = self.points.dropna()
        if points.empty:
            return "Without points, the ground is flat."
        places = self.item.places
        low, high = points["x"].min(), points["x"].max()
        if places.min() < low or places.max() > high:
            return (
                f"The points go from {low:g} to {high:g} m and the "
                f"electrodes from {places.min():g} to "
                f"{places.max():g} m. Outside of the points, the "
                "ground is taken as flat."
            )
        return f"{len(points)} points cover all the electrodes."

    def _draw(self, ax) -> None:
        places = self.item.places
        points = self.points.dropna().groupby("x", as_index=False)
        points = points["elevation"].mean()
        if points.empty:
            points = pd.DataFrame(
                {"x": [places.min(), places.max()], "elevation": 0.0}
            )
        height = np.interp(places, points["x"], points["elevation"])
        draw_ground(
            ax,
            points,
            pd.DataFrame({"x": places, "elevation": height}),
        )

    def _write(self, row: int, name: str, value: float) -> bool:
        self.points.loc[row, name] = value
        self.figure.refresh()
        self.note.setText(self._remark())
        return True

    def add_row(self) -> None:
        self.points.loc[len(self.points)] = [np.nan, np.nan]
        self._show()
        self.view.scrollToBottom()

    def delete_rows(self) -> None:
        rows = self.view.selectionModel().selection().indexes()
        self.points = self.points.drop(
            index=list({i.row() for i in rows})
        ).reset_index(drop=True)
        self._show()

    def clear(self) -> None:
        self.points = self.points.iloc[:0].copy()
        self._columns.hide()
        self._show()

    def paste(self) -> None:
        found = read_points(QApplication.clipboard().text())
        if found is None:
            self.refused.emit(
                "Copy two columns of numbers first: the distance and "
                "the elevation."
            )
            return
        self.points = found
        self._columns.hide()
        self._show()

    # Files

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open the topography", self.folder, _FILTER
        )
        if not path:
            return
        self.folder = str(Path(path).parent)
        try:
            sheet, good = ask_sheet(Path(path), self)
            if good:
                self.read(Path(path), sheet)
        except Exception as error:
            self.refused.emit(f"This file can not be read: {error}")

    def read(self, path: Path, sheet: str | None = None) -> None:
        """Read a file, and offer its columns."""
        if sheet is None:
            # Two columns of numbers without names are clear enough.
            text = path.read_text(encoding="utf-8", errors="replace")
            first = read_points(text.strip().split("\n")[0])
            points = None if first is None else read_points(text)
            if points is not None:
                self.points = points
                self._columns.hide()
                self._show()
                return
        table, _ = read_table(path, sheet=sheet)
        names = list(table)
        self._file = path, sheet
        for choice in self._chosen.values():
            choice.blockSignals(True)
            choice.clear()
            choice.addItem("Choose", None)
            for name in names:
                choice.addItem(str(name), name)
        try:
            found = read_ground(path, sheet=sheet)
        except WatexError:
            found = None
        for choice in self._chosen.values():
            choice.blockSignals(False)
        self._columns.show()
        if found is not None:
            self.points = found
            self._show()
            return
        self.note.setText(
            "Choose the columns of the distance and of the elevation."
        )

    def _read_columns(self) -> None:
        columns = tuple(c.currentData() for c in self._chosen.values())
        if self._file is None or None in columns:
            return
        try:
            path, sheet = self._file
            self.points = read_ground(
                path, columns=columns, sheet=sheet
            )
        except WatexError as error:
            self.refused.emit(str(error))
            return
        self._show()
