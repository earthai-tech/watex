"""Tables of measurements and of layers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QBrush, QColor

Role = Qt.ItemDataRole
_GRAY = QColor("#9a9a9a")


def write_number(value: Any) -> str:
    """Write a number with four digits, and nothing for a NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{value:.4g}" if abs(value) < 1e4 else f"{value:.0f}"
    return str(value)


def read_number(text: Any) -> float | None:
    """Read a number, with a decimal point or comma. None if wrong."""
    text = str(text).strip().replace(",", ".")
    if not text:
        return float("nan")
    try:
        value = float(text)
    except ValueError:
        return None
    return value if np.isfinite(value) else None


class DataTable(QAbstractTableModel):
    """Show a DataFrame. Some columns can be edited.

    Parameters
    ----------
    titles : dict
        Column of the table: its title. Only these are shown.
    editable : tuple of str
        Columns that the person can write in. ``use`` is a box to
        tick.
    write : callable
        Called with the row, the column and the value. It changes the
        data, and returns False to refuse.
    """

    refused = Signal(str)

    def __init__(
        self,
        titles: dict[str, str] | None = None,
        editable: tuple[str, ...] = (),
        write: Callable[[int, str, Any], bool] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._titles = titles or {}
        self._editable = editable
        self._write = write
        self._data = pd.DataFrame(columns=list(self._titles))

    def show(
        self,
        data: pd.DataFrame,
        titles: dict[str, str] | None = None,
        editable: tuple[str, ...] = (),
        write: Callable[[int, str, Any], bool] | None = None,
    ) -> None:
        """Show other data, and other columns with ``titles``."""
        self.beginResetModel()
        if titles is not None:
            self._titles, self._editable = titles, editable
            self._write = write
        self._data = data
        self.endResetModel()

    def rowCount(self, parent=None) -> int:  # noqa: N802
        inside = parent is not None and parent.isValid()
        return 0 if inside else len(self._data)

    def columnCount(self, parent=None) -> int:  # noqa: N802
        inside = parent is not None and parent.isValid()
        return 0 if inside else len(self._titles)

    def _at(self, index: QModelIndex) -> tuple[str, Any]:
        name = list(self._titles)[index.column()]
        return name, self._data[name].iloc[index.row()]

    def data(self, index: QModelIndex, role: int = Role.DisplayRole):
        if not index.isValid():
            return None
        name, value = self._at(index)
        if name == "use":
            if role == Role.CheckStateRole:
                ticked = Qt.CheckState.Checked
                return ticked if value else Qt.CheckState.Unchecked
            return None
        if role in (Role.DisplayRole, Role.EditRole):
            return write_number(value)
        if role == Role.TextAlignmentRole and isinstance(value, str):
            return Qt.AlignmentFlag.AlignLeft.value | (
                Qt.AlignmentFlag.AlignVCenter.value
            )
        if role == Role.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignRight.value | (
                Qt.AlignmentFlag.AlignVCenter.value
            )
        if role == Role.ForegroundRole and self._editable:
            masked = (
                "use" in self._data
                and not self._data["use"].iloc[index.row()]
            )
            if masked or name not in self._editable:
                return QBrush(_GRAY)
        return None

    def headerData(  # noqa: N802
        self, section: int, orientation, role: int = Role.DisplayRole
    ):
        if role != Role.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return list(self._titles.values())[section]
        return str(section + 1)

    def flags(self, index: QModelIndex):
        flags = super().flags(index)
        if not index.isValid():
            return flags
        name = list(self._titles)[index.column()]
        if name not in self._editable:
            return flags
        if name == "use":
            return flags | Qt.ItemFlag.ItemIsUserCheckable
        return flags | Qt.ItemFlag.ItemIsEditable

    def setData(  # noqa: N802
        self, index: QModelIndex, value: Any, role: int = Role.EditRole
    ) -> bool:
        if not index.isValid() or self._write is None:
            return False
        name, _ = self._at(index)
        if name == "use" and role == Role.CheckStateRole:
            value = Qt.CheckState(value) == Qt.CheckState.Checked
        elif role == Role.EditRole:
            text, value = value, read_number(value)
            if value is None:
                self.refused.emit(f"{text!r} is not a number.")
                return False
        else:
            return False
        return self._write(index.row(), name, value)
