"""Boxes for the options that watex describes, and their lists."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from .tables import read_number, write_number

_FOUND = Qt.ItemDataRole.UserRole


class WrongValueError(ValueError):
    """What the person wrote in a box can not be read."""


class OptionForm(QWidget):
    """One box for each option of a step or of a figure.

    ``changed`` comes after each change, and ``values`` reads them.
    A value that ``hide`` has for an option is not offered.
    """

    changed = Signal()

    def __init__(
        self,
        options: Iterable[Any],
        hide: dict[str, set[str]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        form = QFormLayout(self)
        form.setContentsMargins(0, 4, 0, 4)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.options = [o for o in options if o.type != "rows"]
        self.boxes: dict[str, QWidget] = {}
        for option in self.options:
            box = self._make(option, (hide or {}).get(option.name, ()))
            box.setToolTip(option.tip)
            self.boxes[option.name] = box
            if option.type == "yes":
                form.addRow(box)
                continue
            unit = f" ({option.unit})" if option.unit else ""
            form.addRow(option.title + unit, box)

    def _make(self, option: Any, hidden: Any) -> QWidget:
        if option.type == "yes":
            box = QCheckBox(option.title)
            box.setChecked(option.default)
            box.toggled.connect(self.changed)
            return box
        if option.type == "choice":
            box = QComboBox()
            for value, text in option.choices.items():
                if value not in hidden:
                    box.addItem(text, value)
            box.setCurrentIndex(max(box.findData(option.default), 0))
            box.currentIndexChanged.connect(self.changed)
            return box
        box = QLineEdit(write_number(option.default))
        box.setPlaceholderText(option.empty)
        box.textChanged.connect(self.changed)
        return box

    def values(self) -> dict[str, Any]:
        """Return the options. A text that is wrong is an error."""
        return {o.name: self._read(o) for o in self.options}

    def _read(self, option: Any) -> Any:
        box = self.boxes[option.name]
        if option.type == "yes":
            return box.isChecked()
        if option.type == "choice":
            return box.currentData()
        text = box.text().strip()
        if not text:
            return option.default
        if option.type == "text":
            return text
        value = read_number(text)
        if value is None:
            raise WrongValueError(
                f"{option.title}: {text!r} is not a number."
            )
        if option.type == "whole":
            if value != int(value):
                raise WrongValueError(
                    f"{option.title}: write a whole number."
                )
            return int(value)
        return value

    def fill(self, values: dict[str, Any]) -> None:
        """Write options in the boxes."""
        for name, value in values.items():
            box = self.boxes.get(name)
            if isinstance(box, QCheckBox):
                box.setChecked(bool(value))
            elif isinstance(box, QComboBox):
                box.setCurrentIndex(max(box.findData(value), 0))
            elif isinstance(box, QLineEdit):
                box.setText(write_number(value))


class Choices(QTreeWidget):
    """The steps or the figures, by family. ``chosen`` has one."""

    chosen = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setIndentation(14)
        self.currentItemChanged.connect(self._tell)

    def show_entries(
        self, groups: Iterable[str], entries: Iterable[Any]
    ) -> None:
        """Show other entries, and keep the chosen one if it can."""
        now, entries = self.current(), list(entries)
        self.blockSignals(True)
        self.clear()
        for group in groups:
            inside = [e for e in entries if e.group == group]
            titles = [e.title for e in inside]
            if not inside:
                continue
            head = QTreeWidgetItem(self, [group])
            head.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = head.font(0)
            font.setBold(True)
            head.setFont(0, font)
            for entry in inside:
                title = entry.title
                if titles.count(title) > 1:
                    # A table and its figure can have the same title.
                    title += f" ({entry.makes})"
                row = QTreeWidgetItem(head, [title])
                row.setData(0, _FOUND, entry)
                row.setToolTip(0, entry.tip)
            head.setExpanded(True)
        self.blockSignals(False)
        if now is not None:
            self.choose(now.name)

    def current(self) -> Any:
        row = self.currentItem()
        return row.data(0, _FOUND) if row else None

    def choose(self, name: str) -> None:
        """Select an entry by the name that watex gives it."""
        for i in range(self.topLevelItemCount()):
            head = self.topLevelItem(i)
            for j in range(head.childCount()):
                if head.child(j).data(0, _FOUND).name == name:
                    self.setCurrentItem(head.child(j))
                    return

    def leave(self) -> None:
        """Choose nothing."""
        self.setCurrentItem(None)

    def _tell(self, *_: Any) -> None:
        self.chosen.emit(self.current())
