"""The windows beside the main one: help, problems and figures."""

from __future__ import annotations

from collections.abc import Callable

from matplotlib.axes import Axes
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QListWidget,
    QMessageBox,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .help import PAGES, page, versions
from .views import DrawnView


class HelpWindow(QDialog):
    """The pages of the help. It stays open beside the work."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Help - SBC")
        self.resize(820, 600)
        self.names = QListWidget()
        self.names.setMaximumWidth(200)
        self.names.addItems(list(PAGES.values()))
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        self.names.currentRowChanged.connect(self._turn)
        copy = QPushButton("Copy the versions")
        copy.setToolTip("To join them to a question or a problem")
        copy.clicked.connect(self.copy_versions)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        middle = QHBoxLayout()
        middle.addWidget(self.names)
        middle.addWidget(self.text, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(copy)
        buttons.addStretch()
        buttons.addWidget(close)
        box = QVBoxLayout(self)
        box.addLayout(middle)
        box.addLayout(buttons)

    def open_page(self, name: str) -> None:
        self.names.setCurrentRow(list(PAGES).index(name))
        self.show()
        self.raise_()
        self.activateWindow()

    def _turn(self, row: int) -> None:
        self.text.setHtml(page(list(PAGES)[row]))

    def copy_versions(self) -> None:
        text = "\n".join(f"{k}: {v}" for k, v in versions().items())
        QApplication.clipboard().setText(text)


class FigureWindow(QDialog):
    """One figure beside the main window, such as a spectrum."""

    def __init__(
        self,
        title: str,
        function: Callable[[Axes], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        self.resize(680, 460)
        self.view = DrawnView(function)
        QVBoxLayout(self).addWidget(self.view)
        self.view.refresh()


def tell_problem(
    parent: QWidget | None, text: str, details: str, log: str
) -> None:
    """Show an error that nobody expected."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle("SBC")
    box.setText(
        "SBC met a problem that it did not expect. Your data are "
        "still here: save the project now."
    )
    box.setInformativeText(f"{text}\n\nDetails are in {log}")
    box.setDetailedText(details)
    box.exec()
