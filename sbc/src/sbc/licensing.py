"""The window that shows the license and asks for the key."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .icons import icon
from .license import CONTACT, Keeper, LicenseError, computer_code


class LicenseWindow(QDialog):
    """Tell the days that are left, and take a key.

    Parameters
    ----------
    keeper : Keeper
        What SBC remembers.
    parent : QWidget, optional
        The main window, or None before SBC opens.
    """

    def __init__(
        self, keeper: Keeper, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.keeper = keeper
        self.setWindowTitle("License - SBC")
        self.setWindowIcon(icon("app"))
        self.setMinimumWidth(560)
        self.state = QLabel()
        self.state.setTextFormat(Qt.TextFormat.PlainText)
        self.state.setWordWrap(True)
        font = self.state.font()
        font.setPointSizeF(1.25 * font.pointSizeF())
        font.setBold(True)
        self.state.setFont(font)
        how = QLabel(
            "To use SBC after the free month, ask its author, "
            "Laurent Kouadio, for a key. Send your name to "
            f'<a href="mailto:{CONTACT}?subject=License key for SBC">'
            f"{CONTACT}</a>, with the code of this computer:"
        )
        how.setWordWrap(True)
        how.setOpenExternalLinks(True)
        code = QLabel(computer_code())
        code.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        copy = QPushButton("Copy the request")
        copy.setToolTip("A message to send, with the code in it")
        copy.clicked.connect(self.copy_request)
        line = QHBoxLayout()
        line.addWidget(code)
        line.addStretch()
        line.addWidget(copy)
        self.key = QPlainTextEdit()
        self.key.setPlaceholderText(
            "Paste the whole key here: SBC-..."
        )
        self.key.setFixedHeight(96)
        self.key.textChanged.connect(self._typed)
        self.answer = QLabel()
        self.answer.setTextFormat(Qt.TextFormat.PlainText)
        self.answer.setWordWrap(True)
        self.use = QPushButton("Use this key")
        self.use.setDefault(True)
        self.use.setEnabled(False)
        self.use.clicked.connect(self.use_key)
        self.leave = QPushButton()
        self.leave.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.leave)
        buttons.addWidget(self.use)
        box = QVBoxLayout(self)
        box.setSpacing(12)
        for part in (self.state, how, line, self.key, self.answer):
            if part is line:
                box.addLayout(line)
            else:
                box.addWidget(part)
        box.addLayout(buttons)
        self.refresh()

    def refresh(self) -> None:
        """Show what is true now."""
        status = self.keeper.status()
        self.state.setText(status.text or "SBC does not need a key.")
        self.leave.setText("Close" if status.allowed else "Quit SBC")

    def copy_request(self) -> None:
        """Put a message for the author in the clipboard."""
        QApplication.clipboard().setText(
            "Hello,\n\nI would like a license key for SBC "
            f"{__version__}.\n\nName: \nOrganization: \n"
            f"Code of the computer: {computer_code()}\n"
        )
        self.answer.setText(
            f"Copied. Paste it in a message to {CONTACT}."
        )

    def use_key(self) -> None:
        """Keep the key if it is good, or say why it is not."""
        try:
            license = self.keeper.accept(self.key.toPlainText())
        except LicenseError as error:
            self.answer.setText(str(error))
            return
        self.refresh()
        self.answer.setText(f"Thank you, {license.name}.")
        self.accept()

    def _typed(self) -> None:
        self.use.setEnabled(bool(self.key.toPlainText().strip()))


def may_open(keeper: Keeper) -> bool:
    """Ask for a key if the free month has ended."""
    if keeper.status().allowed:
        return True
    window = LicenseWindow(keeper)
    window.exec()
    return keeper.status().allowed
