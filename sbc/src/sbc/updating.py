"""The bar and the window that tell a new version."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QTextDocument
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .news import read_news
from .updates import Release, Updater, can_install

_HOW = (
    "https://watex.readthedocs.io/en/latest/app/start/install.html"
    "#app-update"
)


class UpdateBar(QFrame):
    """One line above the work. It waits, and stops nobody."""

    opened = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("update")
        self.text = QLabel()
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.see = QPushButton("See what is new")
        self.see.clicked.connect(self.opened)
        self.see.clicked.connect(self.hide)
        self.leave = QToolButton(text="\u2715")
        self.leave.setAutoRaise(True)
        self.leave.setToolTip("Not today")
        self.leave.clicked.connect(self.hide)
        line = QHBoxLayout(self)
        line.setContentsMargins(10, 4, 6, 4)
        line.addWidget(self.text)
        line.addWidget(self.see)
        line.addStretch()
        line.addWidget(self.leave)
        self.hide()

    def tell(self, release: Release) -> None:
        self.text.setText(f"SBC {release.version} is available.")
        self.show()


class UpdateWindow(QDialog):
    """What a new version brings, and when to install it."""

    #: Close SBC and install this version.
    chosen = Signal(object)
    #: Something to write in the messages.
    told = Signal(str)

    def __init__(
        self, updater: Updater, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.updater = updater
        self.release: Release | None = None
        self._now = False
        self.setWindowTitle("Updates - SBC")
        self.resize(620, 460)
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        font = self.title.font()
        font.setPointSizeF(1.35 * font.pointSizeF())
        font.setBold(True)
        self.title.setFont(font)
        self.state = QLabel()
        self.state.setTextFormat(Qt.TextFormat.PlainText)
        self.state.setWordWrap(True)
        self.notes = QTextBrowser()
        self.notes.setOpenExternalLinks(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.auto = QCheckBox("Look for a new version once a day")
        self.auto.setChecked(updater.automatic)
        self.auto.setToolTip(
            "SBC reads the public list of its versions on GitHub. It "
            "sends nothing about you or your data"
        )
        self.auto.toggled.connect(self._automatic)
        self.skip = QPushButton("Skip this version")
        self.skip.clicked.connect(self._skip)
        self.later = QPushButton("At the next start")
        self.later.setToolTip(
            "SBC downloads it now, and installs it when you open it "
            "again"
        )
        self.later.clicked.connect(lambda: self._bring(False))
        self.now = QPushButton("Update now")
        self.now.setToolTip(
            "SBC asks to save your project, closes, and opens again"
        )
        self.now.clicked.connect(lambda: self._bring(True))
        self.page = QPushButton("How to update")
        self.page.clicked.connect(self._open_page)
        self.cancel = QPushButton("Stop the download")
        self.cancel.clicked.connect(updater.stop)
        self.leave = QPushButton("Close")
        self.leave.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addWidget(self.skip)
        buttons.addStretch()
        for button in (
            *(self.cancel, self.later, self.now, self.page),
            self.leave,
        ):
            buttons.addWidget(button)
        box = QVBoxLayout(self)
        for part in (
            *(self.title, self.state, self.notes, self.bar),
            self.auto,
        ):
            box.addWidget(part)
        box.addLayout(buttons)
        updater.answered.connect(self.show_versions)
        updater.failed.connect(self._failed)
        updater.advanced.connect(
            lambda part: self.bar.setValue(round(100 * part))
        )
        updater.downloaded.connect(self._downloaded)
        self._offer("")

    def _offer(self, how: str) -> None:
        """Show only the buttons of this moment."""
        new, busy = how == "new", how == "busy"
        direct = (
            self.release is not None
            and self.release.installer is not None
            and can_install()
        )
        self.skip.setVisible(new)
        self.later.setVisible(new and direct)
        self.now.setVisible(new and direct)
        self.page.setVisible(new and not direct)
        self.leave.setVisible(not busy)
        self.cancel.setVisible(busy)
        self.bar.setVisible(busy)
        self.now.setDefault(new and direct)

    def look(self) -> None:
        """Ask now, because the person wants to know."""
        if not self.updater.busy:
            self.release = None
            self.title.setText("Looking for a new version...")
            self.state.clear()
            self.notes.clear()
            self._offer("")
            self.updater.look()

    def show_versions(self, found: list[Release]) -> None:
        """Tell all that changed since the version of the person."""
        if not found:
            self.release = None
            self.title.setText("You have the newest version.")
            self.state.setText(f"This is SBC {__version__}.")
            self._write({__version__: read_news()[__version__]})
            self._offer("")
            return
        self.release = found[0]
        self.title.setText(f"SBC {self.release.version} is available")
        self.state.setText(f"You have SBC {__version__}.")
        self._write({one.version: one.notes for one in found})
        self._offer("new")

    def _write(self, notes: dict[str, str]) -> None:
        text = "\n\n".join(
            f"### SBC {version}\n\n{note}"
            for version, note in notes.items()
        )
        # A text from the network must not bring HTML.
        self.notes.document().setMarkdown(
            text, QTextDocument.MarkdownFeature.MarkdownNoHTML
        )

    def _automatic(self, on: bool) -> None:
        self.updater.automatic = on

    def _skip(self) -> None:
        self.updater.skip(self.release)
        self.close()

    def _open_page(self) -> None:
        # The program without installation takes its new files there.
        frozen = getattr(sys, "frozen", False)
        QDesktopServices.openUrl(
            QUrl(self.release.page if frozen else _HOW)
        )

    def _bring(self, now: bool) -> None:
        self._now = now
        self.bar.setValue(0)
        self.state.setText("Downloading. You can go on working.")
        self._offer("busy")
        self.updater.download(self.release)

    def _downloaded(self, release: Release) -> None:
        if self._now:
            self._offer("new")
            self.chosen.emit(release)
            return
        self.updater.keep(release)
        text = (
            f"SBC {release.version} is here. SBC installs it the next "
            "time that you open it."
        )
        self.state.setText(text)
        self.told.emit(text)
        self._offer("")

    def _failed(self, text: str) -> None:
        if self.release is None:
            self.title.setText("No answer")
        self.state.setText(text)
        self._offer("new" if self.release is not None else "")
