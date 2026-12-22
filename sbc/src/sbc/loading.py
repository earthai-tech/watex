"""The picture that SBC shows while it starts."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

from . import __version__

if TYPE_CHECKING:
    from .window import MainWindow

PICTURES = Path(__file__).parent / "pictures"

# What takes time, in order, and its part of the whole time.
_STEPS = (
    ("Loading the figures", 0.15, ("matplotlib.pyplot",)),
    ("Loading the tables", 0.25, ("pandas",)),
    (
        "Loading the calculations",
        0.25,
        ("scipy.optimize", "sklearn.base"),
    ),
    ("Loading the methods of watex", 0.2, ("sbc.calculations",)),
    ("Loading the window", 0.1, ("sbc.window",)),
)
# The picture has 1440 by 810 points, and its bottom line is the bar.
_WIDTH, _LEFT, _RIGHT, _LINE = 1440, 80, 1360, 753


class Splash(QSplashScreen):
    """The splash, with a bar and the name of the step."""

    def __init__(self) -> None:
        picture = QPixmap(str(PICTURES / "splash.png"))
        screen = QApplication.primaryScreen()
        room = screen.availableGeometry().width()
        width = min(900, int(0.8 * room))
        ratio = screen.devicePixelRatio()
        picture = picture.scaledToWidth(
            round(width * ratio),
            Qt.TransformationMode.SmoothTransformation,
        )
        picture.setDevicePixelRatio(ratio)
        super().__init__(picture)
        self.scale = width / _WIDTH
        self.done = 0.0
        self.step = ""

    def tell(self, step: str, done: float) -> None:
        """Show a step, and how much is done, from 0 to 1."""
        self.step, self.done = step, done
        self.repaint()
        QApplication.processEvents()

    def drawContents(self, painter) -> None:  # noqa: N802
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(self.scale, self.scale)
        painter.setPen(Qt.PenStyle.NoPen)
        whole = QRectF(_LEFT, _LINE - 3, _RIGHT - _LEFT, 6)
        painter.setBrush(QColor("#d5dde8"))
        painter.drawRoundedRect(whole, 3, 3)
        whole.setWidth(whole.width() * self.done)
        painter.setBrush(QColor("#d9742b"))
        painter.drawRoundedRect(whole, 3, 3)
        font = QFont(painter.font())
        font.setPixelSize(17)
        painter.setFont(font)
        painter.setPen(QColor("#25364c"))
        painter.drawText(
            QRectF(300, _LINE + 8, 700, 28),
            Qt.AlignmentFlag.AlignCenter,
            f"SBC {__version__}   {self.step}",
        )


def load(splash: Splash | None = None) -> None:
    """Import what SBC needs, and tell each step."""
    done = 0.0
    for step, part, modules in _STEPS:
        if splash is not None:
            splash.tell(step, done)
        for name in modules:
            importlib.import_module(name)
        done += part
    # The figures must not depend on a file of matplotlib.
    importlib.import_module("matplotlib").rcdefaults()
    if splash is not None:
        splash.tell("Opening the window", done)


def open_window(*, picture: bool = True, **options: Any) -> MainWindow:
    """Make the window behind the splash, then show it."""
    splash = Splash() if picture else None
    if splash is not None:
        splash.show()
    try:
        load(splash)
        from .window import MainWindow

        window = MainWindow(**options)
        if splash is not None:
            splash.tell("Ready", 1.0)
        window.show()
    finally:
        # A problem must not stay hidden behind the picture.
        if splash is not None:
            splash.close()
    return window
