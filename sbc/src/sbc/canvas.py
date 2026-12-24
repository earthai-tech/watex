"""A figure of matplotlib inside a window of SBC."""

from __future__ import annotations

import logging

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

from watex import get_options

# Room around the sections, in inches, as watex leaves it.
_LEFT, _RIGHT, _OVER, _LEAST = 0.85, 0.3, 0.72, 1.3
UNDER_SCALE, UNDER_AXIS = 1.3, 0.62


class Toolbar(NavigationToolbar2QT):
    """Zoom, move, and save the figure."""

    toolitems = [
        item
        for item in NavigationToolbar2QT.toolitems
        if item[0]
        in ("Home", "Back", "Forward", "Pan", "Zoom", "Save")
    ]


class FigureView(QWidget):
    """Base of the windows: a figure and its toolbar.

    A subclass draws in ``draw``. ``hovered`` has the text of the
    place under the mouse, for the status bar.
    """

    hovered = Signal(str)
    #: Draw again when the size changes. Constrained layout, which
    #: the sections can not use, does it alone.
    follows_size = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = None if self.follows_size else "constrained"
        self.figure = Figure(dpi=100, layout=layout)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = Toolbar(self.canvas, self, coordinates=False)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidget(self.canvas)
        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.toolbar)
        box.addWidget(self.scroll)
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.canvas.mpl_connect(
            "axes_leave_event", lambda event: self.hovered.emit("")
        )
        self._later = QTimer(self, singleShot=True, interval=120)
        self._later.timeout.connect(self.refresh)
        if self.follows_size:
            self.canvas.mpl_connect(
                "resize_event", lambda event: self._later.start()
            )

    def refresh(self) -> None:
        """Draw everything again."""
        self.toolbar.update()
        self.figure.clear()
        try:
            self.draw()
        except Exception as error:
            # One figure that fails must not stop the rest of SBC.
            logging.getLogger("sbc").exception("Drawing failed")
            self.figure.clear()
            self.write(f"This figure can not be drawn:\n{error}")
        self.canvas.draw_idle()

    def draw(self) -> None:
        raise NotImplementedError

    def describe(self, event) -> str:
        """Return the text of the status bar for a place."""
        return event.inaxes.format_coord(event.xdata, event.ydata)

    def _hover(self, event) -> None:
        if event.inaxes is not None:
            self.hovered.emit(self.describe(event))

    def write(self, text: str) -> None:
        """Show a message instead of a figure."""
        self.figure.text(
            0.5, 0.5, text, ha="center", va="center", color="#666666"
        )

    def stack(
        self,
        under: list[float],
        least: float = _LEAST,
        columns: int = 1,
        over: float | None = None,
    ) -> list:
        """Return axes in rows, with room under each row.

        ``under`` and ``least``, the height of each, are in inches.
        ``over`` is the room of a title and of the axis under it. When
        it is given, the sides are as narrow as possible too.
        When the window is too small, it gets a scroll bar.
        """
        first, left, right = _LEFT, _LEFT, _RIGHT
        if over is None:
            over = _OVER + get_options()["ruler_gap"] / 72
        else:
            first, left, right = 0.75, 0.5, 0.15
        fixed = sum(under) + over * len(under)
        dpi = self.figure.dpi
        least = int((fixed + least * len(under)) * dpi)
        ratio = self.canvas.devicePixelRatioF()
        self.canvas.setMinimumHeight(int(least / ratio))
        width, height = self.figure.get_size_inches()
        height = max(height, least / dpi)
        tall = (height - fixed) / len(under)
        wide = (width - first + left) / columns - left - right
        axes, top = [], height
        for room in under:
            top -= over + tall
            axes += [
                self.figure.add_axes(
                    (
                        (first + i * (left + wide + right)) / width,
                        top / height,
                        max(wide / width, 0.05),
                        tall / height,
                    )
                )
                for i in range(columns)
            ]
            top -= room
        return axes
