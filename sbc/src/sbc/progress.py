"""What a calculation does now: a bar, a log and a curve."""

from __future__ import annotations

import time
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from watex.plotting import data_color

# What a step can tell, with the words of the log.
_SAID = {"misfit": "misfit", "change": "change"}


def write_time(seconds: float) -> str:
    """Write a duration, such as ``1:05`` for 65 seconds."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02}:{seconds:02}"
    return f"{minutes}:{seconds:02}"


def describe_step(step: dict[str, Any]) -> str | None:
    """Return the line of the log, or None for a step without news."""
    values = [
        f"{word} {step[name]:.3g}"
        for name, word in _SAID.items()
        if name in step
    ]
    total, count = step["total"], step["step"]
    if not values and total and count < total:
        # One line is enough for many short steps of the same kind.
        return None
    place = f" {count}/{total}" if total else ""
    took = f"{step['seconds']:.1f} s" if values or not total else ""
    parts = [f"{step['stage']}{place}", *values, took]
    return "  " + "   ".join(part for part in parts if part)


class ProgressPage(QWidget):
    """The page "Messages": it stays there between calculations.

    ``asked_stop`` is for its button. ``ticked`` has the text of the
    bar, each second, so that a long step does not look blocked.
    """

    asked_stop = Signal()
    ticked = Signal(str)
    #: The calculation is long enough to look at it.
    lasted = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFont(
            QFontDatabase.systemFont(
                QFontDatabase.SystemFont.FixedFont
            )
        )
        self.name = QLabel()
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self.asked_stop)
        self.clock = QLabel()
        self.head = QWidget()
        head = QHBoxLayout(self.head)
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.name)
        head.addWidget(self.bar, 1)
        head.addWidget(self.clock)
        head.addWidget(self.stop)
        self.head.hide()

        self.figure = Figure(dpi=100, layout="constrained")
        self.curve = FigureCanvasQTAgg(self.figure)
        self.curve.setFixedWidth(300)
        self.curve.hide()
        left = QVBoxLayout()
        left.addWidget(self.head)
        left.addWidget(self.log)
        box = QHBoxLayout(self)
        box.setContentsMargins(4, 4, 4, 4)
        box.addLayout(left, 1)
        box.addWidget(self.curve)

        self._begin, self._told = 0.0, False
        self._state = ""
        self._stage = ""
        self._misfits: list[float] = []
        self._timer = QTimer(self, interval=1000)
        self._timer.timeout.connect(self._tick)

    def say(self, text: str) -> None:
        self.log.appendPlainText(text)
        end = self.log.verticalScrollBar()
        end.setValue(end.maximum())

    def start(self, name: str) -> None:
        self._begin, self._told = time.monotonic(), False
        self._state, self._stage, self._misfits = name, "", []
        self.name.setText(name)
        self.clock.setText("0:00")
        self.bar.setRange(0, 0)
        self.head.show()
        self.curve.hide()
        self.stop.setEnabled(True)
        self._timer.start()
        self.say(f"[{time.strftime('%H:%M:%S')}] {name}: started")

    def follow(self, step: dict[str, Any]) -> None:
        """Show one step of watex."""
        total, count = step["total"], step["step"]
        self.bar.setRange(0, total or 0)
        self.bar.setValue(count)
        self._state = step["stage"]
        if total:
            self._state += f" {count}/{total}"
        if "misfit" in step:
            self._state += f", misfit {step['misfit']:.3g}"
        self.name.setText(self._state)
        line = describe_step(step)
        if line is not None:
            self.say(line)
        if "misfit" in step:
            if step["stage"] != self._stage:
                self._stage, self._misfits = step["stage"], []
            self._misfits.append(float(step["misfit"]))
            self._draw()

    def stopping(self) -> None:
        self.stop.setEnabled(False)
        self._state = "Stopping at the next step"
        self.name.setText(self._state)

    def finish(self) -> None:
        self._timer.stop()
        self.head.hide()
        took = write_time(time.monotonic() - self._begin)
        self.say(f"[{time.strftime('%H:%M:%S')}] ended after {took}")

    def _tick(self) -> None:
        past = time.monotonic() - self._begin
        self.clock.setText(write_time(past))
        self.ticked.emit(f"{self._state}, {write_time(past)}")
        if not self._told:
            self._told = True
            self.lasted.emit()

    def _draw(self) -> None:
        """Draw how the misfit goes down."""
        if len(self._misfits) < 2:
            # One point is not a curve, so the last one stays.
            return
        self.figure.clear()
        ax = self.figure.add_subplot()
        steps = range(1, len(self._misfits) + 1)
        ax.plot(
            steps,
            self._misfits,
            "o-",
            color=data_color(),
            markersize=4,
        )
        ax.set_title(self._stage, loc="left", fontsize="small")
        ax.set_xlabel("Iteration", fontsize="small")
        ax.set_ylabel("Misfit", fontsize="small")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(labelsize="small")
        ax.grid(color="#e2e2e2", linewidth=0.6)
        self.curve.show()
        self.curve.draw_idle()
