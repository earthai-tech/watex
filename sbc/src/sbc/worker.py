"""Run a long calculation while the window stays alive."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QThread, Signal

from watex.api import listen


class StoppedError(Exception):
    """The person pressed Stop."""


class Worker(QThread):
    """One calculation in another thread.

    Signals
    -------
    progressed(dict)
        A step of watex: its stage, step, total, and values.
    noted(str)
        A warning of the calculation.
    succeeded(object)
        What the function returned.
    failed(object)
        The error, or :class:`StoppedError`.
    """

    progressed = Signal(object)
    noted = Signal(str)
    succeeded = Signal(object)
    failed = Signal(object)

    def __init__(self, function: Callable[[], Any], parent=None):
        super().__init__(parent)
        self._function = function
        self._stop = False

    def stop(self) -> None:
        """Ask to stop. It happens at the next step."""
        self._stop = True

    def check(self) -> None:
        if self._stop:
            raise StoppedError

    def _follow(self, step: dict[str, Any]) -> None:
        self.check()
        self.progressed.emit(step)

    def run(self) -> None:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                with listen(self._follow):
                    result = self._function()
                self.check()
        except Exception as error:  # shown to the person
            self.failed.emit(error)
            return
        for text in dict.fromkeys(
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning)
        ):
            self.noted.emit(text)
        self.succeeded.emit(result)
