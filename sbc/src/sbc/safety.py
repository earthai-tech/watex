"""Keep the work of the person when something goes wrong."""

from __future__ import annotations

import contextlib
import faulthandler
import logging
import os
import sys
import traceback
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, QTimer

from .project import SUFFIX, Project

LOG = logging.getLogger("sbc")
#: Time between two copies of the project (seconds).
PERIOD = 120


def home() -> Path:
    """Return the folder of SBC on this computer."""
    place = QStandardPaths.StandardLocation.AppLocalDataLocation
    return Path(QStandardPaths.writableLocation(place))


def start_log(folder: Path) -> Path | None:
    """Write the problems in a file. None if the disk refuses."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "sbc.log"
        handler = RotatingFileHandler(
            path, maxBytes=500_000, backupCount=1, encoding="utf-8"
        )
        # Qt and the solvers can stop without an error of Python.
        crash = open(folder / "crash.log", "a", encoding="utf-8")  # noqa: SIM115
        faulthandler.enable(crash)
    except OSError:
        return None
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    )
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    return path


def catch_errors(tell: Callable[[str, str], None]) -> None:
    """Show the errors that nobody expected, and keep SBC open.

    ``tell`` receives one line, and the details.
    """
    busy = False

    def hook(kind, error, trace) -> None:
        nonlocal busy
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, error, trace)
            return
        details = "".join(
            traceback.format_exception(kind, error, trace)
        )
        LOG.error(details)
        # An error of the message itself must not come back here.
        if busy:
            return
        busy = True
        try:
            tell(f"{kind.__name__}: {error}", details)
        finally:
            busy = False

    sys.excepthook = hook


class Backup(QObject):
    """A copy of the open project, for an accident.

    Each window that is open has its own copy and a lock. A copy
    without a lock comes from a program that did not close well.
    """

    def __init__(
        self,
        folder: Path,
        project: Callable[[], Project],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.folder = folder
        self._project = project
        self._saved: tuple[int, int] | None = None
        folder.mkdir(parents=True, exist_ok=True)
        count = 0
        while True:
            name = f"{os.getpid()}-{count}"
            self.path = folder / f"{name}{SUFFIX}"
            self._lock = QLockFile(str(folder / f"{name}.lock"))
            self._lock.setStaleLockTime(0)
            if not self.path.exists() and self._lock.tryLock(0):
                break
            count += 1
        self._timer = QTimer(self, interval=1000 * PERIOD)
        self._timer.timeout.connect(self.save)
        self._timer.start()

    def save(self) -> None:
        """Copy the project, if it changed since the last copy."""
        project = self._project()
        now = id(project), project.edits
        if not project.changed or not len(project):
            self.forget()
            return
        if now == self._saved:
            return
        try:
            project.write(self.path)
        except Exception:
            # The person can go on. The next copy may work.
            LOG.exception("The copy of the project failed")
            return
        self._saved = now

    def forget(self) -> None:
        """Delete the copy: the work is saved or not wanted."""
        self._saved = None
        with contextlib.suppress(OSError):
            self.path.unlink(missing_ok=True)

    def close(self) -> None:
        self._timer.stop()
        self.forget()
        self._lock.unlock()

    def lost(self) -> list[Path]:
        """Return the copies that no open window owns, newest first."""
        found = []
        for path in self.folder.glob(f"*{SUFFIX}"):
            if path == self.path:
                continue
            lock = QLockFile(str(path.with_suffix(".lock")))
            lock.setStaleLockTime(0)
            if lock.tryLock(0):
                lock.unlock()
                found.append(path)
        return sorted(
            found, key=lambda p: p.stat().st_mtime, reverse=True
        )
