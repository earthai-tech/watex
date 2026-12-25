"""Start SBC."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtNetwork import QSslSocket
from PySide6.QtWidgets import QApplication

from . import __version__
from .license import Keeper
from .licensing import LicenseWindow, may_open
from .loading import Splash, load, open_window
from .safety import home
from .updates import Updater, mark_running, start_installer

if TYPE_CHECKING:
    from .window import MainWindow

_STYLE = """
QPushButton#run {
    background: #257de0; color: white; border: none;
    border-radius: 4px; padding: 7px; font-weight: bold;
}
QPushButton#run:hover { background: #1b69c2; }
QPushButton#run:disabled { background: #a9b4c0; }
QTreeWidget::item:selected { background: #d6e6fb; color: black; }
QToolButton#help {
    border: 1px solid #a9b4c0; border-radius: 8px; color: #257de0;
    font-weight: bold; min-width: 14px; max-width: 14px;
    min-height: 14px; max-height: 14px;
}
QToolButton#help:hover { background: #d6e6fb; }
QMenuBar { background: palette(window); border: none; }
QMenuBar::item { background: transparent; padding: 6px 8px; }
QMenuBar::item:selected { background: #d6e6fb; }
QToolButton#logo {
    border: none; padding: 1px; margin: 1px 2px 1px 6px;
}
QToolBar { spacing: 2px; padding: 3px; }
QFrame#update { background: #d6e6fb; border-radius: 4px; }
QFrame#update QLabel { color: #10303f; font-weight: bold; }
"""


def make_app(arguments: list[str] | None = None) -> QApplication:
    app = QApplication.instance() or QApplication(arguments or ["SBC"])
    app.setApplicationName("SBC")
    app.setApplicationVersion(__version__)
    # The name of sbc.desktop, for the icon of the window on Linux.
    app.setDesktopFileName("sbc")
    app.setStyle("Fusion")
    app.setStyleSheet(_STYLE)
    return app


def wait(window: MainWindow, seconds: float = 300) -> None:
    """Let the window live until its calculation ends."""
    loop = QEventLoop()
    if window.worker is not None:
        # A short calculation can end before a signal is connected.
        look = QTimer()
        look.timeout.connect(
            lambda: window.worker is None and loop.quit()
        )
        look.start(20)
        QTimer.singleShot(int(seconds * 1000), loop.quit)
        loop.exec()
        look.stop()
    settle()
    if window.worker is not None:
        raise TimeoutError("The calculation did not end.")


def settle(milliseconds: int = 400) -> None:
    """Let the window draw what is waiting."""
    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()


def self_test(folder: Path) -> None:
    """Try each kind of item and keep a picture of the window.

    It tells if a packaged SBC has all that it needs.
    """
    folder.mkdir(parents=True, exist_ok=True)
    splash = Splash()
    load(splash)
    splash.grab().save(str(folder / "splash.png"))
    from . import reading
    from .window import MainWindow

    window = MainWindow(remember=False)
    window.complain = _raise
    window.show()
    logging.getLogger("sbc").addHandler(_Strict())
    for i, name in enumerate(reading.EXAMPLES, 1):
        window.example(name)
        window.invert()
        wait(window)
        window.grab().save(str(folder / f"{i}.png"))
    window.show_help("about")
    settle()
    window.help.grab().save(str(folder / "about.png"))
    keeper = Keeper(
        QSettings(str(folder / "s.ini"), QSettings.Format.IniFormat),
        folder,
    )
    LicenseWindow(keeper).grab().save(str(folder / "license.png"))
    if not QSslSocket.supportsSsl():
        raise RuntimeError("SBC can not look for a new version")
    window.project.changed = False
    window.close()


class _Strict(logging.Handler):
    """Make an error that SBC only writes stop the test."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.ERROR:
            raise RuntimeError(record.getMessage())


def _raise(text: str) -> None:
    raise RuntimeError(text)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("sbc", description=__doc__)
    parser.add_argument(
        "files", nargs="*", help="data or projects to open"
    )
    parser.add_argument(
        "--version", action="version", version=__version__
    )
    parser.add_argument(
        "--no-splash",
        action="store_true",
        help="open the window without the first picture",
    )
    parser.add_argument(
        "--self-test",
        metavar="FOLDER",
        type=Path,
        help=argparse.SUPPRESS,
    )
    options = parser.parse_args(arguments)
    app = make_app()
    if options.self_test is not None:
        try:
            self_test(options.self_test)
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
            (options.self_test / "error.txt").write_text(text)
            return 1
        return 0
    settings = QSettings("earthai-tech", "SBC")
    first_start = not settings.allKeys()
    updater = Updater(settings, home() / "updates")
    # An open file or another window means that work goes on.
    if mark_running() and not options.files:
        installer = updater.take_waiting()
        if installer is not None and start_installer(installer):
            return 0
    keeper = Keeper(settings, home())
    if not may_open(keeper):
        return 0
    window = open_window(picture=not options.no_splash)
    window.protect()
    window.show_license(keeper)
    if options.files:
        window.open_paths(options.files)
    window.watch_updates(updater, first_start=first_start)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
