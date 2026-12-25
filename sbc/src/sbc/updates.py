"""Look for a new version of SBC, and bring it.

The versions are the public releases of the repository whose tag is
such as ``sbc-v0.25.0``. SBC reads this list and sends nothing about
the person or the data.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import shutil
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from PySide6.QtCore import (
    QObject,
    QProcess,
    QProcessEnvironment,
    QSettings,
    QUrl,
    Signal,
)
from PySide6.QtNetwork import (
    QNetworkAccessManager,
    QNetworkProxyFactory,
    QNetworkReply,
    QNetworkRequest,
)

from . import __version__
from .news import number

#: The public repository that holds the installers. It must stay
#: public: every SBC that is installed looks there. The code of SBC
#: can move to a private one, whose builds are then published here.
PUBLIC = "earthai-tech/watex"
SITE = f"https://github.com/{PUBLIC}/releases"
LIST = f"https://api.github.com/repos/{PUBLIC}/releases?per_page=100"
TAG = "sbc-v"
#: The installer waits until no program has this name.
RUNNING = "SBC-earthai-tech-running"


@dataclass(frozen=True)
class Release:
    """One public version of SBC.

    ``installer`` is None when the release has no installer that SBC
    can check. The person then uses the page.
    """

    version: str
    notes: str
    page: str
    installer: str | None = None
    sha256: str = ""


def file_name(version: str) -> str:
    """Return the public file that this system needs."""
    if sys.platform == "linux":
        return "SBC-x86_64.AppImage"
    return f"SBC-{version}-setup.exe"


def read_releases(
    raw: bytes, *, site: str = SITE, after: str = __version__
) -> list[Release]:
    """Return the versions newer than ``after``, newest first.

    Raises
    ------
    ValueError
        If the answer is not a list of releases.
    """
    try:
        found = [
            _read_release(one, site)
            for one in json.loads(raw)
            if one["tag_name"].startswith(TAG)
            and not one["draft"]
            and not one["prerelease"]
        ]
    except (TypeError, KeyError, AttributeError) as error:
        raise ValueError("This is not a list of releases") from error
    now = number(after)
    return sorted(
        (one for one in found if number(one.version) > now),
        key=lambda one: number(one.version),
        reverse=True,
    )


def _read_release(one: dict, site: str) -> Release:
    version = one["tag_name"].removeprefix(TAG)
    number(version)
    page = f"{site}/tag/{TAG}{version}"
    name = file_name(version)
    for asset in one["assets"]:
        kind, _, digest = (asset.get("digest") or "").partition(":")
        if asset["name"] == name and kind == "sha256":
            # The address is made here, so that no text of the answer
            # can lead somewhere else.
            address = f"{site}/download/{TAG}{version}/{name}"
            break
    else:
        address, digest = None, ""
    return Release(version, one["body"] or "", page, address, digest)


def can_install() -> bool:
    """Say if this SBC can replace itself.

    It can when it came from its installer for Windows, or when it is
    the single file for Linux. The package ``.deb`` belongs to the
    system, which asks for a password.
    """
    if not getattr(sys, "frozen", False):
        return False
    if sys.platform == "linux":
        return _can_replace(single_file())
    return (
        sys.platform == "win32"
        and Path(sys.executable).with_name("unins000.exe").exists()
    )


def single_file() -> Path | None:
    """Return the AppImage that runs this SBC, if there is one."""
    # Another AppImage that opens SBC leaves its own name here.
    file, place = os.environ.get("APPIMAGE"), os.environ.get("APPDIR")
    inside = place and Path(sys.executable).is_relative_to(
        Path(place).resolve()
    )
    return Path(file) if file and inside else None


def _can_replace(path: Path | None) -> bool:
    return (
        path is not None
        and platform.machine() == "x86_64"
        and path.is_file()
        and os.access(path.parent, os.W_OK)
    )


def mark_running() -> bool:
    """Tell the installer that SBC is open. False if it already was."""
    if sys.platform != "win32":
        return True
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    # Windows frees it when the program ends.
    kernel.CreateMutexW(None, False, RUNNING)
    already_exists = 183
    return ctypes.get_last_error() != already_exists


class Updater(QObject):
    """Look for a version, download it and start its installer.

    Parameters
    ----------
    settings : QSettings
        What SBC remembers.
    folder : Path
        Where the installer is kept until it is used.
    """

    #: The newer versions, newest first. Empty if there is none.
    answered = Signal(object)
    #: Why the list or the installer could not be read.
    failed = Signal(str)
    #: The part of the installer that is here, from 0 to 1.
    advanced = Signal(float)
    #: The installer is here, and it is the good one.
    downloaded = Signal(object)

    def __init__(
        self,
        settings: QSettings,
        folder: Path,
        parent: QObject | None = None,
        *,
        address: str = LIST,
        site: str = SITE,
    ) -> None:
        super().__init__(parent)
        self.settings, self.folder = settings, folder
        self.address, self.site = address, site
        self._reply: QNetworkReply | None = None
        self._net: QNetworkAccessManager | None = None

    # What the person chose

    @property
    def automatic(self) -> bool:
        """Look once a day."""
        return self.settings.value("updates/auto", True, bool)

    @automatic.setter
    def automatic(self, on: bool) -> None:
        self.settings.setValue("updates/auto", on)

    def due(self, today: date | None = None) -> bool:
        """Say if SBC must look now."""
        last = self.settings.value("updates/checked", "", str)
        # Not "before": a clock can go back.
        return self.automatic and last != str(today or date.today())

    def skip(self, release: Release) -> None:
        """Say nothing more about this version."""
        self.settings.setValue("updates/skip", release.version)

    def wanted(self, release: Release) -> bool:
        """Say if the person has not answered yet on this version."""
        return release.version not in (
            self.settings.value("updates/skip", "", str),
            self.settings.value("updates/ready", "", str),
        )

    def updated_from(self, *, first_start: bool) -> str | None:
        """Return the version before an update, only once.

        None when there was no update. The text is empty when the
        version before did not write its number.
        """
        before = self.settings.value("updates/seen", "", str)
        self.settings.setValue("updates/seen", __version__)
        if before:
            with contextlib.suppress(ValueError):
                if number(before) < number(__version__):
                    return before
            return None
        return None if first_start else ""

    # The network

    @property
    def busy(self) -> bool:
        return self._reply is not None

    def _ask(self, address: str, seconds: int) -> QNetworkReply:
        if self._net is None:
            # Many offices have a proxy.
            QNetworkProxyFactory.setUseSystemConfiguration(True)
            self._net = QNetworkAccessManager(self)
        request = QNetworkRequest(QUrl(address))
        request.setHeader(
            QNetworkRequest.KnownHeaders.UserAgentHeader, "SBC"
        )
        # The time without any news, not the whole time.
        request.setTransferTimeout(1000 * seconds)
        self._reply = self._net.get(request)
        return self._reply

    def look(self) -> None:
        """Ask for the list of the versions."""
        if self.busy:
            return
        reply = self._ask(self.address, 20)
        reply.finished.connect(lambda: self._looked(reply))

    def _looked(self, reply: QNetworkReply) -> None:
        self._reply = None
        reply.deleteLater()
        if reply.error() != QNetworkReply.NetworkError.NoError:
            self.failed.emit(
                "SBC could not look for a new version. Is there an "
                f"internet connection? ({reply.errorString()})"
            )
            return
        try:
            found = read_releases(
                bytes(reply.readAll().data()), site=self.site
            )
        except ValueError:
            self.failed.emit(
                "SBC did not understand the list of the versions."
            )
            return
        self.settings.setValue("updates/checked", str(date.today()))
        self.answered.emit(found)

    def download(self, release: Release) -> None:
        """Bring the installer of a version."""
        if self.busy:
            return
        path = self._path(release.version)
        part = path.with_suffix(".part")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            file = part.open("wb")
        except OSError as error:
            self.failed.emit(f"SBC could not write: {error}")
            return
        # If SBC closes before the end, it looks again at its start.
        self.settings.remove("updates/checked")
        reply = self._ask(release.installer, 60)
        problem: list[OSError] = []

        def write() -> None:
            try:
                file.write(reply.readAll().data())
            except OSError as error:
                problem.append(error)
                reply.abort()

        def end() -> None:
            self._reply = None
            reply.deleteLater()
            good = reply.error() == QNetworkReply.NetworkError.NoError
            if good:
                write()
            with contextlib.suppress(OSError):
                file.close()
            if problem:
                text = f"SBC could not write: {problem[0]}"
            elif not good:
                text = f"The download stopped: {reply.errorString()}"
            elif _sum(part) != release.sha256:
                text = (
                    "The file is not the one that was published, so "
                    "SBC deleted it. Try again later."
                )
            else:
                part.replace(path)
                today = str(date.today())
                self.settings.setValue("updates/checked", today)
                self.downloaded.emit(release)
                return
            _delete(part)
            self.failed.emit(text)

        reply.readyRead.connect(write)
        reply.downloadProgress.connect(
            lambda done, whole: (
                whole > 0 and self.advanced.emit(done / whole)
            )
        )
        reply.finished.connect(end)

    def stop(self) -> None:
        """Leave the download."""
        if self._reply is not None:
            self._reply.abort()

    # The installer

    def _path(self, version: str) -> Path:
        end = "AppImage" if sys.platform == "linux" else "exe"
        return self.folder / f"SBC-{version}-setup.{end}"

    def keep(self, release: Release) -> None:
        """Install this version, already here, at the next start."""
        self.settings.setValue("updates/sum", release.sha256)
        self.settings.setValue("updates/ready", release.version)

    def take_waiting(self) -> Path | None:
        """Return the installer to use at this start, if there is one.

        It is given only once. If it fails, SBC opens as before and
        looks for the version again.
        """
        version = self.settings.value("updates/ready", "", str)
        wanted = self.settings.value("updates/sum", "", str)
        for name in ("ready", "sum"):
            self.settings.remove(f"updates/{name}")
        self.settings.sync()
        path = None
        with contextlib.suppress(ValueError, OSError):
            if number(version) > number(__version__):
                found = self._path(version)
                if _sum(found) == wanted:
                    path = found
        for old in self._installers():
            if old != path:
                _delete(old)
        return path

    def _installers(self) -> Iterator[Path]:
        for end in ("exe", "AppImage", "part"):
            yield from self.folder.glob(f"SBC-*-setup.{end}")

    def install(self, version: str) -> bool:
        """Start the installer. SBC must then close."""
        return start_installer(self._path(version))


def start_installer(path: Path) -> bool:
    """Run an installer that waits for SBC, and opens it again."""
    if sys.platform == "linux":
        return _replace(path, single_file())
    place = Path(sys.executable).parent
    done = QProcess.startDetached(
        str(path),
        ["/SILENT", "/NORESTART", "/REOPEN=1", f"/DIR={place}"],
    )
    # PySide gives the number of the process too.
    return done[0] if isinstance(done, tuple) else done


def _replace(new: Path, old: Path | None) -> bool:
    """Put the new single file in the place of the old, and open it."""
    if old is None:
        return False
    # A link must go on pointing to the file.
    old = old.resolve()
    beside = old.with_name(f".{old.name}.new")
    try:
        shutil.copyfile(new, beside)
        beside.chmod(old.stat().st_mode | 0o100)
        # The old one stays on the disk until its windows are closed.
        beside.replace(old)
    except OSError:
        _delete(beside)
        return False
    process = QProcess()
    process.setProgram(str(old))
    around = QProcessEnvironment.systemEnvironment()
    # Without it, the new program looks for the files of this one.
    around.insert("PYINSTALLER_RESET_ENVIRONMENT", "1")
    process.setProcessEnvironment(around)
    done = process.startDetached()
    return done[0] if isinstance(done, tuple) else done


def _sum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _delete(path: Path) -> None:
    # Windows keeps a file that is still open. The next start does it.
    with contextlib.suppress(OSError):
        path.unlink()
