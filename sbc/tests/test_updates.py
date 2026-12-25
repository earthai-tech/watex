"""The new versions of SBC: the list, the download, the window."""

import hashlib
import json
import re
import sys
import threading
import time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QEventLoop, QObject, QSettings, QTimer
from sbc.news import number, read_news
from sbc.updates import TAG, Updater, file_name, read_releases

from sbc import __version__, updates, updating

ROOT = Path(__file__).parents[2]
PROGRAM = b"an installer" * 5000
SUM = hashlib.sha256(PROGRAM).hexdigest()
NEW, NEWER = "90.0.0", "91.2.0"


def a_release(version, *, digest=f"sha256:{SUM}", **changes):
    name = file_name(version)
    values = {
        "tag_name": f"{TAG}{version}",
        "draft": False,
        "prerelease": False,
        "body": f"- News of {version} <b>bold</b>",
        "assets": [{"name": name, "digest": digest}],
    }
    return values | changes


class Site:
    """A small GitHub on this computer."""

    def __init__(self):
        self.pages, self.asked = {}, []
        site = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                site.asked.append(dict(self.headers))
                page = site.pages.get(self.path)
                self.send_response(200 if page is not None else 404)
                self.send_header("Content-Length", len(page or b""))
                self.end_headers()
                self.wfile.write(page or b"")

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(
            target=self.server.serve_forever, daemon=True
        ).start()

    def publish(self, *releases):
        self.pages["/list"] = json.dumps(releases).encode()
        for one in releases:
            tag = one["tag_name"]
            for asset in one["assets"]:
                path = f"/download/{tag}/{asset['name']}"
                self.pages[path] = PROGRAM


@pytest.fixture
def site(monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    found = Site()
    yield found
    found.server.shutdown()


@pytest.fixture
def updater(app, site, tmp_path):
    path = str(tmp_path / "settings.ini")
    # An owner, as the window of SBC. Without one, Python can delete
    # the network of Qt from the thread of the small server.
    owner = QObject()
    yield Updater(
        QSettings(path, QSettings.Format.IniFormat),
        tmp_path / "updates",
        owner,
        address=f"{site.address}/list",
        site=site.address,
    )
    shiboken6.delete(owner)


@pytest.fixture
def installed(monkeypatch):
    """SBC of the installer, and what it starts."""
    started = []
    monkeypatch.setattr(updating, "can_install", lambda: True)
    monkeypatch.setattr(
        updates,
        "start_installer",
        lambda path: started.append(path) or True,
    )
    return started


def until(*signals, act):
    """Do something and return what the first signal says."""
    loop, said = QEventLoop(), []
    for signal in signals:
        signal.connect(lambda what: (said.append(what), loop.quit()))
    QTimer.singleShot(10_000, loop.quit)
    act()
    if not said:
        loop.exec()
    assert said, "No answer"
    return said[0]


def look(updater):
    return until(updater.answered, updater.failed, act=updater.look)


def test_only_the_newer_versions_of_sbc(site):
    raw = json.dumps(
        [
            a_release(NEW),
            a_release(NEWER),
            a_release("92.0.0", draft=True),
            a_release("93.0.0", prerelease=True),
            a_release("0.1.0"),
            a_release(__version__),
            a_release(NEW, tag_name="v94.0.0"),
        ]
    )
    found = read_releases(raw)
    assert [one.version for one in found] == [NEWER, NEW]
    assert found[0].sha256 == SUM
    assert found[0].installer.startswith("https://github.com/")


def test_an_installer_without_a_sum_is_not_used():
    raw = json.dumps([a_release(NEW, digest=None)])
    assert read_releases(raw)[0].installer is None


@pytest.mark.parametrize(
    "raw",
    ["", "{", "[1]", '{"message": "limit"}', '[{"tag_name": 3}]']
    + [json.dumps([a_release("1/../2")])],
)
def test_a_strange_answer_is_refused(raw):
    with pytest.raises(ValueError):
        read_releases(raw)


def test_look_once_a_day_and_send_nothing(updater, site):
    assert updater.due()
    site.publish(a_release(NEW))
    assert look(updater)[0].version == NEW
    assert site.asked[0]["User-Agent"] == "SBC"
    assert not updater.due()
    assert updater.due(date.today() + timedelta(1))
    updater.automatic = False
    assert not updater.due(date.today() + timedelta(1))


def test_without_internet_it_tries_again(updater):
    assert "could not look" in look(updater)
    assert updater.due()


def test_install_at_the_next_start(updater, site):
    site.publish(a_release(NEW))
    release = look(updater)[0]
    said = until(
        updater.downloaded,
        updater.failed,
        act=lambda: updater.download(release),
    )
    assert said == release
    updater.keep(release)
    assert not updater.wanted(release)
    path = updater.take_waiting()
    assert path.read_bytes() == PROGRAM
    # If it fails, SBC opens the time after, without the file.
    assert updater.take_waiting() is None
    assert not path.exists()
    assert updater.wanted(release)


def test_a_waiting_file_that_changed_is_not_used(updater, site):
    site.publish(a_release(NEW))
    release = look(updater)[0]
    until(updater.downloaded, act=lambda: updater.download(release))
    updater.keep(release)
    path = updater._path(NEW)
    path.write_bytes(b"other")
    assert updater.take_waiting() is None
    assert not path.exists()


@pytest.mark.parametrize("case", ["other", "missing"])
def test_a_bad_download_leaves_no_file(updater, site, case):
    site.publish(a_release(NEW))
    release = look(updater)[0]
    path = f"/download/{TAG}{NEW}/{file_name(NEW)}"
    if case == "other":
        site.pages[path] = b"not the installer"
    else:
        del site.pages[path]
    text = until(
        updater.downloaded,
        updater.failed,
        act=lambda: updater.download(release),
    )
    assert ("not the one" in text) == (case == "other")
    assert not list(updater.folder.iterdir())
    assert updater.due()


def test_the_news_come_once_after_an_update(updater):
    assert updater.updated_from(first_start=True) is None
    assert updater.updated_from(first_start=False) is None
    updater.settings.setValue("updates/seen", "0.1.0")
    assert updater.updated_from(first_start=False) == "0.1.0"
    assert updater.updated_from(first_start=False) is None
    # The versions before 0.25 wrote no number.
    updater.settings.remove("updates/seen")
    assert updater.updated_from(first_start=False) == ""


def test_the_bar_waits_and_the_window_tells_all(
    window, updater, site, installed
):
    site.publish(a_release(NEW), a_release(NEWER))
    window.watch_updates(updater, first_start=True)
    assert window.help is None
    look(updater)
    assert window.update_bar.isVisible()
    assert NEWER in window.update_bar.text.text()
    assert not window.updates.isVisible()
    window.update_bar.see.click()
    assert not window.update_bar.isVisible()
    text = window.updates.notes.toPlainText()
    assert f"News of {NEW}" in text and f"News of {NEWER}" in text
    window.updates.skip.click()
    look(updater)
    assert not window.update_bar.isVisible()
    # The person can still ask for it.
    until(updater.answered, act=window.look_for_updates)
    assert window.updates.now.isVisible()


def test_update_now_closes_and_installs(
    window, updater, site, installed, monkeypatch
):
    site.publish(a_release(NEW))
    window.watch_updates(updater, first_start=True)
    until(updater.answered, act=window.look_for_updates)
    # The person can keep the window, to save the project.
    monkeypatch.setattr(window, "close", lambda: False)
    until(updater.downloaded, act=window.updates.now.click)
    assert not installed
    assert window.updates.now.isVisible()
    monkeypatch.setattr(window, "close", lambda: True)
    until(updater.downloaded, act=window.updates.now.click)
    assert installed == [updater._path(NEW)]


def test_at_the_next_start_from_the_window(
    window, updater, site, installed
):
    site.publish(a_release(NEW))
    window.watch_updates(updater, first_start=True)
    until(updater.answered, act=window.look_for_updates)
    until(updater.downloaded, act=window.updates.later.click)
    assert "next time" in window.messages.toPlainText()
    assert updater.take_waiting() is not None
    assert not installed


def test_without_the_installer_the_window_opens_a_page(
    window, updater, site, monkeypatch
):
    pages = []
    monkeypatch.setattr(
        updating.QDesktopServices,
        "openUrl",
        lambda url: pages.append(url.toString()),
    )
    site.publish(a_release(NEW))
    window.watch_updates(updater, first_start=True)
    until(updater.answered, act=window.look_for_updates)
    assert not window.updates.now.isVisible()
    window.updates.page.click()
    assert pages[0].endswith("install.html#app-update")


def test_no_newer_version(window, updater, site):
    site.publish()
    window.watch_updates(updater, first_start=True)
    until(updater.answered, act=window.look_for_updates)
    assert "newest" in window.updates.title.text()
    assert not window.updates.skip.isVisible()


def test_after_an_update_the_help_opens(window, updater):
    updater.automatic = False
    updater.settings.setValue("updates/seen", "0.1.0")
    window.watch_updates(updater)
    assert "from 0.1.0" in window.messages.toPlainText()
    assert window.help.isVisible()
    text = window.help.text.toPlainText()
    assert f"SBC {__version__}" in text


def test_each_version_is_explained():
    news = read_news()
    assert next(iter(news)) == __version__
    assert all(news.values())
    numbers = [number(version) for version in news]
    assert numbers == sorted(numbers, reverse=True)
    page = ROOT / "docs/source/app/start/versions.rst"
    labels = re.findall(
        r"\.\. _app-(\d+-\d+):", page.read_text("utf-8")
    )
    for major, minor, _ in numbers:
        assert f"{major}-{minor}" in labels


def test_the_installer_waits_for_the_same_name():
    script = ROOT / "sbc/packaging/SBC.iss"
    assert f"'{updates.RUNNING}'" in script.read_text("utf-8")


@pytest.mark.parametrize(
    ("system", "name"),
    [
        ("win32", f"SBC-{NEW}-setup.exe"),
        ("linux", "SBC-x86_64.AppImage"),
    ],
)
def test_each_system_takes_its_file(monkeypatch, system, name):
    monkeypatch.setattr(sys, "platform", system)
    raw = json.dumps([a_release(NEW)])
    assert read_releases(raw)[0].installer.endswith(f"/{name}")


@pytest.fixture
def single(monkeypatch, tmp_path):
    """SBC in its single file for Linux."""
    inside = tmp_path / "mount"
    file = tmp_path / "SBC-x86_64.AppImage"
    file.write_text("#!/bin/sh\nexit 1\n")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(inside / "SBC"))
    monkeypatch.setenv("APPDIR", str(inside))
    monkeypatch.setenv("APPIMAGE", str(file))
    return file


linux = pytest.mark.skipif(
    sys.platform != "linux", reason="The single file is for Linux"
)


@linux
def test_the_single_file_replaces_itself(single, tmp_path):
    assert updates.can_install()
    new, told = tmp_path / "new", tmp_path / "told"
    new.write_text(
        f"#!/bin/sh\necho $PYINSTALLER_RESET_ENVIRONMENT > {told}\n"
    )
    link = tmp_path / "link"
    link.symlink_to(single)
    assert updates._replace(new, link)
    assert link.is_symlink()
    assert single.read_bytes() == new.read_bytes()
    for _ in range(100):
        if told.exists() and told.read_text():
            break
        time.sleep(0.05)
    assert told.read_text() == "1\n"


@linux
def test_a_full_disk_keeps_the_old_file(single, tmp_path):
    before = single.read_bytes()
    assert not updates._replace(tmp_path / "missing", single)
    assert single.read_bytes() == before
    assert not list(tmp_path.glob(".*"))


@linux
def test_the_package_of_the_system_does_not_replace_itself(
    single, monkeypatch
):
    # SBC of the package, opened by another program in an AppImage.
    monkeypatch.setattr(sys, "executable", "/usr/lib/sbc/SBC")
    assert not updates.can_install()
    monkeypatch.delenv("APPIMAGE")
    assert not updates.can_install()
