"""The free month, the keys, and the program that makes them."""

import csv
import importlib.util
from datetime import date, timedelta
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from sbc.license import (
    TRIAL,
    Keeper,
    License,
    LicenseError,
    computer_code,
    make_key,
    new_secret,
    public_part,
    read_key,
)
from sbc.licensing import LicenseWindow, may_open

from sbc import license as rules

DAY = date(2027, 1, 10)
KEYS = Path(__file__).parents[1] / "keys" / "sbc_keys.py"


@pytest.fixture
def secret(monkeypatch):
    secret = new_secret()
    monkeypatch.setattr(rules, "PUBLIC_KEYS", (public_part(secret),))
    return secret


@pytest.fixture
def keeper(app, tmp_path):
    path = str(tmp_path / "settings.ini")
    settings = QSettings(path, QSettings.Format.IniFormat)
    return Keeper(settings, tmp_path / "home")


@pytest.fixture
def office(app, tmp_path):
    spec = importlib.util.spec_from_file_location("sbc_keys", KEYS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.place = tmp_path / "SBC Keys"
    return module


def a_license(**changes):
    values = {"name": "Awa Koné", "number": 7, "issued": DAY}
    return License(**(values | changes))


def test_a_key_says_what_was_written(secret):
    for one in (
        a_license(),
        a_license(expires=date(2028, 1, 10), computer="ABCD-EFGH"),
    ):
        key = make_key(secret, one)
        assert len(key) > 140
        assert read_key(key) == one


def test_a_key_survives_a_mail(secret):
    key = make_key(secret, a_license())
    cut = "\n> ".join(key[i : i + 40] for i in range(0, len(key), 40))
    assert read_key(f"  {cut.lower()} \n") == a_license()


def test_a_false_key_is_refused(secret):
    key = make_key(secret, a_license())
    other = make_key(new_secret(), a_license())
    place = key.index("-", 20) + 1
    letter = "B" if key[place] == "A" else "A"
    changed = key[:place] + letter + key[place + 1 :]
    for wrong in (other, changed, key[:60], key[4:], "SBC", "", "é"):
        with pytest.raises(LicenseError):
            read_key(wrong)


def test_a_key_needs_a_name(secret):
    for name in ("", "  ", "a" * 81):
        with pytest.raises(LicenseError, match="name"):
            make_key(secret, a_license(name=name))


def test_sbc_has_the_key_of_the_author(keeper):
    assert rules.PUBLIC_KEYS
    for one in rules.PUBLIC_KEYS:
        assert len(bytes.fromhex(one)) == 32
    # A key of someone else is not accepted.
    with pytest.raises(LicenseError, match="not correct"):
        read_key(make_key(new_secret(), a_license()))
    assert keeper.status(DAY).days == TRIAL
    assert not keeper.status(DAY + timedelta(TRIAL)).allowed


def test_nothing_is_asked_without_a_public_key(keeper, monkeypatch):
    monkeypatch.setattr(rules, "PUBLIC_KEYS", ())
    status = keeper.status(DAY)
    assert status.allowed
    assert not status.text


def test_the_month(keeper, secret):
    assert keeper.status(DAY).days == TRIAL
    last = keeper.status(DAY + timedelta(TRIAL - 1))
    assert last.allowed
    assert last.text == "Trial: 1 day left"
    assert not keeper.status(DAY + timedelta(TRIAL)).allowed
    # The clock goes back: the month does not start again.
    assert not keeper.status(DAY).allowed


def test_the_month_does_not_start_again(keeper, secret):
    keeper.status(DAY)
    keeper.settings.clear()
    assert keeper.status(DAY + timedelta(10)).days == TRIAL - 10
    keeper.path.unlink()
    assert keeper.status(DAY + timedelta(11)).days == TRIAL - 11
    keeper.path.write_text("damaged")
    assert keeper.status(DAY + timedelta(12)).days == TRIAL - 12


def test_a_key_after_the_month(keeper, secret):
    keeper.status(DAY)
    late = DAY + timedelta(400)
    assert not keeper.status(late).allowed
    keeper.accept(make_key(secret, a_license()))
    status = keeper.status(late)
    assert status.allowed
    assert status.days is None
    assert "Awa Koné" in status.text


def test_a_key_for_a_time(keeper, secret):
    end = date.today() + timedelta(5)
    key = make_key(secret, a_license(issued=date.today(), expires=end))
    keeper.accept(key)
    assert keeper.status(end).allowed
    keeper.settings.setValue("first_day", "2026-01-01")
    after = keeper.status(end + timedelta(1))
    assert not after.allowed
    assert "ended on" in after.text


def test_a_key_for_one_computer(keeper, secret):
    keeper.accept(
        make_key(secret, a_license(computer=computer_code()))
    )
    with pytest.raises(LicenseError, match="another computer"):
        keeper.accept(
            make_key(secret, a_license(computer="ABCD-EFGH"))
        )


def test_the_request_has_the_code(keeper, app):
    LicenseWindow(keeper).copy_request()
    assert computer_code() in app.clipboard().text()


def test_window_takes_a_key(keeper, secret):
    keeper.status(date.today() - timedelta(TRIAL))
    window = LicenseWindow(keeper)
    assert window.leave.text() == "Quit SBC"
    window.key.setPlainText("SBC-AAAAA")
    window.use_key()
    assert "not complete" in window.answer.text()
    window.key.setPlainText(make_key(secret, a_license()))
    window.use_key()
    assert window.result() == window.DialogCode.Accepted
    assert keeper.status().license.number == 7


def test_sbc_does_not_open_without_a_key(keeper, secret, monkeypatch):
    asked = []
    monkeypatch.setattr(
        LicenseWindow, "exec", lambda self: asked.append(self)
    )
    assert may_open(keeper)
    assert not asked
    keeper.settings.setValue("first_day", "2026-01-01")
    assert not may_open(keeper)
    assert len(asked) == 1


def test_main_window_shows_the_trial(window, keeper, secret):
    assert not window.do_license.isVisible()
    window.show_license(keeper)
    assert window.do_license.isVisible()
    assert window.trial.text() == f"Trial: {TRIAL} days left"
    keeper.accept(make_key(secret, a_license()))
    window.show_license(keeper)
    assert window.trial.isHidden()


def test_the_author_makes_keys(office):
    desk = office.Office(office.place)
    assert desk.new
    first = desk.issue("Awa Koné", "awa@example.org")
    again = office.Office(office.place)
    assert not again.new
    assert again.public == desk.public
    second = again.issue("Drill, Ltd", computer="abcd efgh")
    assert (first["number"], second["number"]) == ("1", "2")
    assert second["computer"] == "ABCD-EFGH"
    assert read_key(second["key"], [desk.public]).name == "Drill, Ltd"
    with again.list_path.open(encoding="utf-8-sig") as file:
        assert [r["name"] for r in csv.DictReader(file)] == [
            "Awa Koné",
            "Drill, Ltd",
        ]


def test_a_lost_secret_is_not_replaced(office):
    desk = office.Office(office.place)
    desk.issue("Awa")
    desk.secret_path.unlink()
    with pytest.raises(LicenseError, match="Put it back"):
        office.Office(office.place)


def test_window_of_the_author(office):
    window = office.KeysWindow(office.Office(office.place))
    window.make()
    assert "name" in window.note.text()
    window.name.setText("Awa Koné")
    window.computer.setText("ABC")
    window.make()
    assert "8 letters" in window.note.text()
    window.computer.setText("ABCD-EFGH")
    window.end.setCurrentIndex(1)
    window.make()
    assert window.table.rowCount() == 1
    text = office.message(window.row)
    assert window.row["key"] in text
    assert "ABCD-EFGH" in text
    assert "until" in text
