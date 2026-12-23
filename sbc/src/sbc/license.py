"""The free month of SBC, and the keys that come after it.

A key holds the name of the person, and a signature that only the
author can make. SBC knows the public half of the key pair, so it
checks a key without internet, and nobody can make one from SBC.
"""

from __future__ import annotations

import base64
import hashlib
import re
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from PySide6.QtCore import QSettings, QSysInfo

#: The public keys of the author. While there is none, SBC asks for
#: nothing. After a loss, add the new one and keep the old ones.
PUBLIC_KEYS: tuple[str, ...] = (
    "90b3e1316e338fb872195f959a41beecda66914eaaaa7a870f7fbb540c077fc4",
)
#: Where a person asks for a key.
CONTACT = "kouadio.laurent@inphb.ci"
#: The length of the trial.
TRIAL = 30

_FIRST = date(2020, 1, 1)
_FORM = 1
_HEAD = struct.Struct(">BHHI5s")
_SIGNATURE = 64
_ANY = bytes(5)


class LicenseError(Exception):
    """A key that SBC can not accept. The text says why."""


@dataclass(frozen=True)
class License:
    """What a key says.

    Parameters
    ----------
    name : str
        The person or the organization.
    number : int
        The number in the list of the author.
    issued : date
        The day when the key was made.
    expires : date, optional
        The last day. None for a key without an end.
    computer : str, optional
        The code of the only computer that can use the key. None for
        any computer.
    """

    name: str
    number: int
    issued: date
    expires: date | None = None
    computer: str | None = None


@dataclass(frozen=True)
class Status:
    """If SBC can open, and what to tell the person."""

    allowed: bool
    text: str
    license: License | None = None
    days: int | None = None


def make_key(secret: Ed25519PrivateKey, license: License) -> str:
    """Write and sign a key. Only the author has the secret."""
    name = " ".join(license.name.split()).encode()
    if not 0 < len(name) <= 80:
        raise LicenseError("Write a name of 1 to 80 letters.")
    if license.expires and license.expires < license.issued:
        raise LicenseError("The last day is before the first one.")
    end = (license.expires - _FIRST).days if license.expires else 0
    machine = _ANY
    if license.computer:
        machine = _read_computer(license.computer)
    said = _HEAD.pack(
        *(_FORM, (license.issued - _FIRST).days, end),
        *(license.number, machine),
    )
    said += name
    text = _letters(said + secret.sign(said))
    parts = [text[i : i + 5] for i in range(0, len(text), 5)]
    return "-".join(["SBC", *parts])


def read_key(
    text: str, public_keys: Iterable[str] | None = None
) -> License:
    """Check the signature of a key, and return what it says."""
    keys = PUBLIC_KEYS if public_keys is None else public_keys
    # A mail can cut the lines, or change the letters to small ones.
    plain = re.sub(r"[^A-Z0-9]", "", text.upper())
    if not plain.startswith("SBC"):
        raise LicenseError("A key of SBC starts with SBC.")
    try:
        raw = _bytes(plain[3:])
    except ValueError:
        raw = b""
    if len(raw) <= _HEAD.size + _SIGNATURE:
        raise LicenseError(
            "This key is not complete. Copy it again, from SBC to "
            "its last letter."
        )
    said, signature = raw[:-_SIGNATURE], raw[-_SIGNATURE:]
    if not any(_signed(said, signature, key) for key in keys):
        raise LicenseError(
            "This key is not correct. Copy it again, from SBC to "
            "its last letter."
        )
    form, issued, end, number, machine = _HEAD.unpack_from(said)
    if form != _FORM:
        raise LicenseError("This key needs a newer version of SBC.")
    return License(
        name=said[_HEAD.size :].decode(),
        number=number,
        issued=_FIRST + timedelta(issued),
        expires=_FIRST + timedelta(end) if end else None,
        computer=_write_computer(machine) if machine != _ANY else None,
    )


def computer_code() -> str:
    """Return a short code of this computer.

    It comes from the number that the system gives to itself, and
    this number can not be found from the code.
    """
    unique = bytes(QSysInfo.machineUniqueId().data())
    if not unique:
        unique = QSysInfo.machineHostName().encode()
    return _write_computer(
        hashlib.sha256(b"SBC" + unique).digest()[:5]
    )


def new_secret() -> Ed25519PrivateKey:
    """Make a new key pair."""
    return Ed25519PrivateKey.generate()


def public_part(secret: Ed25519PrivateKey) -> str:
    """Return the half that SBC needs. It is not a secret."""
    return secret.public_key().public_bytes_raw().hex()


class Keeper:
    """What SBC remembers of the trial and of the key.

    Parameters
    ----------
    settings : QSettings
        The settings of the account of the person.
    folder : Path
        The folder of SBC. The first day is written there too, so
        that a repair of the settings does not end or renew a trial.
    """

    def __init__(self, settings: QSettings, folder: Path) -> None:
        self.settings = settings
        self.path = folder / "first_day"

    def status(self, today: date | None = None) -> Status:
        """Say if SBC can open today."""
        today = today or date.today()
        if not PUBLIC_KEYS:
            return Status(True, "")
        text = self.settings.value("license", "", str)
        problem = ""
        if text:
            try:
                license = self.check(text, today)
            except LicenseError as error:
                problem = f"{error} "
            else:
                return Status(True, tell(license), license)
        left = self._days_left(today)
        if left > 0:
            days = "1 day" if left == 1 else f"{left} days"
            return Status(
                True, f"{problem}Trial: {days} left", days=left
            )
        return Status(
            False, problem or "Your free month has ended.", days=0
        )

    def check(self, text: str, today: date | None = None) -> License:
        """Read a key and see if it is for here and for now."""
        license = read_key(text)
        if license.expires and license.expires < (
            today or date.today()
        ):
            raise LicenseError(
                f"This key ended on {license.expires:%Y-%m-%d}."
            )
        if license.computer and license.computer != computer_code():
            raise LicenseError(
                "This key is for another computer, with the code "
                f"{license.computer}."
            )
        return license

    def accept(self, text: str) -> License:
        """Keep a key, if it is good."""
        license = self.check(text)
        self.settings.setValue("license", text.strip())
        self.settings.sync()
        return license

    def _days_left(self, today: date) -> int:
        days = [self._day(self.settings.value("first_day", "", str))]
        try:
            days.append(self._day(self.path.read_text("ascii")))
        except (OSError, ValueError):
            days.append(None)
        first = min((day for day in days if day), default=today)
        last = self._day(self.settings.value("last_day", "", str))
        # A clock that goes back does not make the month longer.
        now = max(today, first, last or today)
        self.settings.setValue("first_day", first.isoformat())
        self.settings.setValue("last_day", now.isoformat())
        if days[1] != first:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(first.isoformat(), "ascii")
            except OSError:
                pass  # The settings have it.
        return TRIAL - (now - first).days

    @staticmethod
    def _day(text: str) -> date | None:
        try:
            return date.fromisoformat(text.strip())
        except ValueError:
            return None


def tell(license: License) -> str:
    """Return one line on a license."""
    text = f"License of {license.name}, number {license.number}"
    if license.expires:
        text += f", until {license.expires:%Y-%m-%d}"
    return text


def _signed(said: bytes, signature: bytes, key: str) -> bool:
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key))
    try:
        public.verify(signature, said)
    except InvalidSignature:
        return False
    return True


def _letters(raw: bytes) -> str:
    return base64.b32encode(raw).decode("ascii").rstrip("=")


def _bytes(text: str) -> bytes:
    # These figures are not used, so they are letters read wrongly.
    text = text.translate(str.maketrans("018", "OIB"))
    return base64.b32decode(text + "=" * (-len(text) % 8))


def _write_computer(raw: bytes) -> str:
    text = _letters(raw)
    return f"{text[:4]}-{text[4:]}"


def _read_computer(text: str) -> bytes:
    plain = re.sub(r"[^A-Z0-9]", "", text.upper())
    try:
        raw = _bytes(plain)
    except ValueError:
        raw = b""
    if len(raw) != len(_ANY) or raw == _ANY:
        raise LicenseError(
            "The code of a computer has 8 letters, as in ABCD-EFGH."
        )
    return raw
