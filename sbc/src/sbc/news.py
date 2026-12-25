"""What each version of SBC brought, from the file ``news.md``.

SBC shows it after an update, and the public page of a version has
the same text: ``python -m sbc.news`` prints the part of this version.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import __version__

_FILE = Path(__file__).with_name("news.md")
#: The page of the documentation on the versions.
PAGE = "https://watex.readthedocs.io/en/latest/app/start/versions.html"


def number(version: str) -> tuple[int, ...]:
    """Return ``0.25.1`` as numbers, that can be compared."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version, re.ASCII):
        raise ValueError(f"{version!r} is not a version")
    return tuple(int(part) for part in version.split("."))


def read_news() -> dict[str, str]:
    """Return the text of each version, newest first."""
    parts = re.split(
        r"^## (\S+)\n", _FILE.read_text("utf-8"), flags=re.M
    )
    return {
        version: text.strip()
        for version, text in zip(parts[1::2], parts[2::2], strict=True)
    }


def details(version: str) -> str:
    """Return the address of a version in the documentation."""
    major, minor, _ = number(version)
    return f"{PAGE}#app-{major}-{minor}"


if __name__ == "__main__":
    print(read_news()[__version__])
    print(f"\n[Details in the documentation]({details(__version__)})")
