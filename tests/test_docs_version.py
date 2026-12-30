"""The banner of the documentation tells the last release."""

import re
from pathlib import Path

import pytest

import watex

DOCS = Path(__file__).parents[1] / "docs/source"
pytestmark = pytest.mark.skipif(
    not DOCS.exists(), reason="The documentation is not here"
)


@pytest.fixture
def announced():
    text = (DOCS / "conf.py").read_text("utf-8")
    return re.search(r'"release": "([^"]+)"', text)[1]


def test_the_banner_follows_the_release(announced):
    if "dev" in watex.__version__:
        pytest.skip("This version is not released")
    # A candidate, such as 2.1.0rc1, is not announced.
    if "rc" not in watex.__version__:
        assert announced == watex.__version__


def test_the_banner_opens_a_part_of_the_changelog(announced):
    page = DOCS / "release_notes/changelog.rst"
    label = f".. _changelog-{announced.replace('.', '-')}:"
    assert label in page.read_text("utf-8").splitlines()


def test_the_home_page_has_the_version_of_the_banner(announced):
    page = (DOCS / "index.rst").read_text("utf-8")
    shown = re.search(r"<li>Version ([\d.]+)</li>", page)[1]
    assert shown == announced.rpartition(".")[0]


def test_each_entry_of_the_changelog_can_be_found():
    page = DOCS / "release_notes/changelog.rst"
    text = page.read_text("utf-8")
    conf = (DOCS / "conf.py").read_text("utf-8")
    badges = re.search(r"BADGES = \{.*?\n\}", conf, re.DOTALL)[0]
    known = set(re.findall(r'"([A-Z][^"]*)"', badges))
    _, *versions = re.split(r"\n\.\. _changelog-", text)
    assert versions
    for version in versions:
        # The page shows the date under the title of the version.
        title = r"[\d-]+:\n\n([\d.]+)\n-+\n\n\*.+\*\n"
        assert re.match(title, version), version[:40]
        for entry in re.findall(r"^- .*", version, re.MULTILINE):
            badge = re.match(r"- \|([^|]+)\|", entry)
            assert badge and badge[1] in known, entry
