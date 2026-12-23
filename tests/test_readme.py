"""The README is the first thing that a user copies, so it must run."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).parents[1]
HERE = "https://github.com/earthai-tech/watex/"
SITE = "https://watex.readthedocs.io/en/latest/"
RAW = "https://raw.githubusercontent.com/earthai-tech/watex/v2/"


@pytest.fixture(scope="module")
def readme():
    path = ROOT / "README.md"
    if not path.exists():
        pytest.skip("the README is not beside the tests")
    return path.read_text(encoding="utf-8")


def test_the_examples_run_in_their_order(readme):
    blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert len(blocks) >= 3
    names = {}
    for block in blocks:
        exec(block, names)
        plt.close("all")

    # What the text beside the examples says.
    assert names["erp"].station_ != 360
    table = names["ip"].section_
    deep = table["depth"].between(5, 14)
    wet = table[deep & table["x"].between(40, 52)].median()
    clay = table[deep & table["x"].between(95, 120)].median()
    assert max(wet["resistivity"], clay["resistivity"]) < 200
    assert clay["chargeability"] > 5 * wet["chargeability"]
    assert names["sites"]["flow"].is_monotonic_decreasing


def test_the_links_to_the_repository_exist(readme):
    links = re.findall(rf"{HERE}(?:blob|tree)/v2/([^)\"#\s]+)", readme)
    links += re.findall(rf"{RAW}([^)\"\s]+)", readme)
    pages = re.findall(rf"{SITE}([^)\"#\s]+)\.html", readme)
    links += [f"docs/source/{page}.rst" for page in pages]
    assert len(links) > 30
    missing = {link for link in links if not (ROOT / link).exists()}
    assert not missing
