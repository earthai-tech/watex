"""The README is the first thing that a user copies, so it must run."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import watex as wx

ROOT = Path(__file__).parents[1]
HERE = "https://github.com/earthai-tech/watex/"
RAW = "https://raw.githubusercontent.com/earthai-tech/watex/v2/"


@pytest.fixture(scope="module")
def readme():
    path = ROOT / "README.md"
    if not path.exists():
        pytest.skip("the README is not beside the tests")
    return path.read_text(encoding="utf-8")


def test_the_examples_run_in_their_order(readme):
    blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert len(blocks) > 8
    names = {}
    try:
        for block in blocks:
            # Fewer sections than in the README, only to save time.
            quick = block.replace("explore(", "explore(20, ")
            exec(quick, names)
            plt.close("all")
    finally:
        wx.set_options(verbose=0)

    # What the text beside the examples says.
    assert names["erp"].station_ != 360
    table = names["ip"].section_
    deep = table["depth"].between(5, 14)
    wet = table[deep & table["x"].between(40, 52)].median()
    clay = table[deep & table["x"].between(95, 120)].median()
    assert max(wet["resistivity"], clay["resistivity"]) < 200
    assert clay["chargeability"] > 5 * wet["chargeability"]
    rate = names["test"].long_term_yield(
        available_drawdown=7, years=10
    )
    assert round(float(rate), 1) == 4.9


def test_the_links_to_the_repository_exist(readme):
    links = re.findall(rf"{HERE}(?:blob|tree)/v2/([^)\"#\s]+)", readme)
    links += re.findall(rf"{RAW}([^)\"\s]+)", readme)
    assert len(links) > 30
    missing = {link for link in links if not (ROOT / link).exists()}
    assert not missing
