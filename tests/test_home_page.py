"""The code of the home page must run as it is written."""

import re
from html import unescape
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

PAGE = (
    Path(__file__).parents[1]
    / "docs/source/_static/home/short-code.html"
)


@pytest.mark.skipif(not PAGE.exists(), reason="without the docs")
def test_the_ten_lines_find_the_fracture():
    code = unescape(re.sub(r"<[^>]+>", "", PAGE.read_text("utf-8")))
    lines = [line for line in code.splitlines() if line.strip()]
    assert len(lines) == 10
    space = {}
    exec(code, space)
    plt.close("all")
    section = space["ert"].section_
    deep = section[section["depth"].between(8, 16)]
    lowest = deep.loc[deep["resistivity"].idxmin(), "x"]
    assert 70 < lowest < 85
