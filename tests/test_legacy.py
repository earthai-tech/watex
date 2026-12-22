"""Scripts of WATex 0.3 get the old numbers, or a useful message.

``reference/watex0_names.json`` was written by WATex 0.3.3: its public
names, and what its functions give for 40 random anomalies.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import watex as wx
from watex.compat.legacy import KEPT, REMOVED
from watex.exceptions import RemovedNameError, WatexDeprecationWarning

OLD = json.loads(
    (
        Path(__file__).parent / "reference" / "watex0_names.json"
    ).read_text(encoding="utf8")
)


@pytest.mark.parametrize("module", OLD["names"])
def test_every_old_name_has_an_answer(module):
    known = {*KEPT, *REMOVED, *wx.__all__, *wx.datasets.__all__}
    assert not set(OLD["names"][module]) - known


@pytest.mark.parametrize(
    "module",
    ["watex", "watex.methods", "watex.utils", "watex.datasets"],
)
def test_from_import_shows_the_advice(module):
    present = {*KEPT, *wx.__all__, *wx.datasets.__all__}
    if module == "watex.methods":
        present = set()
    for name in set(OLD["names"][module]) - present:
        with pytest.raises(RemovedNameError, match="WATex 0.3"):
            exec(f"from {module} import {name}")


def test_the_advice_names_things_that_exist():
    for advice in set(REMOVED.values()):
        for path in re.findall(r"`watex\.([\w.]+)", advice):
            found = wx
            for part in path.split("."):
                if part == "forward":
                    import watex.forward as found
                else:
                    found = getattr(found, part)


def test_unknown_names_fail_as_usual():
    import watex.methods

    for module in (wx, wx.utils, wx.datasets, watex.methods):
        assert not hasattr(module, "nothing")


def test_old_functions_give_the_old_numbers():
    for case in OLD["anomalies"]:
        zone, places = case["cz"], case["p"]
        with pytest.warns(WatexDeprecationWarning, match="3.0"):
            assert wx.power(places) == max(places) - min(places)
            assert wx.magnitude(zone) == max(zone) - min(zone)
            assert wx.shape(zone) == case["shape"]
            assert wx.utils.shape(zone, s=case["k"]) == case["shapek"]
            assert wx.type_(case["line"]) == case["type"]
            index = wx.sfi(zone, places)
        # With the minimum at the last station, a root of the
        # polynomial falls on it, so rounding alone decides if 0.3
        # gives a number.
        at_end = zone[-1] == min(zone)
        if case["sfi"] is not None and not at_end:
            np.testing.assert_allclose(index, case["sfi"], rtol=1e-5)


def test_a_script_of_0_3_stops_with_the_advice():
    code = "from watex.methods import EMAP"
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert run.returncode
    assert "continue in pyCSAMT" in run.stderr
