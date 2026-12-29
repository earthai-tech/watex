"""The top of the rock, found on one section."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


def true_top(x):
    return 8 + 2.5 * np.sin(2 * np.pi * np.asarray(x) / 141)


def make_line(cover=80, rock=1000, boulder=False, hill=None):
    plan = wx.make_survey("schlumberger", n_electrodes=40, spacing=3)
    if hill is not None:
        plan = plan.with_topography(hill)
    mesh = wx.Mesh2D.from_survey(plan)
    x = (mesh.x[1:] + mesh.x[:-1]) / 2
    depth = (mesh.depth[1:] + mesh.depth[:-1]) / 2
    x, depth = np.meshgrid(x, depth)
    rho = np.where(depth < true_top(x), cover, rock).astype(float)
    if boulder:
        rho[(np.abs(x - 60) < 5) & (depth < 1.8)] = rock
    ground = wx.Ground2D(mesh, rho.ravel())
    return ground.simulate(plan, noise=0.02, random_state=0)


def fit(line):
    return wx.ERT(style="sharp", error="auto").fit(line)


def error(found):
    return (found["depth"] / true_top(found["x"]) - 1).abs()


def test_rock_on_a_hill():
    hill = pd.DataFrame({"x": [0, 60, 117], "elevation": [50, 58, 52]})
    found = fit(make_line(hill=hill)).find_rock().dropna()
    assert list(found) == ["x", "depth", "elevation"]
    assert error(found).median() < 0.12
    ground = np.interp(found["x"], hill["x"], hill["elevation"])
    np.testing.assert_allclose(
        found["elevation"] + found["depth"], ground
    )
    assert 150 < found.attrs["resistivity"] < 500


def test_a_boulder_is_not_the_rock():
    ert = fit(make_line(boulder=True))
    found = ert.find_rock()
    near = found["x"].between(56, 64)
    assert error(found[near]).max() < 0.35
    deep = ert.find_rock(300, from_depth=3)
    assert deep["depth"].min() >= 3
    assert deep.attrs["resistivity"] == pytest.approx(300)


def test_conductive_layer():
    found = fit(make_line(500, 30)).find_rock(conductive=True)
    assert error(found).median() < 0.15


def test_what_can_not_be_found():
    ert = fit(make_line(100, 100))
    with pytest.raises(SurveyError, match="changes too little"):
        ert.find_rock()
    # The rock is never reached.
    assert ert.find_rock(5000)["depth"].isna().all()
    # Everything is rock.
    assert (ert.find_rock(5)["depth"] == 0).all()
    with pytest.raises(SurveyError, match="deeper than 500 m"):
        ert.find_rock(from_depth=500)
    for wrong in ({"from_depth": -1}, {"resistivity": 0}):
        with pytest.raises(ValidationError):
            ert.find_rock(**wrong)


def test_range_of_the_depth():
    plan = wx.make_survey("schlumberger", n_electrodes=20, spacing=3)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(1000)
    rho[mesh.box(depth=(0, 4))] = 80
    line = wx.Ground2D(mesh, rho).simulate(
        plan, noise=0.02, random_state=0
    )
    ert = fit(line)
    ert.explore(random_state=0)
    found = ert.find_rock().dropna()
    assert (found["low"] <= found["depth"]).all()
    assert (found["high"] >= found["depth"]).all()
    assert (found["high"] > found["low"]).any()
