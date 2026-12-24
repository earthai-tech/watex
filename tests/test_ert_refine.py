"""A section that follows the depths of the rock in boreholes."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import NotFittedError, ValidationError

TOP = 14.0


@pytest.fixture(scope="module")
def line():
    """Clay on rock, too deep for the measurements to see it well."""
    plan = wx.make_survey(
        "schlumberger",
        n_electrodes=30,
        dipoles=(1, 2),
        separations=range(1, 6),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(3000)
    rho[mesh.box(depth=(0, TOP))] = 70
    rho[mesh.box(depth=(0, 3))] = 800
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


@pytest.fixture(scope="module")
def usual(line):
    return wx.ERT().fit(line)


def test_rock_becomes_visible(usual):
    better = usual.refine({40: TOP, 95: TOP})
    found = better.guides_
    assert found["source"].tolist() == ["borehole"] * 2
    # The true value is 3000 ohm.m.
    assert (found["before"] < 600).all()
    assert (found["after"] > 2 * found["before"]).all()
    assert better.misfit_ < 1.2 * usual.misfit_
    # The first model stays as it was.
    assert usual.settings is None and not hasattr(usual, "guides_")
    assert len(better.settings_.borders) == 1
    assert "The depth of the rock is given" in " ".join(
        better.fit_log_
    )


def test_resistivity_of_the_rock(usual):
    table = pd.DataFrame(
        {
            "x": [40, 95, 120],
            "weathered": [TOP, TOP, np.nan],
            "resistivity": [3000, np.nan, 100],
        }
    )
    better = usual.refine(table, rock=2500)
    known = better.guides_
    # The borehole that did not reach the rock is left out.
    assert known["resistivity"].tolist() == [3000, 2500]
    assert len(better.settings_.zones) == 2
    assert known["after"].between(1500, 5000).all()


def test_places_far_from_each_other(usual):
    known = {20: TOP, 120: TOP}
    far = usual.refine(known, reach=20).settings_.borders
    assert [b[0][0] for b in far] == [0, 100]
    assert far[0][-1] == (40, TOP)
    near = usual.refine(known, reach=60).settings_.borders
    assert len(near) == 1 and len(near[0]) == 4


def test_boreholes_on_a_hill():
    plan = wx.make_survey(
        "schlumberger",
        n_electrodes=30,
        dipoles=(1, 2),
        separations=range(1, 6),
    )
    x = plan.electrodes["x"]
    hill = 200 + 10 * np.sin(x / 40)
    plan = plan.with_topography(
        pd.DataFrame({"x": x, "elevation": hill})
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(3000)
    rho[mesh.box(depth=(0, TOP))] = 70
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    better = wx.ERT().fit(line).refine({40: TOP, 95: TOP}, rock=2500)
    known = better.guides_
    # The depths are under the ground, and not under the highest place.
    assert (known["after"] > 1.5 * known["before"]).all()
    assert known["after"].between(1200, 5000).all()
    assert better.settings_.boreholes == ((40, TOP), (95, TOP))

    def drawn():
        ax = better.plot()
        return [n for n in ax.lines if n.get_gid() == "borehole"]

    first = drawn()[0]
    top = np.interp(40, x, hill)
    assert first.get_ydata() == pytest.approx(
        [top, top - TOP], abs=0.1
    )
    with wx.option_context(section_boreholes=False):
        assert not drawn()


def test_soundings(usual):
    spacing = np.geomspace(1.5, 100, 18)
    data = pd.DataFrame({"ab2": spacing, "resistivity": 100.0})
    sounding = wx.VerticalSounding(n_layers=3).fit(data)
    sounding.depth_ = np.array([3.0, TOP])
    sounding.resistivity_ = np.array([800.0, 70.0, 2800.0])
    better = usual.refine({40: TOP}, soundings={95: sounding})
    known = better.guides_
    assert known["source"].tolist() == ["borehole", "sounding"]
    assert known["rock_depth"].tolist() == [TOP, TOP]
    assert len(better.settings_.zones) == 1
    with pytest.raises(ValidationError, match="fitted Vertical"):
        usual.refine(soundings={95: 12})
    with pytest.raises(ValidationError, match="place of each"):
        usual.refine(soundings=[sounding])


def test_what_can_not_be_used(usual):
    for given, words in (
        ({500: 10}, "line goes from 0 to 145 m"),
        ({40: 300}, "does not see it"),
        ({40: -3}, "more than 0 m"),
        ({}, "Give `boreholes`"),
        ([40, 12], "mapping"),
        (pd.DataFrame({"x": [4]}), "'rock_depth'"),
        (
            pd.DataFrame({"x": [40, 40], "rock_depth": [9, 10]}),
            "twice at 40 m",
        ),
    ):
        with pytest.raises(ValidationError, match=words):
            usual.refine(given)
    with pytest.raises(ValidationError):
        usual.refine({40: TOP}, rock=-5)
    with pytest.raises(NotFittedError):
        wx.ERT().refine({40: TOP})


def test_polarization():
    plan = wx.make_survey("wenner", n_electrodes=20)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, ip = mesh.fill(1500), mesh.fill(5)
    rho[mesh.box(depth=(0, 5))] = 80
    line = wx.Ground2D(mesh, rho, chargeability=ip).simulate(
        plan, random_state=0
    )
    model = wx.IP(style="blocky").fit(line)
    better = model.refine({45: 5})
    assert isinstance(better, wx.IP) and better.style == "blocky"
    assert "chargeability" in better.section_ or better.ip_
