import matplotlib.pyplot as plt
import numpy as np
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward import FlowSolver

PLACES = np.array(
    [(x, depth) for x in (12, 22, 32) for depth in (2, 5, 8, 11)],
    float,
)


@pytest.fixture(scope="module")
def site():
    """A sand layer, seen by an IP line and by pumping tests."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=23, spacing=2)
    mesh = wx.Mesh2D.from_survey(plan)
    sand = mesh.box(depth=(3, 7))
    k = np.where(sand, 5e-4, 2e-5)
    rho = np.where(sand, 200.0, 50.0)
    part = np.where(sand, 5.0, 30.0)
    line = wx.Ground2D(mesh, rho, chargeability=part).simulate(
        plan, random_state=0
    )
    tests = wx.simulate_flow_tests(mesh, k, PLACES, random_state=0)
    return line, tests


@pytest.fixture(scope="module")
def ip(site):
    return wx.IP().fit(site[0])


@pytest.fixture(scope="module")
def ert(site):
    return wx.ERT().fit(site[0])


def solver_for(mesh, place):
    count = len(place) // 2
    left = np.arange(count)
    return FlowSolver(mesh, place, left, left + count)


def test_solver_against_exact_solutions():
    side = 1.5 ** np.arange(1, 14)
    side = side.cumsum()
    x = np.concatenate([-side[::-1], np.arange(61.0), 60 + side])
    depth = np.concatenate([np.arange(31.0), 30 + side])
    mesh = wx.Mesh2D(x, depth)
    levels = (4, 10, 16, 22)
    place = np.array([(x, d) for x in (20, 40) for d in levels], float)
    solver = solver_for(mesh, place)
    # Before the correction, the mesh is right within 1 percent.
    np.testing.assert_allclose(
        solver._uniform, solver.factor, rtol=0.01
    )
    # Across a vertical limit, the method of images is exact.
    k = np.where(mesh.centers["x"] < 30, 1.0, 5.0)
    np.testing.assert_allclose(
        solver.response(1 / k), 2 / (1 + 5), rtol=0.002
    )


def test_sand_is_found_with_both_guides(site, ert, ip):
    for guide, name, sign in (
        (ert, "resistivity", 1),
        (ip, "normalized", -1),
    ):
        water = wx.HydraulicSection().fit(site[1], guide=guide)
        assert water.guide_ == name
        assert np.sign(water.exponent_) == sign
        assert water.misfit_ < 8
        table = water.section_
        table = table[table["x"].between(12, 32)]
        sand = table[table["depth"].between(3.5, 6.5)]
        rock = table[table["depth"].between(9, 12)]
        ratio = (
            sand["conductivity"].median()
            / rock["conductivity"].median()
        )
        assert ratio > 5


def test_units_and_columns(site, ert):
    usual = wx.HydraulicSection().fit(site[1], guide=ert)
    renamed = site[1].rename(columns={"flow": "Q", "drawdown": "s"})
    renamed["Q"] /= 3.6
    other = wx.HydraulicSection(flow_unit="L/s").fit(
        renamed, guide=ert
    )
    assert other.mean_conductivity_ == pytest.approx(
        usual.mean_conductivity_, rel=1e-6
    )
    np.testing.assert_allclose(
        usual.data_["predicted"], usual.data_["drawdown"], rtol=0.4
    )


def test_water_table(site, ert):
    deep = site[1][
        (site[1]["pump_depth"] > 2) & (site[1]["depth"] > 2)
    ]
    water = wx.HydraulicSection().fit(deep, guide=ert, water_table=3)
    table = water.section_
    # Nothing flows above the water table.
    assert table.loc[table["depth"] < 1.5, "coverage"].max() < 1e-9
    assert not any("water table" in t for t in water.fit_log_)
    with pytest.raises(SurveyError, match="under the water table"):
        wx.HydraulicSection().fit(deep, guide=ert, water_table=6)


def test_doubt_about_the_sign(ert):
    """An electrical section that has nothing to do with the flow."""
    tests = wx.simulate_flow_tests(
        ert.mesh_, 1e-4, PLACES, random_state=0
    )
    water = wx.HydraulicSection().fit(tests, guide=ert)
    assert abs(water.exponent_) < 0.5
    assert water.mean_conductivity_ == pytest.approx(1e-4, rel=0.1)
    assert any("do not tell" in text for text in water.fit_log_)


def test_plot(site, ert):
    water = wx.HydraulicSection().fit(site[1], guide=ert)
    ax = water.plot(stations={"BH1": 12})
    assert ax.get_title(loc="left") == "Hydraulic conductivity"
    water.plot(kind="law")
    plt.close("all")


def test_wrong_input(site, ert):
    model = wx.HydraulicSection()
    with pytest.raises(ValidationError, match="`guide` must be"):
        model.fit(site[1], guide=100)
    with pytest.raises(SurveyError, match="At least 6"):
        model.fit(site[1].head(3), guide=ert)
    with pytest.raises(SurveyError, match="outside"):
        model.fit(site[1].assign(x=90.0), guide=ert)
    same = site[1].assign(x=12.0, depth=2.0)
    with pytest.raises(SurveyError, match="where the water is pumped"):
        wx.read_flow_tests(same)
    with pytest.raises(ValidationError, match="5 percent"):
        wx.HydraulicSection(error=5).fit(site[1], guide=ert)
    with pytest.raises(ValidationError, match="2 boreholes"):
        wx.simulate_flow_tests(ert.mesh_, 1e-4, [(5, 2), (5, 4)])
