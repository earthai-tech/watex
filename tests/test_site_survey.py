"""Electrodes anywhere on a site."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


@pytest.fixture(scope="module")
def plan():
    return wx.make_site_survey(rows=4, columns=8, spacing=5)


def survey(points, *rows, **values):
    names = ["easting", "northing", "depth"][: len(points[0])]
    data = pd.DataFrame(rows, columns=list("abmn")).assign(**values)
    return wx.SiteSurvey(pd.DataFrame(points, columns=names), data)


def test_geometric_factor_on_the_ground_and_under():
    line = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
    # Wenner.
    site = survey(line, (0, 3, 1, 2))
    assert np.isclose(site.geometric_factor[0], 2 * np.pi)
    # Two electrodes alone, 4 m deep and 3 m apart.
    deep = survey([(0, 0, 4), (3, 0, 4)], (0, -1, 1, -1))
    sees = (1 / 3 + 1 / np.hypot(3, 8)) / (4 * np.pi)
    assert np.isclose(deep.geometric_factor[0], 1 / sees)
    assert deep.buried and not site.buried


def test_resistance_and_resistivity_come_from_each_other():
    line = [(0, 0), (1, 0), (2, 0), (3, 0)]
    one = survey(line, (0, 3, 1, 2), resistivity=[50.0])
    two = survey(line, (0, 3, 1, 2), resistance=[50 / 2 / np.pi])
    assert np.isclose(one.data["resistance"][0], 50 / 2 / np.pi)
    assert np.isclose(two.data["resistivity"][0], 50)


def test_casing_is_seen_farther_than_a_point():
    points = [(0, 0), (30, 0), (40, 0)]
    site = survey(points, (0, -1, 1, -1), (0, -1, 2, -1))
    cased = site.with_casings({0: 30.0})
    # The current leaves deeper, so the voltage near it is smaller.
    assert (cased.geometric_factor > site.geometric_factor).all()
    short = site.with_casings([0.01, 0, 0])
    assert np.allclose(
        short.geometric_factor, site.geometric_factor, rtol=1e-3
    )
    with pytest.raises(ValidationError, match="no electrode 7"):
        site.with_casings({7: 3.0})


def test_remote_electrodes_are_found(plan):
    table = pd.concat(
        [
            plan.electrodes,
            pd.DataFrame({"easting": [-900.0], "northing": [50.0]}),
        ],
        ignore_index=True,
    ).fillna(0)
    data = plan.data[list("abmn")].copy()
    data["b"] = len(table) - 1
    site = wx.SiteSurvey(table, data)
    assert site.remote.sum() == 1
    assert np.isclose(site.spacing, 5)


def test_weak_signals_have_a_large_position_error():
    # The voltage of a dipole across the middle is nearly 0.
    points = [(0, 0), (1, 0), (0.55, 2), (0.55, 3), (2, 0), (3, 0)]
    site = survey(points, (0, 1, 2, 3), (0, 1, 4, 5))
    signal, error = site.signal, site.position_error()
    assert signal[0] < 0.1 < signal[1]
    assert error[0] > 5 * error[1]


def test_near_electrodes_are_joined(plan):
    site = wx.Ground3D(100).simulate(plan, random_state=0)
    away = wx.join_sites([site, site], [(0, 0), (0.3, 0.3)])
    assert len(away.points) == 64
    joined = away.merge_electrodes(1.0)
    assert len(joined.points) == 32 and len(joined) == len(site)
    assert np.allclose(
        np.sort(joined.data["resistivity"]),
        np.sort(site.data["resistivity"]),
        rtol=1e-6,
    )


def test_joining_too_much_leaves_measurements_out(plan):
    site = wx.Ground3D(100).simulate(plan, random_state=0)
    joined = site.merge_electrodes(9.0)
    assert len(joined) < len(site)
    assert "left out" in joined.log[-1]


def test_parts_share_their_electrodes(plan):
    both = wx.join_sites([plan, plan], [(0, 0), (0, 15)])
    assert len(both.points) == 56
    with pytest.raises(ValidationError, match="as many shifts"):
        wx.join_sites([plan, plan], [(0, 0)])


def test_lines_make_a_site():
    line = wx.make_survey("wenner", n_electrodes=12, spacing=2)
    mesh = wx.Mesh2D.from_survey(line)
    line = wx.Ground2D(mesh, 100).simulate(line, random_state=0)
    site = wx.SiteSurvey.from_lines(
        {
            "A": (line, [(0, 0), (22, 0)]),
            # A crooked one: the distance follows the path.
            "B": (line, [(0, 9), (11, 9), (11, 20)]),
        }
    )
    assert len(site) == 2 * len(line)
    some = site.electrodes[site.electrodes["line"] == "B"]
    assert np.isclose(some["northing"].max(), 20)
    assert np.allclose(
        site.data["resistance"],
        np.tile(line.data["resistance"], 2),
    )


def test_water_and_tank(plan):
    wet = plan.with_water(30, depth=2)
    assert wet.water.level == 2
    with pytest.raises(SurveyError):
        # An electrode out of the walls.
        plan.with_tank((0, 20), (-1, 30), 10)
    tank = plan.with_tank((-1, 40), (-1, 20), 10)
    assert tank.tank.depth == 10 and plan.tank is None


def test_topography_changes_only_the_apparent_values(plan):
    site = wx.Ground3D(100).simulate(plan, random_state=0)
    x, y = np.meshgrid(np.arange(-5, 45, 5.0), np.arange(-5, 25, 5.0))
    hill = pd.DataFrame(
        {
            "easting": x.ravel(),
            "northing": y.ravel(),
            "elevation": 3 * np.sin(x.ravel() / 8),
        }
    )
    moved = site.with_topography(hill)
    assert np.ptp(moved.points[:, 2]) > 4
    assert np.allclose(
        moved.data["resistance"], site.data["resistance"]
    )


@pytest.mark.parametrize(
    ("table", "rows", "message"),
    [
        ({"easting": [0.0, 1]}, (0, -1, 1, -1), "northing"),
        (
            {"easting": [0.0, 0], "northing": [1.0, 1]},
            (0, -1, 1, -1),
            "same place",
        ),
        (
            {"easting": [0.0, np.nan], "northing": [1.0, 1]},
            (0, -1, 1, -1),
            "must be numbers",
        ),
        (
            {"easting": [0.0, 1], "northing": [1.0, 1], "depth": -1.0},
            (0, -1, 1, -1),
            "depths",
        ),
    ],
)
def test_wrong_places(table, rows, message):
    data = pd.DataFrame([rows], columns=list("abmn"))
    with pytest.raises(SurveyError, match=message):
        wx.SiteSurvey(pd.DataFrame(table), data)


def test_a_table_can_be_written_and_read(plan, tmp_path):
    site = wx.Ground3D(100, chargeability=10).simulate(
        plan, random_state=0
    )
    file = wx.write_ert3d(site, tmp_path / "site.csv")
    back = wx.read_ert3d(file)
    assert np.allclose(
        back.data["resistance"], site.data["resistance"]
    )
    assert "chargeability" in back.data


def test_drawing(plan):
    site = wx.Ground3D(100).simulate(plan, random_state=0)
    ax = site.plot()
    assert ax.get_xlabel() == "Easting (m)"
