"""Electrodes on the bottom of a river, a lake or the sea."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import trapezoid
from scipy.special import j0

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.forward import SectionSolver

RIVER = pd.DataFrame(
    {
        "x": [-100, 8, 20, 26, 38, 150],
        "elevation": [3, 3, -3, -3, 3, 3],
    }
)


def exact(survey, water, first, second, limit):
    """Resistances over two layers under water, by an integral."""
    waves = np.logspace(-6, np.log10(60 / min(water, limit)), 20001)
    up = np.tanh(waves * water) / survey.water.resistivity
    k = np.tanh(waves * limit)
    down = (1 / second + k / first) / (first / second * k + 1)
    ends = 1 / survey.water.resistivity + 1 / first
    rest = (1 / (up + down) - 1 / ends) * waves
    x = np.append(survey.electrodes["x"].to_numpy(), np.nan)
    a, b, m, n = (x[survey.data[p]] for p in "abmn")

    def potential(source, probe):
        r = np.abs(source - probe)[:, None]
        value = trapezoid(j0(r * waves) * rest, np.log(waves))
        value = value + 1 / (ends * r[:, 0])
        return np.nan_to_num(value / (2 * np.pi))

    return (
        potential(a, m)
        - potential(a, n)
        - potential(b, m)
        + potential(b, n)
    )


@pytest.mark.parametrize("array", ["wenner", "pole_dipole"])
@pytest.mark.parametrize("depth", [0.3, 2, 30])
@pytest.mark.parametrize("water", [0.3, 20, 300])
def test_the_solver_is_exact_over_layers(array, depth, water):
    plan = wx.make_survey(array, n_electrodes=16, spacing=2)
    plan = plan.with_water(water, depth=depth)
    mesh = wx.Mesh2D.from_survey(plan, rows=[4])
    rho = mesh.fill(100)
    rho[mesh.box(depth=(0, 4))] = 30
    solver = SectionSolver(mesh, plan)
    true = solver.geometric_factor * exact(plan, depth, 30, 100, 4)
    np.testing.assert_allclose(solver.response(rho), true, rtol=0.01)


@pytest.fixture(scope="module")
def river():
    plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=2)
    return plan.with_topography(RIVER).with_water(20, level=0)


def test_a_river_with_two_dry_sides(river):
    found = []
    for cells in (4, 8):
        mesh = wx.Mesh2D.from_survey(river, cells=cells, rows=[5])
        solver = SectionSolver(mesh, river)
        rho = mesh.fill(100)
        rho[mesh.box(depth=(0, 5))] = 30
        found.append(solver.response(rho))
        table = solver._potentials(1 / rho, 1 / 20)[0]
        # A and M can be exchanged.
        np.testing.assert_allclose(table, table.T, rtol=1e-9)
    np.testing.assert_allclose(*found, rtol=0.03)


def test_water_like_the_ground_changes_nothing(river):
    mesh = wx.Mesh2D.from_survey(river)
    solver = SectionSolver(mesh, river)
    np.testing.assert_allclose(solver.response(mesh.fill(20.0)), 20)


def test_the_derivatives_leave_the_water_out(river):
    mesh = wx.Mesh2D.from_survey(river)
    solver = SectionSolver(mesh, river)
    blocks = np.minimum(np.arange(mesh.n_cells) // 300, 5)
    model = np.array([30.0, 80, 200, 50, 90, 60])
    response, change = solver.sensitivity(model[blocks], blocks)
    np.testing.assert_allclose(
        response, solver.response(model[blocks])
    )
    step = 1e-4
    for i in range(len(model)):
        more, less = model.copy(), model.copy()
        more[i] *= np.exp(step)
        less[i] *= np.exp(-step)
        ratio = solver.response(more[blocks]) / solver.response(
            less[blocks]
        )
        np.testing.assert_allclose(
            change[:, i], np.log(ratio) / (2 * step), atol=1e-5
        )
    # The rest of the sum is for the water.
    assert not np.allclose(change.sum(axis=1), 1, atol=0.05)


def soft_bottom(plan):
    """Simulate 4 m of mud over a rock."""
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(300)
    rho[mesh.box(depth=(0, 4))] = 60
    ground = wx.Ground2D(mesh, rho)
    return ground.simulate(plan, noise=0.02, random_state=0)


def mud(ert):
    table = ert.section_
    good = (table["depth"] < 3) & (table["coverage"] > 0.05)
    return table[good]["resistivity"].median()


@pytest.fixture(scope="module")
def lake():
    plan = wx.make_survey("schlumberger", n_electrodes=24, spacing=2)
    return soft_bottom(plan.with_water(5, depth=2))


def test_the_section_begins_under_the_water(lake):
    counted = wx.ERT(error="auto").fit(lake)
    dry = lake.select(np.ones(len(lake), bool))
    dry.known = {}
    ignored = wx.ERT().fit(dry)
    assert mud(counted) == pytest.approx(60, rel=0.3)
    assert mud(ignored) < 20
    # The misfit does not show that the water was forgotten.
    assert ignored.misfit_ < 5
    hidden = counted.hide_measurements(0.1, random_state=0)
    assert hidden["difference"].median() < 5


def test_ip_under_water(lake):
    mesh = wx.Mesh2D.from_survey(lake)
    rho = mesh.fill(60)
    part = mesh.fill(0.0)
    part[mesh.box(x=(16, 30), depth=(1, 6))] = 80
    ground = wx.Ground2D(mesh, rho, chargeability=part)
    line = ground.simulate(lake, noise=0.01, random_state=0)
    table = wx.IP().fit(line).section_
    inside = table["x"].between(18, 28)
    inside &= table["depth"].between(1.5, 5)
    column = "chargeability"
    assert table[inside][column].median() > 40
    outside = table["x"].between(2, 12) & (table["depth"] < 5)
    assert table[outside][column].median() < 15


def test_the_water_stays_with_the_line(river):
    water = river.water
    assert (water.resistivity, water.level) == (20, 0)
    assert river.select([0, 1]).water == water
    assert river.with_data(resistance=[1.0] * len(river)).water
    moved = river.with_water(9, level=1, x=(10, 30)).with_topography(
        RIVER, along_ground=True
    )
    # The distances of a tape are longer than horizontal ones.
    assert moved.water.x[1] < 30
    assert river.water == water


def test_ground_behind_a_dyke_stays_dry(river):
    one_side = river.with_water(20, level=0, x=(0, 23))
    deep = one_side.water.depth([20, 26], [-3, -3])
    np.testing.assert_allclose(deep, [3, 0])


def test_wrong_water(river):
    flat = wx.make_survey("wenner", n_electrodes=8)
    with pytest.raises(SurveyError, match="`level`.*or its `depth`"):
        flat.with_water(20)
    with pytest.raises(SurveyError, match="not flat"):
        river.with_water(20, depth=2)
    with pytest.raises(SurveyError, match="No electrode is below"):
        river.with_water(20, level=-9)
    with pytest.raises(ValidationError, match="left end"):
        flat.with_water(20, depth=1, x=(9, 2))
    with pytest.raises(ValidationError):
        flat.with_water(-2, depth=1)


def test_a_volume_counts_the_water(lake):
    lines = {
        name: (lake, [(0, y), (46, y)])
        for name, y in (("one", 0), ("two", 4), ("three", 8))
    }
    # The noise of these lines is 2 %.
    under = wx.ERT3D(error=0.02).fit(lines).block_.at(23, 4)
    first = under[under["depth"] < 2]["resistivity"]
    assert first.median() == pytest.approx(60, rel=0.3)


def test_what_does_not_calculate_the_water(lake):
    with pytest.raises(ValidationError, match="solver='watex'"):
        wx.ERT(solver="pygimli").fit(lake)
    dry = lake.select(np.ones(len(lake), bool))
    dry.known = {}
    with pytest.raises(SurveyError, match="same water"):
        wx.TimeLapse().fit({"one": lake, "two": dry})


def test_the_figure_shows_the_water(lake):
    ax = wx.ERT().fit(lake).plot()
    water = [c for c in ax.collections if c.get_gid() == "water"]
    top = water[0].get_paths()[0].vertices[:, 1].max()
    assert top == pytest.approx(2)
    assert ax.get_ylim()[1] >= 2
    plt.close("all")


def test_the_shores_have_their_columns():
    water = wx.survey.Water(20, 0.0)
    shores = water.shores(RIVER)
    height = np.interp(shores, RIVER["x"], RIVER["elevation"])
    np.testing.assert_allclose(height, 0, atol=1e-9)
    assert len(shores) == 2
    # An end that is given, over ground that is under water.
    middle = float(shores.mean())
    half = wx.survey.Water(20, 0.0, (middle, 1e4))
    np.testing.assert_allclose(half.shores(RIVER), [middle, shores[1]])
    plan = wx.make_survey("dipole_dipole", n_electrodes=16, spacing=3)
    river = plan.with_topography(RIVER).with_water(20, level=0)
    mesh = wx.Mesh2D.from_survey(river)
    assert np.isclose(mesh.x[:, None], shores).any(axis=0).all()
    assert np.isclose(mesh.x[:, None], plan.stations).any(axis=0).all()
    assert np.diff(mesh.x).min() > 0.04 * 3 / 4
    assert len(mesh.inside) == mesh.n_cells
    fine = mesh.halved()
    assert fine.n_cells == 4 * mesh.n_cells
    assert fine.inside.sum() == 4 * mesh.inside.sum()


def test_a_river_with_dry_sides_is_exact_enough():
    x = np.arange(-30, 80, 3.0)
    hills = pd.DataFrame(
        {"x": x, "elevation": 6 * np.sin(2 * np.pi * x / 45)}
    )
    plan = wx.make_survey("dipole_dipole", n_electrodes=16, spacing=3)
    line = plan.with_topography(hills).with_water(20, level=0)

    def measure(cells):
        mesh = wx.Mesh2D.from_survey(line, cells=cells, depth=20)
        ground = wx.Ground2D(mesh, mesh.fill(100))
        return ground.simulate(line, noise=0).data["resistance"]

    apart = np.abs(measure(4) / measure(9) - 1)
    # Before, it was 3 % for half of them, and 12 % at worst.
    assert np.median(apart) < 0.01 and apart.max() < 0.04
