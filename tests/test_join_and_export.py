"""Lines that are joined, and sections written for other programs."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.survey import ElectricalSurvey


@pytest.fixture(scope="module")
def whole():
    """A long line over a body, on a slope."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=36, spacing=2)
    hill = pd.DataFrame({"x": [0, 30, 70], "elevation": [10, 14, 11]})
    plan = plan.with_topography(hill)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(100)
    rho[mesh.box(x=(30, 40), depth=(2, 6))] = 10
    return wx.Ground2D(mesh, rho).simulate(
        plan, noise=0.01, random_state=0
    )


def part_of(line, first, last, start=0.0, turned=False):
    """The measurements inside a part, from its own zero."""
    table = line.to_frame()
    inside = (table[[*"abmn"]] >= first).all(axis=1)
    inside &= (table[[*"abmn"]] <= last).all(axis=1)
    table = table[inside].drop(columns="resistivity")
    ground = line.topography.copy()
    ends = pd.DataFrame({"x": [first, last]}).assign(
        elevation=np.interp(
            [first, last], ground["x"], ground["elevation"]
        )
    )
    ground = ground[ground["x"].between(first, last)]
    ground = pd.concat([ground, ends]).drop_duplicates("x")
    for one in (table, ground):
        for name in {*"abmnx"} & set(one):
            one[name] = (
                last - one[name] if turned else one[name] - first
            ) + start
    return ElectricalSurvey(
        table.reset_index(drop=True), ground.sort_values("x")
    )


def test_two_parts_make_the_line(whole):
    parts = {
        "west": part_of(whole, 0, 46),
        "east": part_of(whole, 24, 70),
    }
    line = wx.join_surveys(parts, starts=[0, 24])
    assert line.stations.tolist() == whole.stations.tolist()
    np.testing.assert_allclose(
        line.electrodes["elevation"], whole.electrodes["elevation"]
    )
    both = line.to_frame().merge(
        whole.to_frame(), on=[*"abmn"], suffixes=("", "_true")
    )
    assert len(both) == len(line)
    np.testing.assert_allclose(
        both["resistance"], both["resistance_true"]
    )
    assert "in two parts" in " ".join(line.log)
    assert "differ by 0 %" in " ".join(line.log)
    assert wx.ERT().fit(line).misfit_ < 3.5


def test_a_part_measured_backwards(whole):
    east = part_of(whole, 24, 70, turned=True)
    line = wx.join_surveys(
        [part_of(whole, 0, 46), east],
        starts=[0, 70],
        reverse=[False, True],
    )
    assert line.stations.tolist() == whole.stations.tolist()
    np.testing.assert_allclose(
        line.geometric_factor,
        wx.join_surveys(
            [part_of(whole, 0, 46), part_of(whole, 24, 70)],
            starts=[0, 24],
        ).geometric_factor,
    )


def test_parts_from_files(tmp_path):
    part = wx.make_survey("wenner", n_electrodes=12).to_frame()
    part["resistance"] = 1.0
    files = []
    for i in range(2):
        files.append(tmp_path / f"{i}.csv")
        part.to_csv(files[-1], index=False)
    line = wx.join_surveys(files, starts=[0, 100])
    assert "no electrode from" in " ".join(line.log)
    assert len(line) == 2 * len(part)


def test_what_the_parts_know():
    part = wx.make_survey("wenner", n_electrodes=12)
    values = np.full(len(part), 50.0)
    one = part.with_data(resistivity=values, chargeability=values)
    two = part.with_data(resistivity=values)
    one.known = {"zones": [{"x": (0, 10), "depth": (0, 2)}]}
    two.known = {"zones": [{"x": (0, 10), "depth": (0, 2)}]}
    one.coordinates = pd.DataFrame(
        {"x": [0, 55], "easting": [500, 555], "northing": [0, 0]}
    )
    line = wx.join_surveys([one, two], starts=[0, 30])
    assert [z["x"] for z in line.known["zones"]] == [(0, 10), (30, 40)]
    assert "chargeability" not in line.data
    assert "have chargeability: left out" in " ".join(line.log)
    assert line.coordinates["easting"].tolist() == [500, 555]
    wet = part.with_water(20, depth=1)
    with pytest.raises(SurveyError, match="the same water"):
        wx.join_surveys([wet, part])
    both = wx.join_surveys([wet, wet], starts=[0, 30])
    assert both.water == wet.water


def test_boreholes_and_the_line():
    holes = wx.make_borehole_survey({0: [1, 2, 3], 4: [1, 2, 3]})
    line = wx.make_survey("wenner", n_electrodes=8, spacing=1)
    both = wx.join_surveys([line, holes])
    assert both.buried and len(both) == len(line) + len(holes)


def test_wrong_parts(whole):
    part = part_of(whole, 0, 46)
    for given, options, words in (
        (part, {}, "a list"),
        ([part], {}, "two parts"),
        ([part, part], {"starts": [0]}, "`starts`"),
        ([part, part], {"reverse": [True]}, "`reverse`"),
    ):
        with pytest.raises(ValidationError, match=words):
            wx.join_surveys(given, **options)
    with pytest.raises(SurveyError, match="'Part 1' and of 'Part 2'"):
        wx.join_surveys([part, part], starts=[0, 24])
    plan = wx.make_survey("wenner", n_electrodes=8)
    values = plan.with_data(resistivity=np.full(len(plan), 9.0))
    with pytest.raises(SurveyError, match="others have none"):
        wx.join_surveys([plan, values], starts=[0, 40])


@pytest.fixture(scope="module")
def ert(whole):
    return wx.ERT().fit(whole)


def test_conductivity(ert):
    ax = ert.plot("conductivity")
    assert "Conductivity (mS/m)" in str(
        [t.get_text() for t in ax.figure.findobj(match=type(ax.title))]
    )


def test_grid_for_surfer(ert, tmp_path):
    path = ert.save_section(tmp_path / "line.grd")
    assert path.read_text().startswith("DSAA")
    grid = wx.read_grid(path)
    assert grid.x[0] >= 0 and grid.x[-1] <= 70
    assert 11 < grid.y[-1] < 14.6
    # Above the ground, it is empty.
    mesh = ert.mesh_
    x, y = np.meshgrid(grid.x, grid.y)
    over = y > np.interp(x, mesh.x, mesh.elevation) + 1e-3
    assert np.isnan(grid.values[over]).all()
    # In the body, it has the values of the blocks.
    table = ert.section_
    row = table.loc[table["resistivity"].idxmin()]
    i = np.abs(grid.y - row["elevation"]).argmin()
    j = np.abs(grid.x - row["x"]).argmin()
    assert grid.values[i, j] == pytest.approx(
        row["resistivity"], rel=0.1
    )
    other = wx.read_grid(
        ert.save_section(
            tmp_path / "c.grd", value="conductivity", step=1
        )
    )
    assert np.nanmax(other.values) == pytest.approx(
        1000 / np.nanmin(grid.values), rel=0.2
    )
    assert other.step[0] == pytest.approx(1)


def test_tables(ert, tmp_path):
    ert.survey_.coordinates = pd.DataFrame(
        {
            **{"x": [10, 60], "easting": [1010, 1060]},
            "northing": [0, 0],
        }
    )
    table = pd.read_csv(ert.save_section(tmp_path / "line.csv"))
    np.testing.assert_allclose(table["easting"], table["x"] + 1000)
    np.testing.assert_allclose(
        table["conductivity"], 1000 / table["resistivity"], rtol=1e-6
    )
    again = pd.read_csv(
        ert.save_section(tmp_path / "line.xyz"), sep=r"\s+"
    )
    pd.testing.assert_frame_equal(table, again)
    ert.survey_.coordinates = None
    for name, options, words in (
        ("line.pdf", {}, "cannot write"),
        ("line.grd", {"value": "phase"}, "not in this section"),
        ("line.grd", {"step": 0}, "more than 0"),
        ("line.grd", {"step": 1e-3}, "larger one"),
    ):
        with pytest.raises(ValidationError, match=words):
            ert.save_section(tmp_path / name, **options)
