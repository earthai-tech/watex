"""Boreholes with assays, and the estimate of an ore body."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


def find_copper(x, y, depth):
    """Return the copper (%) of a body that goes down to the east."""
    away = np.abs(x - 170 - 0.6 * depth) / 30
    body = (away < 1) & (depth > 15) & (y > 20) & (y < 170)
    return np.where(body & (depth < 90), 1.1 - 0.7 * away, 0.02)


def drill(collars, find=find_copper):
    rows = []
    for hole in collars.itertuples():
        side, fall = np.radians([hole.azimuth, hole.dip])
        for start in range(0, 105, 5):
            along = start + 2.5
            grade = find(
                hole.easting + along * np.cos(fall) * np.sin(side),
                hole.northing + along * np.cos(fall) * np.cos(side),
                along * np.sin(fall),
            )
            rows.append((hole.hole, start, start + 5, float(grade)))
    return pd.DataFrame(rows, columns=["hole", "from", "to", "Cu"])


@pytest.fixture(scope="module")
def block():
    plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=20)
    mesh = wx.Mesh2D.from_survey(plan)
    lines = {}
    for y in (0, 50, 100, 150, 200):
        x, depth = mesh.centers["x"], mesh.centers["depth"]
        copper = find_copper(x, y, depth)
        rho = np.where(
            depth < 8, 150, np.where(copper > 0.1, 500, 1200)
        )
        ground = wx.Ground2D(mesh, rho, chargeability=6 + 70 * copper)
        line = ground.simulate(plan, random_state=y)
        lines[f"L{y}"] = wx.IP().fit(line), [(0, y), (380, y)]
    return wx.make_block(lines, cell=20)


@pytest.fixture(scope="module")
def collars():
    return pd.DataFrame(
        {
            "hole": ["D1", "D2", "D3", "D4", "D5"],
            "easting": [250.0, 280, 230, 270, 260],
            "northing": [50.0, 100, 150, 150, 100],
            "azimuth": 270.0,
            "dip": 60.0,
        }
    )


@pytest.fixture(scope="module")
def ore(block, collars):
    holes = wx.make_drillholes(collars, drill(collars), grade="Cu")
    return wx.OreEstimate(cutoff=0.3, density=2.8).fit(block, holes)


def true_ore(ore, cutoff=0.3):
    block = ore.block_
    z, y, x = np.meshgrid(
        block.depth, block.northing, block.easting, indexing="ij"
    )
    copper = find_copper(x, y, z)[np.isfinite(ore.grades_)]
    some = copper[copper >= cutoff]
    mass = block.cell_volume * 2.8
    return mass * len(some), some.mean(), mass * some.sum() / 100


def test_ranges_hold_the_truth(ore):
    tonnage, grade, metal = true_ore(ore)
    assert ore.tonnage_low_ < tonnage < ore.tonnage_high_
    assert ore.metal_low_ < metal < ore.metal_high_
    low, high = ore.ranges_.loc["grade", ["P95", "P5"]]
    assert low < grade < high
    assert abs(ore.tonnage_ / tonnage - 1) < 0.4
    assert ore.link_ > 0.5
    known = np.isfinite(ore.grades_)
    assert np.nanmax(ore.chance_) <= 1
    assert (ore.block_.covered() == known).all()


def test_cut_off_grade(ore):
    rich = ore.cut(0.8)
    assert rich.tonnage_ < ore.tonnage_
    assert rich.grade_ > ore.grade_
    assert ore.cutoff == 0.3
    curve = ore.curve([0.3, 0.8])
    assert curve["tonnage"].tolist() == [ore.tonnage_, rich.tonnage_]
    assert (curve["metal_low"] <= curve["metal"]).all()
    assert len(ore.curve()) == 12
    with pytest.raises(ValidationError, match="cutoffs"):
        ore.curve([0.1, -1])


def test_poor_boreholes_are_heard(block, collars):
    """Polarized ground without copper, such as pyrite."""
    poor = wx.make_drillholes(
        collars, drill(collars, lambda x, y, z: 0.02), grade="Cu"
    )
    found = wx.OreEstimate(cutoff=0.3, density=2.8).fit(block, poor)
    assert found.tonnage_ < 1e5
    assert found.link_ < 0.6
    assert any("No borehole met ore" in m for m in found.fit_log_)


def test_untested_polarization_is_said(block, collars):
    away = collars[:4].assign(easting=[60.0, 340, 60, 340], dip=90.0)
    holes = wx.make_drillholes(away, drill(away), grade="Cu")
    found = wx.OreEstimate(cutoff=0.3, density=2.8).fit(block, holes)
    assert any("drill there first" in m for m in found.fit_log_)


def test_plan_boreholes(ore):
    plan = ore.plan_boreholes(3)
    assert plan.index.tolist() == [1, 2, 3]
    assert (plan["chance"] > 0.5).all()
    # The body is long to the north, so they go across it.
    side = np.abs(np.sin(np.radians(plan["azimuth"])))
    assert (side > 0.9).all()
    steep = ore.plan_boreholes(1, dip=90)
    assert steep["azimuth"].iloc[0] == 0
    with pytest.raises(ValidationError):
        ore.plan_boreholes(1, dip=5)


def test_hidden_boreholes(ore):
    table = ore.hide_boreholes()
    assert table["hole"].tolist() == ["D1", "D2", "D3", "D4", "D5"]
    inside = table["grade"].between(table["low"], table["high"])
    assert inside.sum() >= 4


def test_density_and_unit(block, collars):
    assays = drill(collars)
    assays["density"] = 3.0
    holes = wx.make_drillholes(collars, assays, grade="Cu")
    percent = wx.OreEstimate(cutoff=0.3).fit(block, holes)
    gram = wx.OreEstimate(cutoff=0.3, unit="g/t").fit(block, holes)
    assert gram.tonnage_ == percent.tonnage_
    assert gram.metal_ == pytest.approx(percent.metal_ * 1e-4)
    assert any("3.00 t/m3" in m for m in percent.fit_log_)
    holes = wx.make_drillholes(collars, drill(collars), grade="Cu")
    with pytest.raises(ValidationError, match="density"):
        wx.OreEstimate(cutoff=0.3).fit(block, holes)


def test_wrong_inputs(block, collars):
    holes = wx.make_drillholes(collars, drill(collars), grade="Cu")
    model = wx.OreEstimate(cutoff=0.3, density=2.8)
    with pytest.raises(ValidationError, match="make_drillholes"):
        model.fit(block, collars)
    with pytest.raises(ValidationError, match="make_block"):
        model.fit(holes, holes)
    far = collars.assign(easting=collars["easting"] + 5000)
    far = wx.make_drillholes(far, drill(collars), grade="Cu")
    with pytest.raises(SurveyError, match="coordinates"):
        model.fit(block, far)


@pytest.mark.parametrize("kind", ["map", "body", "curve", "range"])
def test_plots(ore, kind):
    drilled = kind in ("map", "body")
    holes = ore.plan_boreholes(2) if drilled else None
    ax = ore.plot(kind, holes=holes)
    if kind == "body":
        names = [t.get_text() for t in ax.figure.legends[0].texts]
        assert "Boreholes to drill" in names
        # Its cells, and the ground over them.
        assert len(ax.collections) == 2
    else:
        assert ax.get_title(loc="left") or ax.get_title()
    plt.close(ax.figure)


def test_body_without_ore(ore):
    ax = ore.cut(50).plot("body")
    assert len(ax.collections) == 1
    plt.close(ax.figure)


def make_table(**more):
    table = {"hole": ["A"] * 3, "from": [0, 2, 4], "to": [2, 4, 6]}
    return pd.DataFrame({**table, "Cu": [0.1, 0.5, 0.6], **more})


ONE = pd.DataFrame(
    {"hole": ["A"], "easting": [0.0], "northing": [0.0]}
)


def test_grades_under_the_limit():
    table = make_table(Cu=["<0,02", "-0.02", "0.5"])
    holes = wx.make_drillholes(ONE, table, grade="Cu")
    assert holes.samples["grade"].tolist() == [0.01, 0.01, 0.5]
    assert any("half" in m for m in holes.log)


def test_samples_without_grade():
    table = make_table(Cu=[np.nan, 0.5, 0.6])
    holes = wx.make_drillholes(ONE, table, grade="Cu")
    assert len(holes.samples) == 2
    assert any("missing='zero'" in m for m in holes.log)
    holes = wx.make_drillholes(ONE, table, grade="Cu", missing="zero")
    assert holes.samples["grade"].tolist() == [0, 0.5, 0.6]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"from": [0, 1, 4]}, "overlap"),
        ({"to": [2, 1, 6]}, "goes from"),
        ({"hole": ["A", "A", "B"]}, "no collar"),
        ({"Cu": [0.1, "high", 0.6]}, "not a number"),
        ({"from": ["a", 2, 4]}, "not a number"),
    ],
)
def test_wrong_assays(change, message):
    with pytest.raises(SurveyError, match=message):
        wx.make_drillholes(ONE, make_table(**change), grade="Cu")


def test_wrong_collars():
    with pytest.raises(SurveyError, match="two collars"):
        wx.make_drillholes(
            pd.concat([ONE, ONE]), make_table(), grade="Cu"
        )
    with pytest.raises(SurveyError, match="no azimuth"):
        wx.make_drillholes(
            ONE.assign(dip=50), make_table(), grade="Cu"
        )
    with pytest.raises(SurveyError, match="no column 'Au'"):
        wx.make_drillholes(ONE, make_table(), grade="Au")


def test_usual_names_and_negative_dip(tmp_path):
    collars = pd.DataFrame(
        {
            "HoleID": ["A"],
            "X": [0],
            "Y": [0],
            "Azi": [90],
            "Dip": [-60],
        }
    )
    table = make_table().rename(columns={"hole": "BHID"})
    for name, frame in (("c", collars), ("a", table)):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    holes = wx.make_drillholes(
        tmp_path / "c.csv", tmp_path / "a.csv", grade="Cu"
    )
    last = holes.samples.iloc[-1]
    assert last["easting"] == pytest.approx(2.5)
    assert last["down"] == pytest.approx(5 * np.sin(np.radians(60)))


def test_bent_borehole_is_an_arc():
    """From vertical to horizontal in a quarter of a circle."""
    long = 100.0
    turns = pd.DataFrame(
        {
            "hole": "A",
            "depth": [0, long],
            "azimuth": [90, 90],
            "dip": [90, 0],
        }
    )
    table = pd.DataFrame(
        {
            "hole": "A",
            "from": [49.0, 99.0],
            "to": [51.0, 101.0],
            "Cu": 0.1,
        }
    )
    holes = wx.make_drillholes(
        ONE, table, grade="Cu", directions=turns
    )
    radius = long / (np.pi / 2)
    half = np.radians(45)
    place = holes.samples[["easting", "down"]].to_numpy()
    circle = [
        [radius * (1 - np.cos(half)), radius * np.sin(half)],
        [radius, radius],
    ]
    assert place == pytest.approx(np.array(circle), rel=0.01)


def test_composites_keep_the_metal():
    table = pd.DataFrame(
        {
            "hole": "A",
            "from": [0, 1, 4, 5],
            "to": [1, 4, 5, 10],
            "Cu": [2.0, 0.4, 0.0, 1.0],
        }
    )
    holes = wx.make_drillholes(ONE, table, grade="Cu")
    pieces = holes.composite(5).samples
    assert pieces["grade"].tolist() == pytest.approx([0.64, 1.0])
    assert pieces["down"].tolist() == pytest.approx([2.5, 7.5])


def test_intervals():
    table = pd.DataFrame(
        {
            "hole": "A",
            "from": [0, 2, 4, 6, 20],
            "to": [2, 4, 6, 8, 22],
            "Cu": [0.5, 0.1, 0.6, 0.0, 0.9],
        }
    )
    holes = wx.make_drillholes(ONE, table, grade="Cu")
    found = holes.intervals(0.3)
    assert found[["from", "to"]].to_numpy().tolist() == [
        [0, 6],
        [20, 22],
    ]
    assert found["grade"].tolist() == pytest.approx([0.4, 0.9])
    assert len(holes.intervals(0.3, max_gap=1)) == 3
    assert holes.intervals(5).empty
