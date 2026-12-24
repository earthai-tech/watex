"""Blocks of the ground in 3D, and the bodies inside."""

import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


def in_rock(x, y, depth):
    """A dome of rock with its top at 4 m, under (50, 30)."""
    away = ((x - 50) / 30) ** 2 + ((y - 30) / 25) ** 2
    return depth > 4 + 8 * away


def fit_line(start, end, hill=0.0):
    long = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=int(long / 5) + 1, spacing=5
    )
    if hill:
        x = np.arange(0, long + 1, 5)
        plan = plan.with_topography(
            pd.DataFrame({"x": x, "elevation": 100 + hill * x / long})
        )
    mesh = wx.Mesh2D.from_survey(plan)
    cells = mesh.centers
    part = cells["x"].clip(0, long) / long
    x = start[0] + part * (end[0] - start[0])
    y = start[1] + part * (end[1] - start[1])
    rho = np.where(in_rock(x, y, cells["depth"]), 1500, 80)
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    return wx.ERT().fit(line), [start, end]


@pytest.fixture(scope="module")
def lines():
    out = {
        f"L{y}": fit_line((0, y), (100, y), hill=5)
        for y in (0, 30, 60)
    }
    out["C50"] = fit_line((50, -10), (50, 70))
    return out


@pytest.fixture(scope="module")
def block(lines):
    return wx.make_block(lines)


@pytest.fixture(scope="module")
def holes():
    return pd.DataFrame(
        {
            "easting": [50, 30, 65, 90],
            "northing": [30, 30, 40, 55],
            "top": [4.0, 7.6, 7.3, np.nan],
            "bottom": [15.0, 15, 15, 10],
        }
    )


def test_lines_that_cross_agree(block):
    assert len(block.crossings) == 3
    assert set(block.crossings["other"]) == {"C50"}
    assert (block.crossings["factor"] < 1.6).all()
    np.testing.assert_allclose(block.crossings["x"], 50)


def test_block_stays_between_lines(block):
    outside = np.isnan(block.distance)
    assert np.isnan(block.values["resistivity"][:, outside]).all()
    known = block.values["resistivity"]
    assert np.nanmin(known) > 20
    assert np.nanmax(known) < 6000


def test_rock_is_under_the_dome(block):
    middle = block.at(50, 30).set_index("depth")["resistivity"]
    assert middle.iloc[-3] > 4 * middle.iloc[0]
    side = block.at(90, 5).set_index("depth")["resistivity"]
    assert middle.iloc[8] > 2 * side.iloc[8]


def test_boreholes_correct_the_volume(block, holes):
    rule = wx.TargetBodies(
        resistivity=(700, None), depth=(0, 12), density=2.6
    )
    plain = rule.fit(block).volume_
    x, y = np.meshgrid(block.easting, block.northing)
    depth = block.depth[:, None, None]
    inside = np.isfinite(block.values["resistivity"])
    true = in_rock(x, y, depth) & (depth <= 12) & inside
    true = true.sum() * block.cell_volume
    rule.fit(block, boreholes=holes)
    assert abs(rule.volume_ - true) < abs(plain - true)
    assert rule.volume_low_ < true < rule.volume_high_
    first = rule.bodies_.loc[1]
    assert first["tonnage"] == pytest.approx(2.6 * first["volume"])
    assert np.hypot(rule.easting_ - 50, rule.northing_ - 30) < 15
    assert rule.limits_["resistivity"][0] < 700
    gap = (rule.boreholes_["found"] - holes["top"]).abs()
    assert gap.max() < 4


def test_same_seed_gives_the_same_volumes(block):
    one, two = (
        wx.TargetBodies(resistivity=(300, None), random_state=3).fit(
            block
        )
        for _ in range(2)
    )
    pd.testing.assert_frame_equal(one.bodies_, two.bodies_)


def test_no_body(block):
    found = wx.TargetBodies(resistivity=(1e6, None)).fit(block)
    assert found.n_bodies_ == 0
    assert found.volume_ == 0
    assert np.isnan(found.easting_)
    found.plot()
    plt.close("all")


def test_depth_leaves_the_rest_out(block):
    found = wx.TargetBodies(resistivity=(200, None), depth=(5, 9)).fit(
        block
    )
    layers = np.flatnonzero(found.label_.any(axis=(1, 2)))
    assert block.depth[layers[0]] >= 5
    assert block.depth[layers[-1]] <= 9


def test_soundings_and_topography(lines):
    layers = pd.DataFrame(
        {
            "top": [0, 6],
            "bottom": [6, 30],
            "resistivity": [80.0, 1500],
        }
    )
    ground = pd.DataFrame(
        {
            "easting": [0, 100, 0, 100],
            "northing": [0, 0, 60, 60],
            "elevation": [200.0, 210, 200, 210],
        }
    )
    block = wx.make_block(
        {name: lines[name] for name in ("L0", "L60")},
        soundings={"S1": (layers, (50, 30))},
        topography=ground,
    )
    here = block.at(50, 30).set_index("depth")["resistivity"]
    assert here.iloc[0] < 120
    assert here[here.index > 8].iloc[0] > 500
    assert block.elevation.min() > 195
    # The lines stand on this ground too.
    sheet = block.sheets["L0"]
    np.testing.assert_allclose(
        sheet.elevation, 200 + sheet.place[:, 0] / 10, atol=1.5
    )


def test_crossing_at_a_point_of_the_path_counts_once(lines):
    model, _ = lines["L30"]
    path = [(0, 30), (50, 30), (100, 30)]
    block = wx.make_block({"L30": (model, path), "C50": lines["C50"]})
    assert len(block.crossings) == 1


def test_drawings(block, holes):
    ax = block.plot()
    assert "Elevation" in ax.get_zlabel()
    block.plot("fence", lines=["L30", "C50"])
    found = wx.TargetBodies(resistivity=(300, None)).fit(
        block, boreholes=holes
    )
    names = found.plot().get_legend_handles_labels()[1]
    assert names[0].startswith("Body 1")
    plt.close("all")
    with pytest.raises(ValidationError, match="No line is called"):
        block.plot("fence", lines=["L31"])
    with pytest.raises(ValidationError, match="must be one of"):
        block.plot("cube")


def test_files(block, tmp_path):
    table = pd.read_csv(block.save(tmp_path / "block.csv"))
    assert {"easting", "northing", "depth"} <= set(table)
    data = block.save(tmp_path / "block.vtk").read_bytes()
    assert data.startswith(b"# vtk DataFile")
    count = np.prod(np.array(block.shape) + 1)
    assert f"POINTS {count} double".encode() in data


def test_wrong_inputs(lines, block, holes):
    with pytest.raises(SurveyError, match="two lines"):
        wx.make_block({"L0": lines["L0"]})
    with pytest.raises(ValidationError, match="after `fit`"):
        wx.make_block({"L0": lines["L0"], "X": (3, [(0, 0), (1, 1)])})
    with pytest.raises(ValidationError, match="both ends"):
        wx.make_block(
            {"L0": (lines["L0"][0], [(0, 0)]), "A": lines["L30"]}
        )
    with pytest.raises(ValidationError, match="what the target is"):
        wx.TargetBodies().fit(block)
    with pytest.raises(ValidationError, match="make_block"):
        wx.TargetBodies(resistivity=(300, None)).fit(3)
    both = wx.TargetBodies(resistivity=(100, 300))
    with pytest.raises(ValidationError, match="only one"):
        both.fit(block, boreholes=holes)
    one = wx.TargetBodies(resistivity=(300, None))
    with pytest.raises(ValidationError, match="'top'"):
        one.fit(block, boreholes=holes.drop(columns="top"))


def lean(found, slope, wide=9.0):
    """Put one leaning body in the block, long to the north."""
    block = found.block_
    # The ground is flat here: the slope is that of the body alone.
    block.elevation = np.full(block.shape[1:], 40.0)
    depth, north, east = np.meshgrid(
        block.depth, block.northing, block.easting, indexing="ij"
    )
    middle = block.easting.mean() + slope * (depth - 6)
    long = np.abs(north - block.northing.mean()) < 22
    body = (np.abs(east - middle) < wide / 2) & long
    body &= (depth > 2) & (depth < 14)
    found.label_ = body.astype(int)
    found.chance_ = np.where(body, 0.9, 0.0)
    found.n_bodies_ = 1
    return found


@pytest.mark.parametrize("slope, azimuth", [(0.8, 270), (-0.8, 90)])
def test_borehole_comes_from_the_side_where_a_body_goes_down(
    block, slope, azimuth
):
    block = copy.copy(block)
    found = wx.TargetBodies(resistivity=(300, None)).fit(block)
    lean(found, slope)
    hole = found.plan_holes().loc[1]
    assert abs(hole["azimuth"] - azimuth) < 5
    assert hole["dip"] == 60
    assert hole["slope"] == pytest.approx(0.8, abs=0.2)
    assert 0 < hole["enter"] < hole["leave"] < hole["length"]
    assert hole["metres"] > 4
    # It starts on the ground, over the lower side of the body.
    away = hole["easting"] - block.easting.mean()
    assert away * slope > 0
    ax = found.plot(holes=found.plan_holes())
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Proposed borehole" in names


def test_hill_does_not_turn_the_borehole(block):
    block = copy.copy(block)
    found = wx.TargetBodies(resistivity=(300, None)).fit(block)
    lean(found, 0.4)
    # The ground goes up as fast to the east.
    block.elevation = (
        40 + 0.4 * np.meshgrid(block.easting, block.northing)[0]
    )
    hole = found.plan_holes().loc[1]
    assert abs(hole["azimuth"] - 270) < 5


def test_round_body_gets_a_vertical_borehole(block):
    block = copy.copy(block)
    found = wx.TargetBodies(resistivity=(300, None)).fit(block)
    lean(found, 0, wide=44)
    assert found.plan_holes().loc[1, "dip"] == 90
    with pytest.raises(ValidationError, match="dip"):
        found.plan_holes(dip=10)


def test_body_without_measurements_is_named(block):
    seen = block.covered()
    assert seen.shape == block.shape
    # A line sees less at depth.
    assert seen[-1].sum() < seen[0].sum()
    found = wx.TargetBodies(resistivity=(300, None)).fit(block)
    assert found.bodies_["measured"].between(0, 1).all()


def test_wide_block_is_not_cut(block):
    ax = block.plot(cut=False)
    ax.figure.canvas.draw()
    image = np.asarray(ax.figure.canvas.buffer_rgba())[..., :3]
    drawn = np.flatnonzero((image < 250).any(axis=2).any(axis=0))
    square = ax.get_window_extent()
    assert square.width >= ax.figure.bbox.width - 1
    assert drawn[0] > 0 and drawn[-1] < image.shape[1] - 1
