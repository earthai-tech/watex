"""Volume of a rock quarry, as a range."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.interpretation._rock_top import Holes, draw_tops

LONG = 115.0


def find_top(x, y):
    """Rock at 5 m in a corner of the site, and 11 m in the other."""
    return 5 + 6 * (x + y) / (2 * LONG)


def fit_line(start, end, soil=100.0, hill=0.0):
    plan = wx.make_survey(n_electrodes=24, spacing=5)
    if hill:
        x = np.arange(0, LONG + 1, 5)
        plan = plan.with_topography(
            pd.DataFrame({"x": x, "elevation": 200 + hill * x / LONG})
        )
    mesh = wx.Mesh2D.from_survey(plan)
    cells = mesh.centers
    part = cells["x"].clip(0, LONG) / LONG
    top = find_top(
        *(a + part * (b - a) for a, b in zip(start, end, strict=True))
    )
    rho = np.where(cells["depth"] > top, 4000, 80.0)
    rho[cells["depth"] < 0.25 * top] = soil
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=1)
    return wx.ERT().fit(line), [start, end]


def make_site(soil=100.0, hill=0.0):
    return wx.make_block(
        {
            f"L{y}": fit_line((0, y), (LONG, y), soil, hill)
            for y in (0.0, 57.5, LONG)
        },
        cell=5,
    )


@pytest.fixture(scope="module")
def block():
    return make_site()


@pytest.fixture(scope="module")
def holes():
    place = np.array(
        [(10, 10), (100, 20), (55, 60), (20, 100), (100, 105)]
    )
    return pd.DataFrame(
        {
            "easting": place[:, 0],
            "northing": place[:, 1],
            "top": find_top(*place.T),
        }
    )


@pytest.fixture(scope="module")
def quarry(block, holes):
    return wx.QuarryEstimate(floor=15, slope=90, density=2.6).fit(
        block, boreholes=holes
    )


def true_volume(block, floor):
    x, y = np.meshgrid(block.easting, block.northing)
    rock = np.maximum(floor - find_top(x, y), 0)
    known = np.isfinite(block.distance)
    return rock[known].sum() * block.cell[0] ** 2


def test_range_holds_the_true_volume(block, quarry):
    true = true_volume(block, 15)
    assert quarry.volume_low_ < true < quarry.volume_high_
    assert abs(quarry.volume_ / true - 1) < 0.1
    # The ground is a plane, so the cover is known too.
    cover = quarry.ranges_.loc["cover"]
    x, y = np.meshgrid(block.easting, block.northing)
    known = np.isfinite(block.distance)
    true = find_top(x, y)[known].sum() * 25
    assert cover["P95"] < true < cover["P5"]


def test_boreholes_make_the_range_narrow(block, holes, quarry):
    def width(found):
        return found.volume_high_ - found.volume_low_

    alone = wx.QuarryEstimate(slope=90).fit(block)
    assert width(quarry) < 0.6 * width(alone)
    assert any("Four boreholes" in m for m in alone.fit_log_)
    assert alone.boreholes_ is None


def test_resistive_soil_is_not_the_rock(holes):
    block = make_site(soil=3000.0)
    found = wx.QuarryEstimate(slope=90).fit(block, boreholes=holes)
    true = true_volume(block, 15)
    assert found.volume_low_ < true < found.volume_high_
    rule = wx.TargetBodies(resistivity=(1000, None), depth=(0, 15))
    rule.fit(block, boreholes=holes)
    assert any("left out" in m for m in rule.fit_log_)
    gap = rule.boreholes_["found"] - holes["top"]
    assert gap.abs().max() < 4
    # Nothing at the surface belongs to a body.
    assert (rule.label_[0] == 0).mean() > 0.95


def test_dig_keeps_the_ground(quarry):
    deep = quarry.dig(floor=18)
    assert deep.volume_ > quarry.volume_
    assert deep.top_ is quarry.top_ and quarry.floor == 15
    sloped = quarry.dig(slope=45)
    assert sloped.volume_high_ < quarry.volume_
    assert np.nanmax(sloped.pit_) == pytest.approx(15)
    strip = quarry.dig(setback=20)
    assert 0.3 < strip.volume_ / quarry.volume_ < 0.6
    waste = quarry.dig(waste=(0.2, 0.2))
    assert waste.volume_ == pytest.approx(0.8 * quarry.volume_)
    tonnes = (
        quarry.ranges_.loc["tonnage"] / quarry.ranges_.loc["volume"]
    )
    np.testing.assert_allclose(tonnes, 2.6)
    with pytest.raises(ValidationError, match="can not change"):
        quarry.dig(n_random=200)
    with pytest.raises(ValidationError):
        quarry.dig(slope=5)


def test_permit(block, holes):
    corners = [(10, 10), (60, 10), (60, 60), (10, 60)]
    found = wx.QuarryEstimate(slope=90).fit(
        block, boreholes=holes, permit=corners
    )
    inside = np.nan_to_num(found.pit_) > 0
    assert 2000 < inside.sum() * 25 < 3000
    wide = [(10, 10), (200, 10), (200, 60), (10, 60)]
    found = wx.QuarryEstimate().fit(block, permit=wide)
    assert any("do not cover" in m for m in found.fit_log_)
    away = [(500, 0), (600, 0), (600, 100)]
    with pytest.raises(SurveyError, match="outside"):
        wx.QuarryEstimate().fit(block, permit=away)


def test_flat_floor_follows_the_hill(holes):
    block = make_site(hill=10.0)
    found = wx.QuarryEstimate(floor_elevation=190, slope=90)
    found.fit(block, boreholes=holes)
    pit = found.pit_
    # The ground goes up to the east, so the pit is deeper there.
    assert np.nanmean(pit[:, -2]) > np.nanmean(pit[:, 1]) + 5
    assert found.dig(floor=12).floor_elevation is None
    with pytest.raises(ValidationError, match="over the ground"):
        found.dig(floor_elevation=500)


def test_plan_of_the_boreholes(block, holes, quarry):
    table = quarry.plan_boreholes(3)
    assert table["boreholes"].tolist() == list(range(9))
    assert table["planned"].sum() == 3
    drilled = table[~table["planned"]]
    assert drilled["range"].iloc[-1] < drilled["range"].iloc[0]
    assert table["range"].iloc[5:].is_monotonic_decreasing
    # The new places are not on the old ones.
    new = table.loc[table["planned"], ["easting", "northing"]]
    old = holes[["easting", "northing"]].to_numpy()
    away = np.linalg.norm(new.to_numpy()[:, None] - old[None], axis=2)
    assert away.min() > 10


def test_first_boreholes_of_a_site_without_any(block):
    alone = wx.QuarryEstimate(floor=15, slope=90).fit(block)
    table = alone.plan_boreholes(4)
    assert table["planned"].tolist() == [False] + [True] * 4
    new = table[table["planned"]]
    assert (new["length"] == 15).all()
    assert (new["top_low"] < new["top_high"]).all()
    assert new["range"].iloc[-1] < 0.6 * table["range"].iloc[0]
    # The first place is taken by a house.
    x, y = new[["easting", "northing"]].iloc[0]
    house = [
        (x - 9, y - 9),
        (x + 9, y - 9),
        (x + 9, y + 9),
        (x - 9, y + 9),
    ]
    free = alone.plan_boreholes(4, avoid=[house]).iloc[1:]
    away = np.maximum(
        abs(free["easting"] - x), abs(free["northing"] - y)
    )
    assert away.min() >= 9
    assert len(alone.plan_boreholes(0)) == 1
    every = [(-99, -99), (999, -99), (999, 999), (-99, 999)]
    with pytest.raises(ValidationError, match="no place"):
        alone.plan_boreholes(avoid=[every])
    with pytest.raises(ValidationError, match="corners"):
        alone.plan_boreholes(avoid=[[(0, 0), (1, 1)]])


def test_borehole_without_rock_makes_the_rock_deeper():
    middle = np.log([8.0, 8.0])
    spread = np.array([[0.1, 0.08], [0.08, 0.1]])
    holes = Holes(np.array([0]), np.array([np.nan]), np.array([12.0]))
    tops = draw_tops(
        middle, spread, holes, 4000, np.random.default_rng(0)
    )
    assert (tops[:, 0] > 9).mean() > 0.99
    assert np.median(tops[:, 0]) > 12
    assert np.median(tops[:, 1]) > 10
    met = Holes(np.array([0]), np.array([6.0]), np.array([np.nan]))
    tops = draw_tops(
        middle, spread, met, 4000, np.random.default_rng(0)
    )
    assert np.median(tops[:, 0]) == pytest.approx(6, rel=0.05)


def test_same_seed_gives_the_same_range(block, holes):
    one, two = (
        wx.QuarryEstimate(random_state=4).fit(block, boreholes=holes)
        for _ in range(2)
    )
    pd.testing.assert_frame_equal(one.ranges_, two.ranges_)


def test_wrong_input(block, holes):
    quarry = wx.QuarryEstimate()
    with pytest.raises(ValidationError, match="make_block"):
        quarry.fit(holes)
    with pytest.raises(ValidationError, match="'top'"):
        quarry.fit(block, boreholes=holes.drop(columns="top"))
    empty = holes.assign(top=np.nan)
    with pytest.raises(ValidationError, match="'bottom'"):
        quarry.fit(block, boreholes=empty)
    with pytest.raises(SurveyError, match="outside"):
        quarry.fit(block, boreholes=holes.assign(easting=900))
    with pytest.raises(ValidationError, match="corners"):
        quarry.fit(block, permit=[(0, 0), (1, 1)])
    for name, value in (("density", (3, 2)), ("waste", 1.5)):
        with pytest.raises(ValidationError, match=name):
            wx.QuarryEstimate(**{name: value}).fit(block)
    shallow = wx.QuarryEstimate(floor=1).fit(block)
    assert shallow.volume_ == 0
    assert any("does not reach" in m for m in shallow.fit_log_)


def test_figures(quarry):
    title = quarry.plot().get_title(loc="left")
    assert title.startswith("Rock of the quarry")
    ax = quarry.plot("range")
    assert ax.get_xlabel() == "Number of boreholes"
    table = quarry.plan_boreholes(2)
    ax = quarry.plot(holes=table)
    assert [t.get_text() for t in ax.texts] == ["1", "2"]
    for kind in ("rock", "pit"):
        ax = quarry.plot(kind, holes=table, view=(50, -30))
        names = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "Boreholes" in names and "Boreholes to drill" in names
        assert ax.elev == 50
    low, high = (
        np.nanmean(quarry._find_top(name)) for name in ("low", "high")
    )
    # More rock is a rock nearer to the surface.
    assert low > high
    # A pit without rock can be drawn too.
    quarry.dig(floor=1).plot("rock")
    for wrong in ({"kind": "other"}, {"surface": "best"}):
        with pytest.raises(ValidationError):
            quarry.plot(**wrong)
    plt.close("all")
