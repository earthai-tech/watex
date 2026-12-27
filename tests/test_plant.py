"""Places for the crusher, the stocks and the camp."""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import watex as wx
from watex.blasting import _relief
from watex.blasting._plant import _find_dust
from watex.blasting._relief import find_height, find_slope, read_ground
from watex.exceptions import SurveyError, ValidationError

QUARRY = [(-100, -100), (100, -100), (100, 100), (-100, 100)]
AXIS = np.arange(-1500, 1501, 50.0)
X, Y = np.meshgrid(AXIS, AXIS)


def relief(z):
    return pd.DataFrame(
        {
            "easting": X.ravel(),
            "northing": Y.ravel(),
            "elevation": np.broadcast_to(z, X.shape).ravel(),
        }
    )


def around(*rows, **rules):
    rows = rows or [("road", 1400, 0)]
    table = pd.DataFrame(rows, columns=["kind", "easting", "northing"])
    rules = wx.BlastRules(**rules) if rules else None
    near = wx.BlastSurroundings(rules=rules).fit(QUARRY, table)
    return near


FLAT = relief(100 + 0.01 * X)


def test_only_flat_place():
    # A steep hill side with one terrace of 400 m.
    z = 0.25 * Y
    terrace = (np.abs(X - 700) <= 250) & (np.abs(Y - 100) <= 250)
    z = np.where(terrace, 25.0, z)
    plant = wx.PlantSites(
        {"stocks": None, "camp": None}, random_state=0, flood_height=0
    ).fit(around(), relief(z))
    assert len(plant.sites_) >= 1
    assert (np.abs(plant.sites_["easting"] - 700) <= 200).all()
    assert (np.abs(plant.sites_["northing"] - 100) <= 200).all()
    assert plant.allowed_["crusher"] < 0.02


def test_every_limit_holds():
    rows = [
        ("building", -700, 300),
        ("building", 300, 900),
        ("road", 1300, 0),
        ("water", 0, -900),
        ("power line", 600, -300),
    ]
    near = around(*rows, other_distance=100, people_distance=400)
    plant = wx.PlantSites(random_state=0).fit(near, FLAT)
    sites = plant.sites_
    assert sites["part"].unique().tolist() == [
        "crusher",
        "stocks",
        "camp",
    ]
    for site in sites.itertuples():
        # The nearest side of the square, measured here again.
        spot, half = (
            np.array([site.easting, site.northing]),
            site.side / 2,
        )

        def away(x, y, spot=spot, half=half):
            gap = np.abs(np.array([x, y]) - spot) - half
            return np.hypot(*np.maximum(gap, 0))

        camp = site.part == "camp"
        for kind, x, y in rows:
            least = 15
            if kind == "building" and not camp:
                least = 500
            elif kind in ("road", "water") and not camp:
                least = 100
            assert away(x, y) >= least
        corner = np.maximum(np.abs(spot) - half - 100, 0)
        assert np.hypot(*corner) >= (400 if camp else 200)
        assert 0 <= site.chance <= 1
    # The first places of two parts are not on each other.
    first = sites[sites["place"] == 1]
    for a in first.itertuples():
        for b in first.itertuples():
            if a.part < b.part:
                gap = max(
                    abs(a.easting - b.easting),
                    abs(a.northing - b.northing),
                )
                assert gap >= (a.side + b.side) / 2 - 25


def test_same_seed_same_places():
    one, two = (
        wx.PlantSites(random_state=4).fit(around(), FLAT).sites_
        for _ in range(2)
    )
    pd.testing.assert_frame_equal(one, two)


def test_camp_is_not_under_the_wind():
    weights = {"camp": {"haul": 0, "road": 0, "slope": 0}}
    for wind in (0, 90, 180, 270):
        plant = wx.PlantSites(
            weights=weights, wind_from=wind, random_state=0
        ).fit(around(), FLAT)
        first = plant.sites_[plant.sites_["place"] == 1]
        first = first.set_index("part")
        gap = {
            name: first.at["camp", name] - first.at["crusher", name]
            for name in ("easting", "northing")
        }
        to = np.degrees(np.arctan2(gap["easting"], gap["northing"]))
        # The dust goes where the wind does not come from.
        assert abs((to - wind) % 360 - 180) >= 60
        assert not any("wind" in note for note in plant.fit_log_)


def test_dust_goes_with_the_wind():
    house = np.array([[0.0, 0.0]])
    spots = np.array([[0.0, 500.0], [0.0, -500.0]])
    north, south = _find_dust(spots, house, np.array([0.0]))
    assert_allclose(np.expm1(north) / np.expm1(south), 3)
    assert np.ptp(_find_dust(spots, house, None)) == 0


def test_way_of_the_trucks():
    plant = wx.PlantSites(random_state=0).fit(around(), FLAT)
    road = plant.road_
    assert road["part"].unique().tolist() == [
        "quarry to crusher",
        "crusher to road",
    ]
    ways = road.groupby("part", sort=False)
    first = plant.sites_.iloc[0]
    start = ways.nth(0)[["easting", "northing"]].to_numpy()[0]
    assert np.abs(start).max() <= 100
    end = ways.get_group("quarry to crusher").iloc[-1]
    assert_allclose(end["easting"], first["easting"])
    assert_allclose(end["northing"], first["northing"])
    assert_allclose(end["distance"], first["haul"])
    assert road["grade"].abs().max() < 1.1


def test_way_goes_around_a_wall():
    # A wall between the quarry and the road, open to the north.
    wall = (np.abs(X - 300) < 60) & (Y < 600)
    plant = wx.PlantSites(random_state=0, flood_height=0).fit(
        around(), relief(np.where(wall, 200.0, 0.0))
    )
    road = plant.road_
    crossed = road[np.abs(road["easting"] - 300) < 30]
    assert len(crossed)
    assert (crossed["northing"] > 550).all()
    assert road["grade"].abs().max() <= 10


def test_bridge():
    river = pd.DataFrame(
        {
            "kind": ["road", "water"],
            "shape": ["point", "line"],
            "outline": [
                [np.array([[1400.0, 0.0]])],
                [np.array([[600.0, -2000.0], [600.0, 2000.0]])],
            ],
        }
    )
    near = wx.BlastSurroundings().fit(QUARRY, river)
    plant = wx.PlantSites(random_state=0).fit(near, FLAT)
    assert any("bridge" in note for note in plant.fit_log_)


def test_land_and_avoid():
    land = [(-1400, -1400), (1400, -1400), (1400, 0), (-1400, 0)]
    field = [(0, -1400), (1400, -1400), (1400, 0), (0, 0)]
    plant = wx.PlantSites(random_state=0).fit(
        around(), FLAT, land=land, avoid=[field]
    )
    sites = plant.sites_
    half = sites["side"] / 2
    assert (sites["northing"] + half <= 0).all()
    assert (sites["easting"] + half <= 0).all()


def test_no_place():
    plant = wx.PlantSites(random_state=0).fit(
        around(), relief(0.4 * X)
    )
    assert plant.sites_.empty
    assert len(plant.road_) == 0
    text = (
        "No place for the crusher. What forbids the most is the slope."
    )
    assert any(note.startswith(text) for note in plant.fit_log_)
    ax = plant.plot()
    plt.close(ax.figure)


def test_zones_of_a_blast():
    holes = {"diameter": 89, "burden": 3, "stemming": 2.5}
    zones = wx.BlastZones().fit(around(), {**holes, "density": 0.85})
    plant = wx.PlantSites(random_state=0).fit(zones, FLAT)
    assert plant.distances_ == {
        "people": zones.people_,
        "machines": zones.machines_,
    }
    camp = plant.sites_[plant.sites_["part"] == "camp"]
    assert (camp["quarry_distance"] >= zones.people_).all()


def test_needs_and_weights():
    needs = {"stocks": {"surface": 40_000}, "camp": None}
    plant = wx.PlantSites(needs, random_state=0).fit(around(), FLAT)
    sides = plant.sites_.groupby("part")["side"].first()
    assert sides.to_dict() == {"crusher": 100, "stocks": 200}


@pytest.mark.parametrize(
    ("values", "text"),
    [
        ({"needs": {"office": {}}}, "crusher, stocks, camp"),
        ({"needs": {"camp": 3}}, "must be a dict"),
        ({"needs": {"camp": {"size": 3}}}, "surface, slope"),
        ({"needs": {"camp": {"surface": 0}}}, "surface"),
        ({"weights": {"camp": {"haul": -1}}}, "haul"),
        (
            {
                "weights": {
                    "camp": dict.fromkeys(
                        ("haul", "road", "slope", "dust"), 0
                    )
                }
            },
            "one value over 0",
        ),
        ({"wind_from": 400}, "0 to 360"),
        ({"wind_from": "north"}, "0 to 360"),
        ({"needs": {"crusher": None, "stocks": None, "camp": None}},
         "nothing to place"),
    ],
)  # fmt: skip
def test_wrong_values(values, text):
    with pytest.raises(ValidationError, match=text):
        wx.PlantSites(**values).fit(around(), FLAT)


def test_wrong_inputs():
    with pytest.raises(ValidationError, match="BlastSurroundings"):
        wx.PlantSites().fit(QUARRY, FLAT)
    with pytest.raises(ValidationError, match="load_relief"):
        wx.PlantSites().fit(around(), FLAT[["easting"]])
    with pytest.raises(SurveyError, match="not on the relief"):
        wx.PlantSites().fit(around(), FLAT + 1e5)
    with pytest.raises(SurveyError, match="too few"):
        wx.PlantSites().fit(around(), FLAT[:3])


def test_figure_and_file(tmp_path):
    pytest.importorskip("pyproj")
    near = around(
        ("road", 1400, 0), ("building", -900, 0), ("water", 0, 1300)
    )
    plant = wx.PlantSites(random_state=0).fit(near, FLAT)
    ax = plant.plot()
    labels = [t.get_text() for t in ax.figure.findobj(plt.Text)]
    assert {"Crusher", "Stocks", "Camp"} <= set(labels)
    plt.close(ax.figure)
    with pytest.raises(SurveyError, match="coordinate system"):
        plant.write_gpx(tmp_path / "a.gpx")
    near._crs = 32630
    text = plant.write_gpx(tmp_path / "a.gpx").read_text()
    assert text.count("<wpt") == len(plant.sites_)
    assert "<name>crusher 1</name>" in text


def test_survey_points():
    random = np.random.default_rng(0)
    spots = random.uniform(-1500, 1500, (1500, 2))
    table = pd.DataFrame(spots, columns=["easting", "northing"])
    table["elevation"] = 50 + 0.03 * table["easting"]
    ground = read_ground(table)
    seen = np.isfinite(ground.z)
    x = np.broadcast_to(ground.x, ground.z.shape)
    assert_allclose(ground.z[seen], 50 + 0.03 * x[seen])
    plant = wx.PlantSites(random_state=0).fit(around(), table)
    # The border of the points is less exact.
    assert_allclose(plant.sites_["slope"], 3, atol=0.5)


def test_slope():
    slope = find_slope(0.03 * X + 0.04 * Y, 50, 0)
    assert_allclose(slope, 5)


def test_height_over_the_valley():
    # A valley to the south, with its water in the middle.
    z = 0.1 * np.abs(X) + 0.01 * Y
    height = find_height(z, 50, 250_000)
    middle = len(AXIS) // 2
    assert_allclose(height[5, middle], 0, atol=1e-9)
    # 500 m to the side, 50 m higher, less the slope of the valley.
    assert 45 <= height[20, middle + 10] <= 60
    # A hole is under the level of its door.
    hole = np.full((9, 9), 5.0)
    hole[4, 4] = 0
    assert find_height(hole, 50, 1e9)[4, 4] == 0


@pytest.fixture
def tiles(monkeypatch):
    from PIL import Image

    asked = []

    def get(url):
        asked.append(url)
        level, column, row = url[:-4].split("/")[-3:]
        # The elevation grows by 1/256 m for each pixel to the east.
        u = int(column) * 256 + np.arange(256)
        value = np.broadcast_to(
            (100 + 32768) * 256 + (u - 2_000 * 256) % 65_536,
            (256, 256),
        )
        rgb = np.stack(
            [value >> 16, (value >> 8) & 255, value & 255], axis=-1
        )
        out = io.BytesIO()
        Image.fromarray(rgb.astype(np.uint8)).save(out, "PNG")
        return out.getvalue()

    monkeypatch.setattr(_relief, "_get", get)
    return asked


def test_load_relief(tiles, tmp_path):
    pytest.importorskip("pyproj")
    corners = np.add(QUARRY, (300_000, 650_000))
    table = wx.load_relief(
        corners, crs=32630, within=500, folder=tmp_path
    )
    assert table.attrs["crs"] == 32630
    assert "Mapzen" in table.attrs["credit"]
    assert np.ptp(table["easting"]) >= 1200
    # One pixel is 38 m at this level, near the equator.
    ground = read_ground(table)
    grow = np.gradient(ground.z, ground.step, axis=1).mean()
    assert_allclose(grow, 1 / 256 / 38.0, rtol=0.02)
    assert not any("300" in url.split("terrarium")[1] for url in tiles)
    tiles.clear()
    wx.load_relief(corners, crs=32630, within=500, folder=tmp_path)
    assert tiles == []
    with pytest.raises(ValidationError, match="too many"):
        wx.load_relief(corners, crs=32630, step=0.5, folder=tmp_path)
