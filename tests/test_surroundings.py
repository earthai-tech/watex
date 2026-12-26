"""Houses, roads and water around a quarry."""

import io
import json
import struct
import urllib.error

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import watex as wx
from watex.blasting import _open_maps
from watex.blasting._shapes import measure, measure_ground, read_wkb
from watex.exceptions import SurveyError, ValidationError

SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]
CORNERS = np.array([*SQUARE, SQUARE[0]], float)
IVORY = "cote d'ivoire"


def spots(**columns):
    return pd.DataFrame(columns)


def wkb(points, code=2):
    points = np.asarray(points, "<f8")
    head = struct.pack("<BI", 1, code)
    if code == 1:
        return head + points.tobytes()
    size = struct.pack("<I", len(points))
    ring = struct.pack("<I", 1) if code == 3 else b""
    return head + ring + size + points.tobytes()


@pytest.mark.parametrize(
    "shape, points, expected",
    [
        ("point", [(150, 50)], 50),
        ("point", [(50, 50)], 0),
        # The nearest place is the middle of a long line.
        ("line", [(200, -900), (200, 900)], 100),
        # A road that crosses the quarry has no corner in it.
        ("line", [(-50, 40), (150, 60)], 0),
        ("area", [(130, 0), (150, 0), (150, 9), (130, 0)], 30),
        # The quarry is all inside a large area.
        (
            "area",
            [(-9e3, -9e3), (9e3, -9e3), (0, 9e3), (-9e3, -9e3)],
            0,
        ),
    ],
)
def test_distance_of_each_shape(shape, points, expected):
    outline = [[np.array(points, float)]]
    distance, place = measure(CORNERS, outline, [shape])
    assert_allclose(distance, expected, atol=1e-9)
    assert np.isfinite(place).all()


def test_distance_from_the_ground():
    ground = np.array([[50.0, 50.0], [0.0, 0.0]])
    outline = [[np.array([[150.0, -500.0], [150.0, 500.0]])]]
    assert_allclose(
        measure_ground(ground, outline, ["line"]),
        [100, 150],
        rtol=0.01,
    )
    around = [[10 * CORNERS - 400]]
    assert measure_ground(ground, around, ["area"]).tolist() == [0, 0]
    assert np.isinf(measure_ground(ground, [], [])).all()


def test_read_wkb():
    line = [(1, 2), (3, 4), (5, 7)]
    assert read_wkb(wkb([(1, 2)], 1))[0] == "point"
    shape, parts = read_wkb(wkb(line))
    assert shape == "line"
    assert_allclose(parts[0], line)
    area = wkb([*line, line[0]], 3)
    many = struct.pack("<BII", 1, 6, 2) + area + area
    shape, parts = read_wkb(many)
    assert (shape, len(parts)) == ("area", 2)
    with pytest.raises(ValidationError, match="not known"):
        read_wkb(struct.pack("<BII", 1, 17, 0))


def test_status_and_charge():
    places = spots(
        kind=["House", "building", "building", "well", "path"],
        easting=[590, 610, 900, 150, 101],
        northing=[50] * 5,
    )
    near = wx.BlastSurroundings(rules=IVORY).fit(SQUARE, places)
    found = near.places_.set_index("place")
    assert found["distance"].tolist() == [1, 50, 490, 510, 800]
    assert found.loc[[1, 2, 3, 4, 5], "status"].tolist() == [
        "too close",
        "not sure",
        "far enough",
        "too close",
        "far enough",
    ]
    assert found.loc[1, "charge"] == near.charge_ == 0
    law = wx.BlastVibration(IVORY).fit()
    error = np.hypot(5, 10)
    assert_allclose(
        found.loc[3, "charge"],
        law.max_charge(800, distance_error=error)["charge"],
        rtol=1e-3,
    )
    assert np.isnan(found.loc[4, "charge"])


def test_a_part_of_the_quarry_can_be_open():
    places = spots(kind=["building"], easting=[550], northing=[50])
    near = wx.BlastSurroundings(
        rules=IVORY, gps_error=0, map_error=0
    ).fit(SQUARE, places)
    # Half of the quarry is over 500 m from the house.
    assert_allclose(near.open_part_, 0.5, atol=0.03)
    ground = near.ground_
    west = ground["easting"] < 45
    assert (ground.loc[west, "charge"] > 100).all()
    assert (ground.loc[ground["easting"] > 55, "charge"] == 0).all()


def test_no_building_is_not_a_proof():
    places = spots(kind=["road"], easting=[300], northing=[0])
    near = wx.BlastSurroundings().fit(SQUARE, places)
    assert near.charge_ == np.inf
    assert "not a proof" in near.fit_log_[0]


def test_visit():
    places = spots(
        kind=["building"] * 3,
        easting=[400, 700, 800],
        northing=[50] * 3,
    )
    near = wx.BlastSurroundings(rules=IVORY).fit(SQUARE, places)
    todo = near.to_visit(2)
    assert todo["place"].tolist() == [1, 2]
    assert "latitude" not in todo
    todo["present"] = ["no", "yes"]
    new = spots(
        kind=["sacred place", "building"],
        easting=[160, 900],
        northing=[50, 50],
        error=[np.nan, 40],
    )
    seen = pd.concat([todo[["place", "present"]], new])
    near.fit(SQUARE, places, visited=seen)
    found = near.places_.set_index("place")
    assert sorted(found.index) == [2, 3, 4, 5]
    assert found["visited"].to_dict() == {
        2: True,
        3: False,
        4: True,
        5: True,
    }
    assert found.loc[4, "status"] == "too close"
    assert_allclose(
        found["error"].loc[[2, 3, 4, 5]],
        np.hypot(5, [5, 10, 5, 40]),
    )
    assert any("1 removed, 2 added" in t for t in near.fit_log_)
    assert near.to_visit()["place"].tolist() == [3]


def test_all_the_places_can_be_removed():
    places = spots(kind=["building"], easting=[300], northing=[0])
    gone = spots(place=[1, None], present=[False, None])
    gone["kind"], gone["easting"] = "building", 400.0
    gone["northing"] = 0.0
    near = wx.BlastSurroundings().fit(SQUARE, places, visited=gone)
    assert near.places_["distance"].tolist() == [300]


def test_write_gpx(tmp_path):
    pytest.importorskip("pyproj")
    places = spots(
        kind=["building"],
        name=["A & B"],
        easting=[500_400],
        northing=[600_000],
    )
    corners = np.add(SQUARE, (500_000, 600_000))
    near = wx.BlastSurroundings().fit(corners, places)
    with pytest.raises(SurveyError, match="coordinate system"):
        near.write_gpx(tmp_path / "visit.gpx")
    places.attrs["crs"] = 32630
    near.fit(corners, places)
    text = near.write_gpx(tmp_path / "visit.gpx").read_text()
    assert "A &amp; B 300 m" in text
    assert 'lat="5.42' in text


def test_plot(monkeypatch):
    places = spots(
        kind=["building", "building", "road", "well"],
        easting=[400, 800, 300, 200],
        northing=[50, 60, 0, 10],
    )
    places["outline"] = [
        [CORNERS / 10 + (400, 50)],
        [np.array([[800.0, 60.0]])],
        [np.array([[300.0, -900.0], [300.0, 900.0]])],
        [np.array([[200.0, 10.0]])],
    ]
    places["shape"] = ["area", "point", "line", "point"]
    places.attrs["credit"] = "The owner"
    near = wx.BlastSurroundings(rules=IVORY).fit(SQUARE, places)
    ax = near.plot()
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert {"Quarry", "500 m around", "Road"} <= set(names)
    assert "The owner" in [t.get_text() for t in ax.texts]
    with pytest.raises(ValidationError, match="coordinate system"):
        near.plot(background="satellite")
    with pytest.raises(ValidationError, match="kind"):
        near.plot("other")
    from watex.plotting import _background

    monkeypatch.setattr(
        _background,
        "load_background",
        lambda *_: np.zeros((4, 4, 3), np.uint8),
    )
    places.attrs["crs"] = 32630
    near = wx.BlastSurroundings().fit(SQUARE, places)
    ax = near.plot(background="satellite", around=100)
    assert len(ax.images) == 1
    assert "Esri" in ax.texts[-1].get_text()
    plt.close("all")


def test_warnings_of_the_log():
    big = [[20 * CORNERS - 1000]]
    line = [np.array([[-50.0, 50.0], [150.0, 50.0]])]
    places = spots(
        kind=["protected area", "power line"],
        name=["The forest", None],
        outline=[big[0], line],
        shape=["area", "line"],
    )
    log = wx.BlastSurroundings().fit(SQUARE, places).fit_log_
    assert any("protected area (The forest)" in t for t in log)
    assert any("itself: power line" in t for t in log)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"quarry": SQUARE[:2]}, "three"),
        ({"quarry": [(0, 0), (1, 1), (2, np.nan)]}, "empty corner"),
        ({"quarry": [(0, 0), (1, 0), (2, 0)]}, "no surface"),
        ({"quarry": pd.DataFrame({"x": [1]})}, "columns easting"),
        ({"places": [1]}, "must be a table"),
        ({"places": spots(easting=[1], northing=[1])}, "`kind`"),
        ({"places": spots(kind=["road"])}, "columns easting"),
        (
            {
                "places": spots(
                    kind=["road"], easting=[1], northing=[None]
                )
            },
            "without coordinates",
        ),
        ({"visited": [1]}, "must be a table"),
        ({"visited": spots(place=[9])}, r"\[9\]"),
        ({"visited": spots(place=[1], present=["?"])}, "yes, no"),
    ],
)
def test_wrong_input(change, match):
    given = {
        "quarry": SQUARE,
        "places": spots(kind=["road"], easting=[300], northing=[0]),
        "visited": None,
    } | change
    with pytest.raises(ValidationError, match=match):
        wx.BlastSurroundings().fit(
            given["quarry"], given["places"], visited=given["visited"]
        )


def test_law_or_rules():
    law = wx.BlastVibration(IVORY).fit()
    places = spots(kind=["road"], easting=[300], northing=[0])
    near = wx.BlastSurroundings(law).fit(SQUARE, places)
    assert near.rules_.house_distance == 500
    with pytest.raises(ValidationError, match="`law` or `rules`"):
        wx.BlastSurroundings(law, rules="france").fit(SQUARE, places)


@pytest.mark.parametrize(
    "given, kind",
    [
        (("building", None, None), "building"),
        (("road", "road", "primary"), "road"),
        (("road", "road", "footway"), "path"),
        (("road", "rail", "unknown"), "railway"),
        (("road", "water", None), None),
        (("water", "river", "river"), "water"),
        (("water", "human_made", "swimming_pool"), None),
        (("land", "protected", "forest"), "protected area"),
        (("land", "residential", None), None),
        (("work", "power", "power_line"), "power line"),
        (("work", "water", "drinking_water"), "water point"),
        (("work", "barrier", "wall"), None),
    ],
)
def test_name_kind(given, kind):
    assert _open_maps.name_kind(*given) == kind


@pytest.fixture
def server(monkeypatch):
    """A small free map, 300 m to the east of the quarry."""
    pytest.importorskip("pyproj")
    pa = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    from watex.utils.geo import to_latlon

    files, asked = {}, []

    def degrees(points):
        latitude, longitude = to_latlon(
            *np.transpose(points), epsg=32630
        )
        return np.column_stack([longitude, latitude])

    def add(layer, shapes):
        rows = []
        for points, code, subtype, detail in shapes:
            points = degrees(np.add(points, (500_000, 600_000)))
            low, high = points.min(axis=0), points.max(axis=0)
            rows.append(
                {
                    "geometry": wkb(points, code),
                    "names": {"primary": "Name"},
                    "subtype": subtype,
                    "class": detail,
                    "sources": [
                        {
                            "dataset": "Test",
                            "update_time": "2026-01-02T00",
                            "confidence": 0.8,
                        }
                    ],
                    "bbox": {
                        "xmin": low[0],
                        "ymin": low[1],
                        "xmax": high[0],
                        "ymax": high[1],
                    },
                }
            )
        out = io.BytesIO()
        parquet.write_table(pa.Table.from_pylist(rows), out)
        key = f"release/2026-02/{_open_maps._LAYERS[layer]}a.parquet"
        files[key] = out.getvalue()

    house = [(400, 0), (410, 0), (410, 9), (400, 0)]
    far = np.add(house, (90_000, 0))
    add("building", [(house, 3, None, None), (far, 3, None, None)])
    add("road", [([(300, -99), (300, 99)], 2, "road", "track")])
    add("water", [([(9_000, 0), (9_000, 9)], 2, "river", "river")])
    add("land", [(house, 3, "residential", None)])
    add("work", [([(200, 0)], 1, "water", "drinking_water")])

    def urlopen(request, timeout):
        url = _open_maps.urllib.parse.unquote(request.full_url)
        asked.append(url)
        if "delimiter=" in url:
            return io.BytesIO(
                b"<Prefix>release/2026-01/</Prefix>"
                b"<Prefix>release/2026-02/</Prefix>"
            )
        if "prefix=" in url:
            prefix = url.split("prefix=")[1].split("&")[0]
            text = "".join(
                f"<Key>{k}</Key><Size>{len(v)}</Size>"
                for k, v in files.items()
                if k.startswith(prefix)
            )
            if "continuation" not in url:
                text = (
                    "<NextContinuationToken>b</NextContinuationToken>"
                )
            return io.BytesIO(text.encode())
        data = files[url.removeprefix(_open_maps._SERVER)]
        start, stop = request.get_header("Range")[6:].split("-")
        return io.BytesIO(data[int(start) : int(stop) + 1])

    monkeypatch.setattr(_open_maps.urllib.request, "urlopen", urlopen)
    return asked


def test_load_places(server, tmp_path):
    corners = np.add(SQUARE, (500_000, 600_000))
    (tmp_path / "index_road_2025-01.json").write_text("{}")
    places = wx.load_places(corners, crs=32630, folder=tmp_path)
    assert places["kind"].tolist() == [
        "water point",
        "road",
        "building",
    ]
    assert places["date"].unique().tolist() == ["2026-01-02"]
    assert places.attrs["release"] == "2026-02"
    assert "OpenStreetMap" in places.attrs["credit"]
    near = wx.BlastSurroundings().fit(corners, places)
    assert_allclose(
        near.places_["distance"], [100, 200, 300], atol=0.01
    )
    assert "latitude" in near.to_visit()
    # The corners of the quarry never leave the computer.
    assert not any("500000" in url for url in server)
    assert not (tmp_path / "index_road_2025-01.json").exists()
    # The second time, nothing is read online.
    server.clear()
    again = wx.load_places(corners, crs=32630, folder=tmp_path)
    assert server == []
    assert len(again) == 3
    # Another place of the world uses the kept index.
    moved = wx.load_places(
        corners + (0, 50_000), crs=32630, folder=tmp_path
    )
    assert len(moved) == 0
    assert len(server) == 1
    index = json.loads(
        (tmp_path / "index_road_2026-02.json").read_text()
    )
    assert len(index["files"]) == 1


def test_no_internet(monkeypatch, tmp_path):
    pytest.importorskip("pyproj")
    corners = np.add(SQUARE, (500_000, 600_000))
    tries = []

    def lost(request, timeout):
        tries.append(1)
        raise OSError("no network")

    monkeypatch.setattr(_open_maps.urllib.request, "urlopen", lost)
    with pytest.raises(SurveyError, match="internet"):
        wx.load_places(corners, crs=32630, folder=tmp_path)
    assert len(tries) == 4

    def refused(request, timeout):
        tries.append(1)
        raise urllib.error.HTTPError("u", 403, "no", {}, io.BytesIO())

    monkeypatch.setattr(_open_maps.urllib.request, "urlopen", refused)
    with pytest.raises(SurveyError, match="403"):
        wx.load_places(corners, crs=32630, folder=tmp_path)
    assert len(tries) == 5


def test_empty_server(monkeypatch, tmp_path):
    pytest.importorskip("pyproj")
    monkeypatch.setattr(_open_maps, "_get", lambda *_: b"")
    corners = np.add(SQUARE, (500_000, 600_000))
    with pytest.raises(SurveyError, match="no map"):
        wx.load_places(corners, crs=32630, folder=tmp_path)


def test_wrong_crs(tmp_path):
    pytest.importorskip("pyproj")
    corners = np.add(SQUARE, 1e9)
    with pytest.raises(ValidationError, match="crs=32630"):
        wx.load_places(corners, crs=32630, folder=tmp_path)
