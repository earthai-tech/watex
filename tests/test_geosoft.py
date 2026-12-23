"""Files of Geosoft, ArcGIS and Surfer."""

import runpy
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError

SCRIPTS = Path(__file__).parents[1] / "docs" / "scripts"


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(SCRIPTS))
    try:
        return runpy.run_path(
            str(SCRIPTS / "generate_tutorial_quarry.py")
        )
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.fixture
def grid():
    x, y = np.arange(5000, 5101, 10.0), np.arange(9000, 9061, 10.0)
    values = 100 + (x - 5000) + 3 * (y[:, None] - 9000)
    values[0, :3] = np.nan
    return wx.MapGrid(x, y, values, name="resistivity", crs=32630)


@pytest.fixture
def stations():
    return pd.DataFrame(
        {
            "line": [0.0, 0.0, 50.0, 50.0],
            "easting": [500000.0, 500010.0, 500000.0, 500010.5],
            "northing": [9e5, 9e5, 900050.0, 900050.0],
            "resistivity": [120.0, np.nan, 80.25, 60.0],
            "ground": ["wet clay", "sand", "é", "rock"],
        }
    )


@pytest.mark.parametrize("packed", [(), ("Rho", "note")])
def test_database(script, tmp_path, packed):
    lines = {
        f"L{n}": pd.DataFrame(
            {
                "x": np.arange(300.0) + n,
                "Rho": np.r_[np.nan, np.arange(299.0)],
                "note": [f"place {i}" for i in range(300)],
            }
        )
        for n in (-40, 0)
    }
    path = tmp_path / "a.gdb"
    script["write_database"](path, lines, packed)
    table = wx.read_geosoft(path)
    assert table["line"].unique().tolist() == [-40, 0]
    for n, name in ((-40, "L-40"), (0, "L0")):
        rows = table[table["line"] == n].drop(columns="line")
        pd.testing.assert_frame_equal(
            rows.reset_index(drop=True), lines[name], check_dtype=False
        )


def test_repeated_text_is_unpacked():
    from watex.io._geosoft import _PACK, _unpack

    # "ab", then 6 letters copied from 2 letters before.
    small = b"\xc7\xd6\xe5\xf4\x04\x00ab\x05\x02"
    raw = _PACK + struct.pack("<4i", 1, 0, 8, len(small)) + small
    assert _unpack(raw, 0, 8) == b"abababab"


def test_unknown_database(script, tmp_path):
    path = tmp_path / "a.gdb"
    lines = {"L0": pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})}
    script["write_database"](path, lines)
    raw = path.read_bytes()
    for wrong in (
        raw[:60],
        raw.replace(b"\xcc\xcc\x00\xff", b"\xcc\xcc\x01\xff"),
        raw[:-1100],
    ):
        path.write_bytes(wrong)
        with pytest.raises(SurveyError, match="Geosoft XYZ"):
            wx.read_geosoft(path)
    path.write_bytes(b"other")
    with pytest.raises(SurveyError, match="not a database"):
        wx.read_geosoft(path)
    (tmp_path / "arcgis.gdb").mkdir()
    with pytest.raises(SurveyError, match="geodatabase of ArcGIS"):
        wx.read_geosoft(tmp_path / "arcgis.gdb")


def test_xyz(stations, tmp_path):
    path = wx.export_map(stations, tmp_path / "a.xyz")
    text = path.read_text(encoding="cp1252").splitlines()
    assert text[:3] == [
        "/ easting northing resistivity ground",
        "Line 0",
        "500000 900000 120 wet_clay",
    ]
    again = wx.read_geosoft(path)
    pd.testing.assert_frame_equal(
        again.drop(columns="ground"), stations.drop(columns="ground")
    )
    path.write_text(
        "/ made by hand in 2026\nLine L10\n1 2 3\nTie 5\n4 5 *\n"
    )
    again = wx.read_geosoft(path)
    assert again.columns.tolist() == [
        *("line", "easting", "northing", "value_1")
    ]
    assert again["line"].tolist() == [10, 5]
    path.write_text("1 2 3\n4 5\n")
    with pytest.raises(SurveyError, match="same number"):
        wx.read_geosoft(path)


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("a.grd", {}),
        ("a.grd", {"format": "surfer"}),
        ("a.asc", {}),
    ],
)
def test_grids(grid, tmp_path, name, options):
    path = grid.save(tmp_path / name, **options)
    again = wx.read_grid(path)
    np.testing.assert_allclose(again.x, grid.x)
    np.testing.assert_allclose(again.y, grid.y)
    np.testing.assert_allclose(again.values, grid.values, rtol=1e-6)


def test_compressed_grid(script, tmp_path):
    rows = script["make_map"]()
    path = tmp_path / "a.grd"
    script["write_grid"](path, rows)
    assert struct.unpack("<i", path.read_bytes()[:4])[0] == 1028
    grid = wx.read_grid(path)
    assert np.nanmax(grid.values) > 0.8 * rows["Rho"].max()
    raw = bytearray(path.read_bytes())
    raw[52:60] = struct.pack("<d", 30)
    path.write_bytes(raw)
    with pytest.raises(SurveyError, match="turned by 30"):
        wx.read_grid(path)
    path.write_bytes(bytes(raw[:52]) + bytes(8) + raw[60:300])
    with pytest.raises(SurveyError, match="damaged"):
        wx.read_grid(path)


def test_whole_numbers_in_a_grid(grid, tmp_path):
    path = grid.save(tmp_path / "a.grd")
    head = bytearray(path.read_bytes()[:512])
    # Two-byte numbers, column after column, times 10 plus 5.
    head[:20] = struct.pack("<5i", 2, 1, 11, 7, -1)
    head[60:76] = struct.pack("<2d", 5, 10)
    cells = np.nan_to_num((grid.values - 5) * 10, nan=-32767)
    path.write_bytes(head + cells.T.astype("<i2").tobytes())
    np.testing.assert_allclose(wx.read_grid(path).values, grid.values)


def test_binary_grids_of_surfer(grid, tmp_path):
    path = tmp_path / "a.grd"
    x, y = grid.x, grid.y
    full = np.where(np.isnan(grid.values), 1.70141e38, grid.values)
    head = struct.pack("<2h6d", 11, 7, x[0], x[-1], y[0], y[-1], 0, 1)
    path.write_bytes(b"DSBB" + head + full.astype("<f4").tobytes())
    np.testing.assert_allclose(wx.read_grid(path).values, grid.values)
    body = struct.pack(
        "<2i8d", 7, 11, x[0], y[0], 10, 10, 0, 1, 0, 1.70141e38
    )
    path.write_bytes(
        b"DSRB"
        + struct.pack("<2i", 4, 2)
        + b"GRID"
        + struct.pack("<i", 72)
        + body
        + b"DATA"
        + struct.pack("<i", 8 * full.size)
        + full.astype("<f8").tobytes()
    )
    np.testing.assert_allclose(wx.read_grid(path).values, grid.values)


def test_make_grid():
    x, y = np.meshgrid(
        np.arange(0, 401, 100.0), np.arange(0, 301, 10.0)
    )
    survey = pd.DataFrame({"x": x.ravel(), "y": y.ravel()})
    survey["resistivity"] = 50 * np.exp(survey["y"] / 100)
    survey.loc[40, "resistivity"] = 3
    grid = wx.make_grid(survey, step=10)
    assert np.nanmin(grid.values) > 2.9
    # The surface goes through the measurements.
    assert grid.values[20, 30] == pytest.approx(
        50 * np.exp(2), rel=0.01
    )
    assert np.isfinite(grid.values).all()
    # A corner without stations stays empty.
    hole = survey[(survey["x"] < 250) | (survey["y"] < 100)]
    assert np.isnan(wx.make_grid(hole, step=10).values[-1, -1])
    with pytest.raises(SurveyError, match="straight line"):
        wx.make_grid(survey[survey["x"] == 0])
    with pytest.raises(SurveyError, match="above zero"):
        wx.make_grid(survey.assign(resistivity=-1.0))
    with pytest.raises(SurveyError, match="not found"):
        wx.make_grid(survey, "rho")


def test_outline_with_a_hole():
    x = np.arange(-50, 51, 1.0)
    away = np.hypot(x, x[:, None])
    values = np.where((away < 40) & (away > 20), 1.0, 0.0)
    grid = wx.MapGrid(x + 7e5, x + 9e5, values)
    ring = grid.outline(0.5)
    assert ring["part"].unique().tolist() == [0, 1]
    expected = np.pi * (40**2 - 20**2)
    assert grid.area(0.5) == pytest.approx(expected, rel=0.03)
    assert ring["area"].iloc[0] == pytest.approx(grid.area(0.5))
    outside = grid.area(0.5, above=False)
    assert outside + grid.area(0.5) == pytest.approx(100**2)
    with pytest.raises(SurveyError, match="above 3"):
        grid.outline(3)


def test_grid_is_checked(grid, tmp_path):
    with pytest.raises(ValidationError, match="constant step"):
        wx.MapGrid([0, 1, 3], [0, 1], np.zeros((2, 3)))
    with pytest.raises(ValidationError, match="one row"):
        wx.MapGrid([0, 1, 2], [0, 1], np.zeros((3, 2)))
    with pytest.raises(ValidationError, match="cannot write"):
        grid.save(tmp_path / "a.map")
    flat = wx.MapGrid([0, 1, 2], [0, 2], np.zeros((2, 3)))
    with pytest.raises(ValidationError, match="same step"):
        flat.save(tmp_path / "a.asc")
    ax = grid.plot()
    assert ax.get_xlabel()
    with pytest.raises(SurveyError, match="log=False"):
        flat.plot(log=True)


@pytest.mark.parametrize("name", ["a.shp", "a.geojson"])
def test_points(stations, tmp_path, name):
    path = wx.export_map(stations, tmp_path / name, crs="EPSG:32630")
    again = wx.read_shapes(path)
    assert again["shape"].tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(again["easting"], stations["easting"])
    assert again["ground"].tolist() == stations["ground"].tolist()
    value = again.filter(like="resist").iloc[:, 0].astype(float)
    np.testing.assert_allclose(value, stations["resistivity"])
    if name.endswith("shp"):
        text = path.with_suffix(".prj").read_text()
        assert (
            "UTM_Zone_30N" in text
            and '"Central_Meridian",-3.0' in text
        )
        # Without a system, an old one must not stay.
        wx.export_map(stations, path)
        assert not path.with_suffix(".prj").exists()


@pytest.mark.parametrize("name", ["a.shp", "a.geojson"])
def test_lines_and_polygons(stations, tmp_path, name):
    path = wx.export_map(stations, tmp_path / name, shape="lines")
    again = wx.read_shapes(path)
    assert again["shape"].tolist() == [1, 1, 2, 2]
    assert again["line"].tolist() == [0, 0, 50, 50]
    x = np.arange(-50, 51, 1.0)
    away = np.hypot(x, x[:, None])
    grid = wx.MapGrid(x, x, ((away < 40) & (away > 20)) * 1.0)
    ring = grid.outline(0.5)
    wx.export_map(ring, path, shape="polygon")
    again = wx.read_shapes(path)
    assert again["part"].unique().tolist() == [0, 1]
    assert len(again) == len(ring)
    assert again["area"].iloc[0] == pytest.approx(ring["area"].iloc[0])


def test_degrees(tmp_path):
    table = pd.DataFrame({"lon": [-3.5, -3.4], "lat": [6.0, 6.1]})
    for name in ("a.shp", "a.geojson"):
        path = wx.export_map(table, tmp_path / name)
        assert wx.read_shapes(path)["longitude"].tolist() == [
            -3.5,
            -3.4,
        ]
    with pytest.raises(ValidationError, match="WGS 84"):
        wx.export_map(table, tmp_path / "a.shp", crs=32630)


def test_polygon_of_geosoft(tmp_path):
    path = tmp_path / "a.ply"
    path.write_text("/#Units=m,1\npoly 1\n0 0\n10 0\n10 10\n")
    edge = wx.read_shapes(path)
    assert edge["easting"].tolist() == [0, 10, 10]
    wx.export_map(edge, path)
    assert len(wx.read_shapes(path)) == 4
    path.write_text("ply\nformat ascii 1.0\n")
    with pytest.raises(SurveyError, match="3D model"):
        wx.read_shapes(path)


def test_export_is_checked(stations, tmp_path):
    for name in ("a.map", "a.mxd", "a.gdb"):
        with pytest.raises(ValidationError, match="cannot write"):
            wx.export_map(stations, tmp_path / name)
    with pytest.raises(ValidationError, match="EPSG code"):
        wx.export_map(stations, tmp_path / "a.shp", crs="UTM 30")
    with pytest.raises(SurveyError, match="no coordinates"):
        wx.export_map(
            stations.assign(easting=np.nan), tmp_path / "a.shp"
        )
    with pytest.raises(SurveyError, match="too few"):
        wx.export_map(stations, tmp_path / "a.shp", shape="polygon")
    (tmp_path / "bad.shp").write_bytes(b"123456")
    with pytest.raises(SurveyError, match="damaged"):
        wx.read_shapes(tmp_path / "bad.shp")


def test_links_of_a_map(tmp_path):
    (tmp_path / "lines.gdb").write_bytes(b"")
    wide = "C:\\work\\Rock.grd".encode("utf-16le")
    path = tmp_path / "a.mxd"
    path.write_bytes(b"\0\1.\\lines.gdb\0\0\0" + wide + b"\0\0")
    links = wx.read_map_links(path)
    assert links["file"].tolist() == [
        "lines.gdb",
        "C:\\work\\Rock.grd",
    ]
    assert links["kind"].tolist() == ["database", "grid"]
    assert links["found"].astype(bool).tolist() == [True, False]
    path.write_bytes(b"nothing here")
    with pytest.raises(SurveyError, match="names no data file"):
        wx.read_map_links(path)
