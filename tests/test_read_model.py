"""The files of Leapfrog and AutoCAD that WATex reads."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError
from watex.exchange._omf import _Writer
from watex.exchange._shapes import Mesh, Paths, Points, Volume


def write(path, *shapes):
    with path.open("wb") as file:
        _Writer(file).write(path.stem, list(shapes), "")
    return wx.read_model(path)


def slope(name="Ground", low=0.0):
    """Return a plane of 100 x 100 m: up = 10 + 0.1 east + low."""
    east, north = np.meshgrid(np.linspace(0, 100, 6), [0, 50, 100])
    x, y = east.ravel(), north.ravel()
    node = np.arange(18).reshape(3, 6)
    a, b = node[:-1, :-1].ravel(), node[:-1, 1:].ravel()
    c, d = node[1:, 1:].ravel(), node[1:, :-1].ravel()
    faces = np.stack([a, b, c, a, c, d], 1).reshape(-1, 3)
    places = np.column_stack([x, y, 10 + 0.1 * x + low])
    return Mesh(name, places, faces)


def draw(path, *entities, head=(), blocks=()):
    """Write a DXF from (code, value) pairs."""
    rows = [(0, "SECTION"), (2, "HEADER"), *head, (0, "ENDSEC")]
    rows += [(0, "SECTION"), (2, "BLOCKS"), *blocks, (0, "ENDSEC")]
    rows += [(0, "SECTION"), (2, "ENTITIES")]
    rows += [pair for entity in entities for pair in entity]
    rows += [(0, "ENDSEC"), (0, "EOF")]
    text = "".join(f"{c:>3}\r\n{v}\r\n" for c, v in rows)
    path.write_bytes(text.encode("cp1252"))
    return wx.read_model(path)


def entity(kind, layer, *places, **codes):
    out = [(0, kind), (8, layer)]
    for i, place in enumerate(places):
        out += [(10 * (k + 1) + i, v) for k, v in enumerate(place)]
    return out + [(int(c[1:]), v) for c, v in codes.items()]


# The Open Mining Format.


def test_every_shape_comes_back(tmp_path):
    rng = np.random.default_rng(0)
    turned = np.array([[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]])
    sizes = np.array([2.0, 3]), np.array([5.0] * 4), np.ones(3)
    block = Volume(
        "Blocks",
        np.array([1e5, 2e5, 50]),
        sizes,
        {"Cu": rng.random((2, 4, 3))},
        turned,
    )
    ground = slope()
    ground.values["slope"] = np.arange(20.0)
    ground.spots["height"] = ground.places[:, 2]
    line = Paths(
        "Road",
        rng.random((4, 3)),
        np.array([[0, 1], [2, 3]]),
        {"width": np.array([4.0, np.nan])},
        {"use": np.array(["truck", ""], dtype=object)},
        {"grade": rng.random(4)},
    )
    site = write(tmp_path / "a.omf", block, ground, line)
    assert site.names == ["Blocks", "Ground", "Road"]
    assert not site.log
    found = site.shapes
    np.testing.assert_array_equal(
        found["Blocks"].values["Cu"], block.values["Cu"]
    )
    np.testing.assert_array_equal(
        found["Ground"].values["slope"], np.arange(20)
    )
    np.testing.assert_array_equal(
        found["Road"].spots["grade"], line.spots["grade"]
    )
    table = site["Blocks"]
    # The middle of the first block, in the turned directions.
    first = [1e5 + 0.8 * 1 - 0.6 * 2.5, 2e5 + 0.6 + 0.8 * 2.5, 50.5]
    np.testing.assert_allclose(table.iloc[0, :3], first)
    assert len(table) == 24
    assert site["Ground"]["height"].max() == 20
    road = site["Road"]
    assert road["use"].tolist() == ["truck", ""]
    assert np.isnan(road["width"][1])
    summary = site.summarize()
    assert summary["count"].tolist() == [24, 20, 2]
    assert "set of lines" in repr(site)
    for axis in ("easting", "northing"):
        assert summary[f"{axis}_min"]["Blocks"] == pytest.approx(
            {"easting": 1e5 - 12, "northing": 2e5}[axis]
        )


def test_boreholes_come_back(tmp_path):
    depth = np.arange(0, 60, 3.0)
    rows = pd.DataFrame(
        [(h, d, d + 3, d / 10) for h in ("B2", "A1") for d in depth],
        columns=["hole", "from", "to", "Cu"],
    )
    # One sample is missing in the middle.
    rows = rows.drop(index=5)
    top = pd.DataFrame(
        {
            "hole": ["A1", "B2"],
            "easting": [500.0, 560],
            "northing": [900.0, 905],
            "elevation": [120.0, 118],
            "azimuth": [90.0, 200],
            "dip": [60.0, 75],
            "length": 60.0,
        }
    )
    bend = pd.DataFrame(
        {
            "hole": ["A1", "A1"],
            "depth": [0.0, 60],
            "azimuth": [90.0, 110],
            "dip": [60.0, 50],
        }
    )
    holes = wx.Boreholes({"assays": rows}, top, bend)
    wx.write_model(holes, tmp_path / "holes.omf")
    site = wx.read_model(tmp_path / "holes.omf")
    lines = next(n for n in site.names if "assays" in n)
    back = site.to_boreholes(lines)
    assert not back.log
    old = holes.place("assays").sort_values(["hole", "from"])
    new = back.place("samples").sort_values(["hole", "from"])
    for name in ("from", "to", "Cu"):
        np.testing.assert_allclose(new[name], old[name], atol=0.01)
    for name in ("easting", "northing", "elevation"):
        np.testing.assert_allclose(new[name], old[name], atol=0.05)
    np.testing.assert_allclose(back.collars["dip"][1], 75, atol=0.01)
    # Without the depths, as Leapfrog writes them.
    for shape in site.shapes.values():
        shape.values.pop("from", None)
        shape.values.pop("to", None)
    again = site.to_boreholes(lines).place("samples")
    np.testing.assert_allclose(
        again[["from", "to"]], old[["from", "to"]], atol=0.02
    )
    # The paths have no values, so the assays are the only table.
    assert list(site.to_boreholes().tables) == ["samples"]
    with pytest.raises(ValidationError, match="Give `hole`"):
        site.to_boreholes(lines, hole="nothing")
    with pytest.raises(ValidationError, match="is a set of points"):
        site.to_boreholes(next(n for n in site if "boreh" in n))


def test_several_tables_of_boreholes(tmp_path):
    tables = {
        "assays": {"from": [0, 5], "to": [5, 20], "Cu": [1, 2.0]},
        "rocks": {"from": [0], "to": [30], "rock": ["granite"]},
    }
    top = {"easting": [1.0], "northing": [2], "elevation": [3]}
    top |= {"azimuth": [0], "dip": [90], "length": [30]}
    holes = wx.Boreholes(
        {
            n: pd.DataFrame({"hole": "A", **t})
            for n, t in tables.items()
        },
        pd.DataFrame({"hole": ["A"], **top}),
    )
    path = wx.write_model({"Mine": holes}, tmp_path / "a.omf")
    back = wx.read_model(path).to_boreholes()
    assert set(back.tables) == {"Mine assays", "Mine rocks"}
    assert back.tables["Mine rocks"]["rock"].tolist() == ["granite"]
    assert back.collars["length"].tolist() == [30]
    assert not back.log


def test_samples_without_a_collar(tmp_path):
    places = np.array([[0, 0, 80.0], [0, 0, 90], [0, 0, 70]])
    line = Paths(
        "Samples",
        places,
        # From the bottom to the top, and not in order.
        np.array([[2, 0], [0, 1]]),
        {"Hole-ID": np.array(["X", "X"], dtype=object)},
    )
    holes = write(tmp_path / "a.omf", line).to_boreholes()
    assert "no collar" in holes.log[-1]
    assert holes.tables["samples"]["from"].tolist() == [0, 10]
    assert holes.collars["elevation"][0] == 90
    assert holes.collars["dip"][0] == pytest.approx(90)


def test_damaged_files(tmp_path):
    path = tmp_path / "a.omf"
    with pytest.raises(ValidationError, match="no file"):
        wx.read_model(path)
    write(path, slope())
    whole = path.read_bytes()
    path.write_bytes(whole[:-40])
    with pytest.raises(ValidationError, match="cut or damaged"):
        wx.read_model(path)
    path.write_bytes(b"PK\x03\x04" + whole)
    with pytest.raises(ValidationError, match="version 2"):
        wx.read_model(path)
    path.write_bytes(b"hello")
    with pytest.raises(ValidationError, match="not an OMF"):
        wx.read_model(path)
    # Arrays that are damaged take only their shape away.
    bad = bytearray(whole)
    bad[60:80] = bytes(20)
    path.write_bytes(bytes(bad))
    with pytest.raises(ValidationError, match="can not be read"):
        wx.read_model(path)
    for name, word in (("a.dwg", "Save As"), ("a.txt", "give an")):
        (tmp_path / name).write_text("x")
        with pytest.raises(ValidationError, match=word):
            wx.read_model(tmp_path / name)


# The ground and the sections.


def test_ground_under_a_line(tmp_path):
    fold = Mesh(
        "Fold",
        np.array([[0, 0, 1.0], [9, 0, 1], [0, 9, 1], [0, 0, 5]]),
        np.array([[0, 1, 2], [3, 1, 2]]),
    )
    site = write(tmp_path / "a.omf", slope(), fold)
    found = site.find_heights("Ground", [(50, 20), (20, 50), (-1, 0)])
    np.testing.assert_allclose(found, [15, 12, np.nan])
    # The highest place of a surface that is above itself.
    assert site.find_heights("Fold", [(0, 0)])[0] == 5
    path = [(10, 10), (90, 10), (90, 50)]
    ground = site.find_ground("Ground", path, spacing=7)
    assert ground["x"].iloc[-1] == 120
    assert 80 in ground["x"].to_numpy()
    east = np.minimum(10 + ground["x"], 90)
    np.testing.assert_allclose(ground["elevation"], 10 + 0.1 * east)
    plan = wx.make_survey(n_electrodes=20, spacing=5)
    plan = plan.with_topography(ground)
    assert plan.electrodes["elevation"].iloc[0] == pytest.approx(11)
    with pytest.raises(ValidationError, match="only from 0 to"):
        site.find_ground("Ground", [(50, 50), (150, 50)])
    with pytest.raises(ValidationError, match="same coordinate"):
        site.find_ground("Ground", [(500, 50), (550, 50)])
    with pytest.raises(ValidationError, match="There is no 'Road'"):
        site.find_ground("Road", path)


def test_cut_of_surfaces(tmp_path):
    site = write(tmp_path / "a.omf", slope(), slope("Rock", -8))
    # Along a side of the triangles, and over the end of the plane.
    for north in (50, 50.7):
        cut = site.cut("Rock", [(-20, north), (60, north)])
        assert cut[["x", "x_end"]].min(axis=None) == pytest.approx(20)
        assert cut[["x", "x_end"]].max(axis=None) == pytest.approx(80)
        long = (cut["x_end"] - cut["x"]).abs().sum()
        assert long == pytest.approx(60)
        np.testing.assert_allclose(
            cut["elevation"], 2 + 0.1 * (cut["x"] - 20), atol=1e-6
        )
    path = [(5, 5), (60, 30), (95, 80)]
    ax = site.plot_cut(path)
    assert ax.get_legend_handles_labels()[1] == ["Ground", "Rock"]
    limits = ax.get_xlim()
    site.plot_cut([(0, 0), (1000, 1000)], "Rock", ax=ax)
    assert ax.get_xlim() == limits
    with pytest.raises(ValidationError, match="No surface"):
        site.plot_cut([(500, 0), (600, 0)])
    site.plot()
    site.plot("Rock")
    plt.close("all")


# The drawings.


def test_lines_of_a_drawing(tmp_path):
    light = entity("LWPOLYLINE", "PIT", _38=7, _70=1)
    # Half a circle between two corners, then back.
    light += [(10, 0), (20, 0), (42, 1), (10, 10), (20, 0)]
    site = draw(
        tmp_path / "a.dxf",
        light,
        entity("LINE", "ROAD", (0, 0, 1), (30, 40, 1)),
        entity("LINE", "ROAD", (30, 40, 1), (30, 90, 1)),
        entity("CIRCLE", "TANK", (5, 5, 2), _40=3),
        entity("LINE", "PLAN", (0, 0, 0), (1, 1, 0), _67=1),
        entity("HATCH", "PIT"),
    )
    assert site.names == ["PIT", "ROAD", "TANK"]
    assert site.log == ["1 HATCH left out."]
    road = site["ROAD"]
    assert road["line"].tolist() == [1, 2]
    pit = site.shapes["PIT"].places
    assert (pit[:, 2] == 7).all()
    from_middle = np.hypot(pit[:, 0] - 5, pit[:, 1])
    np.testing.assert_allclose(from_middle, 5)
    assert pit[:, 1].min() == pytest.approx(-5)
    np.testing.assert_allclose(pit[0], pit[-1])
    tank = site.shapes["TANK"].places
    np.testing.assert_allclose(
        np.hypot(tank[:, 0] - 5, tank[:, 1] - 5), 3
    )


def test_faces_of_a_drawing(tmp_path):
    box = [(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)]
    corner = [
        entity("VERTEX", "BODY", place, _70=192) for place in box
    ]
    faces = [entity("VERTEX", "BODY", _70=128, _71=1, _72=-2, _73=3)]
    faces[0] += [(74, 4)]
    body = entity("POLYLINE", "BODY", (0, 0, 0), _66=1, _70=64)
    body += [pair for part in corner + faces for pair in part]
    net = entity("POLYLINE", "NET", (0, 0, 0), _70=16, _71=2, _72=3)
    for i in range(2):
        for j in range(3):
            net += entity("VERTEX", "NET", (10 * i, 10 * j, 5), _70=64)
    site = draw(
        tmp_path / "a.dxf",
        [*body, (0, "SEQEND")],
        [*net, (0, "SEQEND")],
        entity("3DFACE", "FAULT", *[(x, y, 1) for x, y, _ in box]),
        entity("3DFACE", "FAULT", *[(x, y, 1) for x, y, _ in box[:3]]),
    )
    size = {}
    for name, shape in site.shapes.items():
        a, b, c = np.moveaxis(shape.places[shape.triangles], 1, 0)
        cross = np.cross(b - a, c - a)
        size[name] = np.linalg.norm(cross, axis=1).sum() / 2
    assert size == {"BODY": 12, "NET": 200, "FAULT": 18}
    assert len(site.shapes["NET"].places) == 6
    assert site.find_heights("NET", [(5, 5)])[0] == 5


def test_blocks_and_words(tmp_path):
    symbol = entity("BLOCK", "0", (1, 1, 0), _2="DRILL")
    symbol += entity("LINE", "0", (1, 1, 0), (2, 1, 0))
    symbol += entity("POINT", "INSIDE", (1, 1, 0))
    symbol += [(0, "ENDBLK")]
    place = entity(
        "INSERT",
        "HOLES",
        (100, 200, 30),
        _2="DRILL",
        _41=2,
        _42=2,
        _43=2,
        _50=90,
    )
    lost = entity("INSERT", "HOLES", (0, 0, 0), _2="NOTHING")
    word = r"\A1;{\fArial|b0;Entrée} 25%%d\PNord"
    site = draw(
        tmp_path / "a.dxf",
        place,
        lost,
        entity("MTEXT", "NAMES", (7, 8, 9), _1=word),
        head=[
            *((9, "$ACADVER"), (1, "AC1015")),
            *((9, "$DWGCODEPAGE"), (3, "ANSI_1252")),
            *((9, "$INSUNITS"), (70, 4)),
        ],
        blocks=symbol,
    )
    line = site["HOLES"].iloc[0]
    found = line[["easting", "northing", "elevation"]].tolist()
    np.testing.assert_allclose(found, [100, 200, 30])
    found = line[["easting_end", "northing_end"]].tolist()
    np.testing.assert_allclose(found, [100, 202])
    assert site["INSIDE"]["northing"][0] == 200
    assert site["NAMES"]["text"][0] == "Entrée 25° Nord"
    assert "millimetres" in site.log[0]
    assert "INSERT without its block" in site.log[1]


def test_flat_entities_that_are_turned(tmp_path):
    # Seen from the other side, the east is on the left.
    circle = entity("CIRCLE", "A", (5, 2, 1), _40=1)
    circle += [(210, 0), (220, 0), (230, -1)]
    site = draw(tmp_path / "a.dxf", circle)
    middle = np.unique(site.shapes["A"].places, axis=0).mean(axis=0)
    np.testing.assert_allclose(middle, [-5, 2, -1], atol=0.05)


def test_drawings_that_can_not_be_read(tmp_path):
    path = tmp_path / "a.dxf"
    path.write_bytes(b"AutoCAD Binary DXF\r\n\x1a\x00")
    with pytest.raises(ValidationError, match="ASCII DXF"):
        wx.read_model(path)
    path.write_bytes(b"AC1032\x00\x00")
    with pytest.raises(ValidationError, match="DWG"):
        wx.read_model(path)
    path.write_text("easting,northing\n1,2\n")
    with pytest.raises(ValidationError, match="damaged near"):
        wx.read_model(path)
    path.write_text("0\nEOF\n")
    with pytest.raises(ValidationError, match="not a DXF"):
        wx.read_model(path)
    with pytest.raises(ValidationError, match="nothing that WATex"):
        draw(path, entity("HATCH", "A"))


def test_from_one_format_to_the_other(tmp_path):
    road = Paths(
        "Road", np.array([[0, 0, 1.0], [5, 5, 2]]), np.array([[0, 1]])
    )
    where = Points("Wells", np.array([[1, 2, 3.0]]))
    site = write(tmp_path / "a.omf", slope(), road, where)
    wx.write_model(site, tmp_path / "b.dxf")
    back = wx.read_model(tmp_path / "b.dxf")
    assert back.names == ["GROUND", "ROAD", "WELLS"]
    np.testing.assert_allclose(
        back.find_heights("GROUND", [(33, 44)]), 13.3
    )
