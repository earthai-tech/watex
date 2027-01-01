"""Results that go to the programs of mines and engineering."""

import json
import struct
import zlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError, WatexWarning

E0, N0 = 412000, 765000
LINES = (0, 60, 120)


class Omf:
    """Read a file as its format says, without the code of WATex."""

    def __init__(self, path):
        self.raw = path.read_bytes()
        assert self.raw[:4] == b"\x84\x83\x82\x81"
        assert self.raw[4:36].rstrip(b"\0") == b"OMF-v0.9.0"
        start = struct.unpack("<Q", self.raw[52:60])[0]
        self.parts = json.loads(self.raw[start:])
        key = self.raw[36:52].hex()
        every = {k.replace("-", ""): v for k, v in self.parts.items()}
        self.project = every[key]
        self.items = {
            self.parts[k]["name"]: self.parts[k]
            for k in self.project["elements"]
        }

    def array(self, key):
        part = self.parts[key]["array"]
        if isinstance(part, list):
            return np.array(part)
        raw = self.raw[part["start"] : part["start"] + part["length"]]
        return np.frombuffer(zlib.decompress(raw), part["dtype"])

    def geometry(self, name):
        return self.parts[self.items[name]["geometry"]]

    def values(self, name):
        return {
            self.parts[k]["name"]: self.array(self.parts[k]["array"])
            for k in self.items[name]["data"]
        }

    def triangles(self, name):
        shape = self.geometry(name)
        places = self.array(shape["vertices"]).reshape(-1, 3)
        return places[self.array(shape["triangles"]).reshape(-1, 3)]


def volume_of(faces):
    faces = faces - faces.mean(axis=(0, 1))
    side = np.cross(faces[:, 1], faces[:, 2])
    return (faces[:, 0] * side).sum() / 6


@pytest.fixture(scope="module")
def site():
    """An ore body under a hill, with four boreholes."""
    x = np.linspace(0, 380, 20)
    plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=20)
    plan = plan.with_topography(
        pd.DataFrame({"x": x, "elevation": 300 + 30 * np.sin(x / 90)})
    )
    mesh = wx.Mesh2D.from_survey(plan)
    ore = mesh.box(x=(150, 230), depth=(15, 60))
    ground = wx.Ground2D(
        mesh, mesh.fill(900), chargeability=np.where(ore, 90, 5)
    )
    line = wx.IP().fit(ground.simulate(plan, random_state=0))
    block = wx.make_block(
        {
            f"L{y}": (line, [(E0, N0 + y), (E0 + 380, N0 + y)])
            for y in LINES
        },
        cell=20,
    )
    collars = pd.DataFrame(
        {
            "hole": ["D1", "D2", "D3", "D4"],
            "easting": E0 + np.array([170, 210, 190, 270]),
            "northing": N0 + np.array([0, 60, 120, 60]),
            "elevation": [320.0, 318, 322, 300],
            "azimuth": [90, 90, 0, 0],
            "dip": [60, 70, 90, 90],
        }
    )
    assays = pd.DataFrame(
        [
            (h, d, d + 4, 1.0 if h != "D4" and 15 < d < 60 else 0.05)
            for h in collars["hole"]
            for d in range(0, 80, 4)
        ],
        columns=["hole", "from", "to", "Cu"],
    )
    rocks = pd.DataFrame(
        {
            "hole": ["D1", "D1"],
            "from": [0, 10],
            "to": [10, 80],
            "rock": ["latérite", "granite"],
        }
    )
    drilled = wx.make_drillholes(collars, assays, grade="Cu")
    return SimpleNamespace(
        line=line,
        block=block,
        collars=collars,
        drilled=drilled,
        holes=wx.Boreholes(
            {"assays": assays, "rocks": rocks}, collars=collars
        ),
        ore=wx.OreEstimate(cutoff=0.3, density=2.7).fit(
            block, drilled
        ),
        bodies=wx.TargetBodies(chargeability=(20, None)).fit(block),
        quarry=wx.QuarryEstimate(floor=20).fit(block),
    )


def test_each_cell_has_its_value(site, tmp_path):
    file = Omf(wx.write_model(site.block, tmp_path / "a.omf"))
    shape, block = file.geometry("block"), site.block
    sizes = [np.array(shape[f"tensor_{a}"]) for a in "uvw"]
    x, y, z = (
        start + np.cumsum(size) - size / 2
        for start, size in zip(shape["origin"], sizes, strict=True)
    )
    found = file.values("block")["Resistivity (ohm.m)"]
    # The first axis of the format is the slowest one.
    found = found.reshape(len(x), len(y), len(z))
    np.testing.assert_allclose(x, block.easting)
    np.testing.assert_allclose(y, block.northing)
    tall = block.cell[1]
    for j in range(len(x)):
        for i in range(len(y)):
            depth = block.elevation[i, j] - z
            k = np.floor(depth / tall + 1e-6).astype(int)
            good = (k >= 0) & (k < len(block.depth))
            assert np.isnan(found[j, i, ~good]).all()
            np.testing.assert_allclose(
                found[j, i, good],
                block.values["resistivity"][k[good], i, j],
            )


def test_the_bodies_have_the_volume_that_watex_gives(site, tmp_path):
    items = {"Target": site.bodies, "Ore": site.ore}
    file = Omf(wx.write_model(items, tmp_path / "a.omf"))
    for i, volume in site.bodies.bodies_["volume"].items():
        # A positive volume: the sides face outward.
        found = volume_of(file.triangles(f"Target body {i}"))
        assert found == pytest.approx(volume, rel=1e-6)
    cells = np.nan_to_num(site.ore.chance_) >= 0.5
    assert volume_of(file.triangles("Ore body")) == pytest.approx(
        cells.sum() * site.block.cell_volume, rel=1e-6
    )
    grade = file.values("Ore block")["Expected grade, Cu (%)"]
    assert np.nanmax(grade) == np.nanmax(site.ore.grades_)
    # The same block gives its ground and its lines only once.
    assert sum("ground" in name for name in file.items) == 1
    assert sum("line" in name for name in file.items) == len(LINES)


def test_a_section_stands_on_its_path(site, tmp_path):
    path = [(E0, N0), (E0 + 200, N0), (E0 + 200, N0 - 180)]
    items = {"P1": (site.line, path)}
    file = Omf(wx.write_model(items, tmp_path / "a.omf"))
    faces = file.triangles("P1")
    assert faces[..., 0].max() == pytest.approx(E0 + 200)
    # The ends of a line have no measurement under them.
    assert N0 - 180 <= faces[..., 1].min() < N0 - 140
    ground = site.line.survey_.topography["elevation"]
    assert faces[..., 2].max() == pytest.approx(ground.max(), abs=1)
    values = file.values("P1")["Chargeability (mV/V)"]
    assert len(values) == len(faces)
    where = faces[values.argmax()].mean(axis=0)
    # The polarized body is from 150 to 230 m along the line.
    along = (where[0] - E0) + (N0 - where[1])
    assert 130 < along < 250
    scale = next(
        p
        for p in file.parts.values()
        if p["__class__"] == "ScalarColormap"
    )
    assert len(file.array(scale["gradient"])) == 128
    assert scale["limits"][0] < scale["limits"][1]


def test_boreholes_and_those_to_drill(site, tmp_path):
    items = {
        "Holes": site.holes,
        "Samples": site.drilled,
        "Next": site.ore.plan_boreholes(2),
        "GPS": site.collars[["hole", "easting", "northing"]].assign(
            elevation=300
        ),
    }
    file = Omf(wx.write_model(items, tmp_path / "a.omf"))
    words = file.values("Holes rocks")["rock"]
    assert list(words) == ["latérite", "granite"]
    for name in ("Holes assays", "Samples samples"):
        shape = file.geometry(name)
        places = file.array(shape["vertices"]).reshape(-1, 3)
        ends = places[file.array(shape["segments"]).reshape(-1, 2)]
        # D1 goes east with a dip of 60 degrees.
        move = ends[19, 1] - [E0 + 170, N0, 320]
        down = 80 * np.sin(np.radians(60))
        np.testing.assert_allclose(move, [40, 0, -down], atol=1e-6)
        assert file.values(name)["Cu"].max() == 1
    shape = file.geometry("Next")
    places = file.array(shape["vertices"]).reshape(-1, 3)
    length = np.linalg.norm(places[2:] - places[:2], axis=1)
    np.testing.assert_allclose(length, items["Next"]["length"])
    assert set(file.values("GPS")) == {"hole"}


def test_quarry(site, tmp_path):
    file = Omf(wx.write_model({"Q": site.quarry}, tmp_path / "a.omf"))
    top, low = (
        file.triangles(f"Q top of the rock{end}")[..., 2].mean()
        for end in ("", ", deepest")
    )
    assert low < top < file.triangles("Q ground")[..., 2].mean()
    assert "Q pit" in file.items


def test_dxf(site, tmp_path):
    items = {
        "Été": site.bodies,
        "P1": (site.line, [(E0, N0), (E0 + 380, N0)]),
        "Holes": site.holes,
    }
    with pytest.warns(WatexWarning, match="no cells"):
        path = wx.write_model(items, tmp_path / "a.dxf")
    text = path.read_bytes().decode("ascii").split("\r\n")
    pairs = list(zip(text[::2], text[1::2], strict=False))
    assert pairs[-1] == ("0", "EOF")
    start = pairs.index(("2", "LAYER"))
    end = pairs.index(("2", "ENTITIES"))
    layers = [v for c, v in pairs[start + 1 : end] if c == "2"]
    assert len(layers) == len(set(layers)) > 10
    assert all(len(name) <= 31 for name in layers)
    assert "ETE_BODY_1" in layers
    assert {v for c, v in pairs[end:] if c == "8"} == set(layers)
    meshes = pairs.count(("70", "64"))
    assert meshes == len(layers) - 4
    # The corners of a mesh are numbered from 1.
    faces = [int(v) for c, v in pairs[end:] if c == "73"]
    assert min(faces) >= 1


def test_a_large_mesh_is_cut_in_parts(tmp_path, monkeypatch, site):
    from watex.exchange import _dxf

    monkeypatch.setattr(_dxf, "_MOST", 300)
    items = {"P1": (site.line, [(E0, N0), (E0 + 380, N0)])}
    text = wx.write_model(items, tmp_path / "a.dxf").read_text()
    lines = text.split("\n")
    pairs = list(zip(lines[::2], lines[1::2], strict=False))
    sizes = [int(v) for c, v in pairs if c == "71"]
    assert max(sizes) <= 300


def test_what_can_not_be_written(site, tmp_path):
    with pytest.raises(ValidationError, match=r"\.omf"):
        wx.write_model(site.block, tmp_path / "a.stl")
    with pytest.raises(ValidationError, match="nothing"):
        wx.write_model({}, tmp_path / "a.omf")
    with pytest.raises(ValidationError, match="with its path"):
        wx.write_model({"P1": site.line}, tmp_path / "a.omf")
    flat = site.collars.drop(columns="elevation")
    with pytest.raises(ValidationError, match="no elevation: D1"):
        wx.write_model({"Holes": flat}, tmp_path / "a.omf")
    with pytest.raises(ValidationError, match="no column northing"):
        wx.write_model({"GPS": flat[["easting"]]}, tmp_path / "a.omf")
    with pytest.raises(ValidationError, match="empty"):
        wx.write_model(
            {"GPS": site.collars.iloc[:0]}, tmp_path / "a.omf"
        )
    assert not list(tmp_path.iterdir())
