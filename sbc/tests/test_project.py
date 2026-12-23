import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sbc.project import (
    CrossSection,
    LayerModel,
    Project,
    ProjectError,
    Sounding,
)
from sbc.storage import StorageError, pack, unpack

import watex as wx
from sbc import calculations, contents, reading
from watex.exceptions import ValidationError, WatexError


@pytest.fixture
def sounding():
    return reading.EXAMPLES["Four soundings of Boundiali"]()[0]


@pytest.fixture
def layers():
    return LayerModel(
        np.array([100.0, 20.0, 500.0]), np.array([2.0, 10.0])
    )


def test_split_and_delete_layers(layers):
    first = layers.split(0)
    assert first.resistivity.tolist() == [100, 100, 20, 500]
    assert first.depth.tolist() == [1, 2, 12]
    last = layers.split(2)
    assert last.depth[:2].tolist() == [2, 12]
    assert last.resistivity.tolist() == [100, 20, 500, 500]
    # The others stay at the same depth.
    assert layers.without(0).depth.tolist() == [12]
    assert layers.without(1).depth.tolist() == [12]
    assert layers.without(2).depth.tolist() == [2]
    one = layers.without(0).without(0)
    assert one.resistivity.tolist() == [500]
    with pytest.raises(ValueError, match="at least one"):
        one.without(0)


def test_edited_layers_lose_their_intervals(sounding):
    model = calculations.invert_sounding(sounding)
    assert model.table is not None
    assert model.split(0).table is None
    assert model.split(0).covariance is None


@pytest.mark.parametrize("array", ["schlumberger", "wenner"])
def test_misfit_is_the_one_of_watex(sounding, array):
    sounding.array = array
    ves = wx.VerticalSounding(array=array).fit(sounding.used())
    model = calculations.invert_sounding(sounding)
    found = calculations.misfit(sounding, model)
    assert found == pytest.approx(ves.misfit_)
    np.testing.assert_allclose(
        calculations.calculated(sounding, model), ves.predicted_
    )


def test_masked_measurements_do_not_count(sounding):
    clean = calculations.invert_sounding(sounding)
    row = sounding.data.index[5]
    sounding.data.loc[row, "resistivity"] *= 30
    sounding.data.loc[row, "use"] = False
    model = calculations.invert_sounding(sounding)
    assert calculations.misfit(sounding, model) < 5
    np.testing.assert_allclose(
        model.resistivity[1], clean.resistivity[1], rtol=0.1
    )


def test_equivalent_models_explain_the_data(sounding):
    model = calculations.invert_sounding(sounding)
    found = calculations.equivalent_models(sounding, model)
    best = calculations.misfit(sounding, model)
    assert len(found) > 5
    limit = max(1.1 * best, best + 0.5)
    for other in found:
        assert calculations.misfit(sounding, other) <= limit
    by_hand = calculations.start_model(sounding)
    with pytest.raises(ValidationError, match="Invert"):
        calculations.equivalent_models(sounding, by_hand)


def test_places_without_drilling():
    read = calculations.read_places
    assert read(" ") is None
    assert read("120 waste site; 250") == {
        120: "waste site",
        250: "no drilling",
    }
    assert read("12,5 m: road") == {12.5: "road"}
    assert read("300 market") == {300: "market"}
    with pytest.raises(ValidationError, match="position"):
        read("near the road")


def test_undo(sounding, layers):
    sounding.set_model(layers)
    sounding.set_model(layers.split(0))
    assert sounding.n_layers == 4
    sounding.step_back()
    assert sounding.model is layers
    assert sounding.n_layers == 3
    sounding.step_back()
    assert sounding.model is None


def test_save_and_load(tmp_path):
    project = Project()
    for make in reading.EXAMPLES.values():
        for item in make():
            project.add(item)
    first, second = project.of_kind("sounding")[:2]
    first.set_model(calculations.invert_sounding(first))
    first.position = 12.0
    first.data.loc[3, "use"] = False
    first.data.loc[4, "mn2"] = np.nan
    line = project.of_kind("line")[0]
    line.use[10:20] = False
    project.add(CrossSection("S", [first.name, second.name]))
    path = tmp_path / "field.sbc"
    project.save(path)
    assert not project.changed

    back = Project.load(path)
    assert [i.name for i in back] == [i.name for i in project]
    same = back.of_kind("sounding")[0]
    pd.testing.assert_frame_equal(same.data, first.data)
    assert same.position == 12
    assert calculations.misfit(
        same, same.model
    ) == calculations.misfit(first, first.model)
    pd.testing.assert_frame_equal(same.model.table, first.model.table)
    survey = back.of_kind("line")[0].used()
    pd.testing.assert_frame_equal(
        survey.to_frame(), line.used().to_frame(), check_like=True
    )


def test_projects_of_the_first_version(tmp_path):
    line = reading.EXAMPLES["Simulated ERT and IP line"]()[0]
    survey = line.survey

    def old(table):
        table = table.astype(object).where(table.notna(), None)
        return {c: table[c].tolist() for c in table}

    names = ("name", "style", "robust", "error", "flatness", "depth")
    saved = {name: getattr(line, name) for name in names}
    saved |= {
        "kind": "line",
        "method": "IP",
        "max_iter": 10,
        "stations": False,
        "views": None,
        "use": line.use.tolist(),
        "table": old(survey.to_frame()),
        "topography": old(survey.topography),
        "frequency": None,
    }
    path = tmp_path / "old.sbc"
    path.write_text(json.dumps({"format": 1, "items": [saved]}))
    (back,) = Project.load(path)
    assert back.method == "IP"
    pd.testing.assert_frame_equal(
        back.survey.to_frame(), survey.to_frame(), check_like=True
    )


def test_masked_channels_of_the_recordings():
    line = reading.EXAMPLES["Simulated SSIP line on a hill"]()[0]
    assert line.used() is line._ready
    place = line.survey.to_frame()
    line.use = (place["a"] != 40).to_numpy(copy=True)
    line.use[0] = False
    left = line.used()
    assert 40 not in left.summary()["a"].tolist()
    assert left.summary()["channels"].sum() == line.use.sum()
    line.use[:] = False
    with pytest.raises(ValidationError, match="in use"):
        line.used()


def test_files_of_one_line(tmp_path):
    plan = wx.make_survey("wenner", n_electrodes=8)
    ground = wx.SpectralGround2D(
        wx.Mesh2D.from_survey(plan), 100, 0.1, 1.0, 0.5
    )
    line = ground.simulate(plan, [0.1, 1], random_state=0)
    paths = []
    for i, one in enumerate(line.surveys):
        table = one.to_frame()
        rows = [
            f"4 {r.a} 0 {r.b} 0 {r.m} 0 {r.n} 0 {r.resistance} "
            f"{-r.phase}"
            for r in table.itertuples()
        ]
        head = ["L1", "5", "11", "0", "Type of measurement", "1"]
        head += [str(len(rows)), "1", "1", "Phase Angle", "mrad"]
        head.append(f"0,{line.frequency[i]}")
        path = tmp_path / f"L1_F{i}.dat"
        path.write_text("\n".join([*head, *rows, "0", "0"]))
        paths.append(path)
    single, (group,) = reading.sort_files(paths)
    assert not single
    (item,) = reading.open_together(group)
    assert (item.name, item.method) == ("L1", "SIP")
    np.testing.assert_allclose(item.data.phase, line.phase)
    # The same frequency twice: these are different lines.
    second = paths[1].read_text()
    paths[1].write_text(paths[0].read_text())
    assert len(reading.open_together(group)) == 2
    # Two lines in the same folder.
    paths[1].write_text(second)
    more = [p.with_name(p.name.replace("L1", "L2")) for p in paths]
    for old, new in zip(paths, more, strict=True):
        new.write_text(old.read_text())
    found = reading.open_together([*paths, *more])
    assert [i.name for i in found] == ["L1", "L2"]
    assert reading.sort_files(paths[:1]) == (paths[:1], [])

    table = pd.concat(
        [
            s.to_frame().assign(frequency=f)
            for f, s in zip(line.frequency, line.surveys, strict=True)
        ]
    )
    table.to_csv(tmp_path / "sip.csv", index=False)
    (item,) = reading.open_file(tmp_path / "sip.csv")
    assert item.method == "SIP"


def test_storage_refuses_what_it_does_not_know():
    with pytest.raises(StorageError, match="Path"):
        pack(Path("x"))
    with pytest.raises(StorageError, match="not known"):
        unpack({"!": "Popen", "is": {"args": "ls"}})
    with pytest.raises(StorageError, match="type"):
        unpack({"!": "array", "type": "|O", "shape": [1], "is": ""})
    values = [np.inf, None, "a", 1, True]
    assert unpack(json.loads(json.dumps(pack(values)))) == values


def test_wrong_project_files(tmp_path):
    path = tmp_path / "x.sbc"
    path.write_text("AB/2,rho")
    with pytest.raises(ProjectError, match="not an SBC project"):
        Project.load(path)
    path.write_text('{"format": 99, "items": []}')
    with pytest.raises(ProjectError, match="newer SBC"):
        Project.load(path)
    path.write_text('{"format": 1, "items": [{"kind": "sounding"}]}')
    with pytest.raises(ProjectError, match="damaged"):
        Project.load(path)


def test_names_are_unique_and_sections_follow_them(sounding):
    project = Project()
    project.add(sounding)
    other = project.add(Sounding(sounding.name, sounding.data))
    assert other.name == f"{sounding.name} (2)"
    section = project.add(
        CrossSection("S", [sounding.name, other.name])
    )
    project.rename(other, "SE9")
    assert section.members == [sounding.name, "SE9"]
    sounding.position, other.position = 50.0, 10.0
    assert project.members(section) == [other, sounding]
    project.remove(sounding)
    assert section.members == ["SE9"]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("AB/2,MN/2,rho\n1,.4,90\n2,.4,80\n3,.4,85\n", "sounding"),
        ("station;rho\n0;90,5\n10;80\n20;85\n", "profile"),
        ("A,B,M,N,R\n0,5,10,15,1\n5,10,15,20,1.2\n", "line"),
    ],
)
def test_files_are_recognized(tmp_path, text, kind):
    path = tmp_path / "field.csv"
    path.write_text(text)
    if kind == "line":
        text = text.replace("R\n", "resistance\n")
        path.write_text(text)
    (item,) = reading.open_file(path)
    assert item.kind == kind
    assert item.name == "field"


def test_file_that_is_not_clear(tmp_path):
    path = tmp_path / "field.csv"
    path.write_text("AB,rho\n2,90\n4,80\n6,85\n")
    with pytest.raises(WatexError, match="did not recognize"):
        reading.open_file(path)
    (item,) = reading.open_file(
        path, "sounding", columns={"AB": "ab2"}
    )
    assert item.data["ab2"].tolist() == [2, 4, 6]
    (item,) = reading.open_file(path, "sounding", columns={"AB": "ab"})
    assert item.data["ab2"].tolist() == [1, 2, 3]


def test_files_of_the_study_of_the_documentation():
    folder = Path(__file__).parents[2] / "docs/source/app/data"
    if not folder.exists():
        pytest.skip("The documentation is not here.")
    (profile,) = reading.open_file(folder / "village_profile.csv")
    assert calculations.study_profile(profile).station_ == 70
    profile.constraints = "70 clay"
    assert calculations.study_profile(profile).station_ == 160
    (line,) = reading.open_file(folder / "village_line.csv")
    points = reading.read_ground(folder / "village_topography.csv")
    line.change(ground=points)
    assert line.method == "IP" and line.has_hills
    (sounding,) = reading.open_file(folder / "village_sounding.csv")
    assert sounding.kind == "sounding"


def test_sounding_in_a_dat_file(tmp_path):
    # IPI2Win and IX1D use the same ending as Res2dinv.
    path = tmp_path / "s1.dat"
    path.write_text(
        "AB/2,MN/2,Rho\n1.5,0.5,350\n10,0.5,140\n20,5,190\n"
    )
    (sounding,) = reading.open_file(path)
    assert sounding.kind == "sounding" and len(sounding.data) == 3
    path.write_text("Line 1\n5\n3\n20\n")
    with pytest.raises(WatexError, match="Res2dinv|announces"):
        reading.open_file(path)


def test_file_of_several_profiles(tmp_path):
    path = tmp_path / "field.csv"
    path.write_text(
        "Village;Profil;Station;Rho\n"
        "A;L1;0;90\nA;L1;10;80\nB;L1;0;70\nB;L1;10;60\n"
    )
    found = reading.open_file(path)
    assert [p.name for p in found] == ["A L1", "B L1"]
    assert found[1].data["resistivity"].tolist() == [70, 60]


def test_file_of_a_map(tmp_path):
    path = tmp_path / "field.csv"
    rows = [
        f"{line},{x},{1000 + line},{5 + x / 100}"
        for line in (0, 100, 200)
        for x in (0, 20, 40)
    ]
    path.write_text(
        "\n".join(["Profils,Stations,ResCalc,Chg", *rows, rows[0]])
        + "\n0,0,1500,5\n"
    )
    (item,) = reading.open_file(path)
    assert item.kind == "map" and len(item.data) == 9
    assert "different readings" in item.notes[0]
    assert item.quantities == ["resistivity", "chargeability"]


def test_file_of_boreholes(tmp_path):
    path = tmp_path / "field.csv"
    path.write_text(
        "Village;X;Y;Q (m3/h);AE (m)\n"
        "A;003° 22' 58'';07° 14' 01'';5;66 - 75\n"
        "B;003° 12' 10'';06° 53' 20'';;\n"
        "C;003° 13' 10'';06° 51' 20'';0,4;58\n",
        encoding="utf-8",
    )
    (item,) = reading.open_file(path)
    assert item.kind == "map" and item.quantity == "flow"
    assert "east or west" in item.notes[0]
    assert len(item.used()) == 2
    item.west = True
    assert item.used()["longitude"].max() < 0
    project = Project()
    project.add(item)
    project.save(tmp_path / "p.sbc")
    (again,) = Project.load(tmp_path / "p.sbc").items
    assert again.used()["site"].tolist() == ["A", "C"]


def test_files_of_a_syscal(tmp_path):
    rows = "\tEl-array\txA(m)\txB(m)\txM(m)\txN(m)\tRho (Ohm.m)"
    rows += "\tDev.\tyA (m)\tyB (m)\tyM (m)\tyN (m)\tVMN (mV)"
    rows += "\tIAB (mA)\n"
    paths = []
    for y in (0, 50, 100):
        path = tmp_path / f"L{y}.txt"
        path.write_text(
            rows
            + "".join(
                f"\tGrad\t-200\t200\t{x}\t{x + 10}\t{900 + x}\t0.1"
                f"\t0\t0\t{y}\t{y}\t5\t100\n"
                for x in (0, 10, 20)
            )
        )
        paths.append(path)
    single, groups = reading.sort_files(paths)
    assert not single and groups == [paths]
    (item,) = reading.open_together(paths)
    assert item.kind == "map" and len(item.data) == 9
    (item,) = reading.open_file(paths[0])
    assert item.kind == "profile"
    # Two lines are not a map.
    assert reading.sort_files(paths[:2]) == (paths[:2], [])


def test_files_of_geosoft(tmp_path):
    table = pd.DataFrame(
        {
            "line": np.repeat([0.0, 50.0, 100.0], 4),
            "station": np.tile([0.0, 10.0, 20.0, 30.0], 3),
            "resistivity": np.linspace(100, 400, 12),
        }
    )
    table["easting"] = 5000 + table["station"]
    table["northing"] = 9000 + table["line"]
    path = tmp_path / "map.xyz"
    wx.export_map(table, path)
    (item,) = reading.open_file(path)
    assert item.kind == "map" and len(item.data) == 12
    for name in ("m.grd", "m.asc", "m.shp", "m.xyz"):
        contents.export_map(item, tmp_path / name)
    assert wx.read_grid(tmp_path / "m.grd").values.shape[0] > 3
    assert len(wx.read_shapes(tmp_path / "m.shp")) == 12
    # A drawing is not data, but it says where they are.
    drawing = tmp_path / "all.map"
    drawing.write_bytes(b"\0\0.\\lines.gdb\0\0\0grid.grd(GRD)\0")
    with pytest.raises(WatexError, match="Open what it shows: lines"):
        reading.open_file(drawing)
    with pytest.raises(WatexError, match="is a grid"):
        reading.open_file(tmp_path / "m.grd")


def test_wenner_sounding_is_recognized(tmp_path):
    a = np.array([0.5, 1, 2, 4, 8, 16])
    for name, mn2 in (("wenner", a / 2), ("schlumberger", 0.2)):
        table = pd.DataFrame({"ab2": 1.5 * a, "mn2": mn2})
        table["resistivity"] = np.linspace(50, 90, 6)
        path = tmp_path / f"{name}.csv"
        table.to_csv(path, index=False)
        (item,) = reading.open_file(path)
        assert item.array == name
