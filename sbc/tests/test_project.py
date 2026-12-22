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

import watex as wx
from sbc import calculations, reading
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
