import pandas as pd
import pytest
from sbc.panels import BasinPanel, RiverPanel
from sbc.project import Project
from sbc.rivers import BUDGET_VIEWS, River, substances_of

from sbc import app as sbc_app
from sbc import reading, rivers
from watex.cli._examples import make_basin, make_contaminants
from watex.datasets import load_mara_samples
from watex.exceptions import WatexError

STATION, SENSOR, BASIN = [*reading.EXAMPLES][-3:]


def calculate(window):
    window.invert()
    sbc_app.wait(window)
    assert not window.errors


def texts(view):
    """Return the texts of a figure, also those of `write`."""
    return [t.get_text() for t in view.figure.texts]


def test_river_from_start_to_excel(window, tmp_path):
    window.example(STATION)
    river = window.item
    assert window.do_invert.text() == "&Calculate"
    assert list(river.views()) == ["data"]
    calculate(window)
    assert river.shown == "flux.years"
    assert " t, " in window.rms.text()
    panel = window._panel
    assert panel.shown.count() == len(river.views()) > 10
    # The true load, without gaps and errors, is 131 000 t.
    assert river.result.flux.total_ == pytest.approx(131e3, rel=0.1)

    path = tmp_path / "river.xlsx"
    window.export_to(path)
    book = pd.read_excel(path, sheet_name=None)
    assert list(book)[0] == "Results"
    assert {"Months", "Series", "Limits", "Method"} <= set(book)
    how = book["Method"].set_index("what")["value"]
    assert how["Missing data"] == river.result.filler.method_
    window.export_to(tmp_path / "river.csv")
    assert len(pd.read_csv(tmp_path / "river.csv")) == 3
    assert not window.errors


@pytest.mark.parametrize("language", ["en", "fr"])
def test_every_figure_is_drawn(window, language):
    window.example(STATION)
    window.item.language = language
    calculate(window)
    for place in range(window._panel.shown.count()):
        window._panel.shown.setCurrentIndex(place)
        assert window.view.figure.axes, window.item.shown
        assert "can not be drawn" not in str(texts(window.view))


def test_a_change_removes_the_result(window):
    window.example(STATION)
    calculate(window)
    river = window.item
    window._panel.shown.setCurrentIndex(3)
    assert river.result is not None
    window._setting_changed("year_start")
    assert river.result is None
    assert river.view() == "data"
    assert window._panel.shown.count() == 1
    assert not window.do_export.isEnabled()

    calculate(window)
    total = river.result.flux.total_
    top = river.data["concentration"].idxmax()
    window._write_value(top, "use", False)
    sbc_app.settle(50)
    assert river.result is None
    assert pd.isna(river.used().loc[top, "concentration"])
    assert river.used().loc[top, "flow"] > 0
    calculate(window)
    assert river.result.flux.total_ != total


def test_turbidity_needs_its_samples(window, tmp_path):
    window.example(SENSOR)
    river = window.item
    river.samples = None
    window.invert()
    sbc_app.wait(window)
    assert "Read the samples" in window.errors.pop()

    path = tmp_path / "samples.csv"
    load_mara_samples().to_csv(path, index=False)
    window.join_file(rivers.join_samples, path)
    calculate(window)
    assert "curve." in river.views()
    # Dutton et al. (2018) give 710 t each day.
    assert river.result.flux.daily_ == pytest.approx(710, rel=0.05)
    river.shown = "curve."
    window.view.refresh()
    assert "can not be drawn" not in str(texts(window.view))


def test_wrong_samples_change_nothing(tmp_path):
    (river,) = rivers.example_sensor()
    before = river.samples
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"flow": [1, 2], "rain": [3, 4]}).to_csv(path)
    with pytest.raises(WatexError):
        rivers.join_samples(river, path)
    assert river.samples is before


def test_contaminants_from_a_file(window, tmp_path):
    window.example(STATION)
    window.item.contaminants = None
    path = tmp_path / "metals.csv"
    make_contaminants().to_csv(path, index=False)
    window.join_file(rivers.join_contaminants, path)
    calculate(window)
    assert "lead" in window.item.result.lab.substances_

    window.open_path(path)
    assert not window.errors
    alone = window.item
    assert not alone.has_series
    assert window.data_table.rowCount() == len(alone.contaminants)
    calculate(window)
    assert "quality.limits" in alone.views()
    assert "flux.years" not in alone.views()


def test_contaminants_of_another_station(tmp_path):
    path = tmp_path / "lead.csv"
    make_basin()["lead.csv"].to_csv(path, index=False)
    (river,) = rivers.example_station()
    river.contaminants = None
    with pytest.raises(WatexError, match="alpine"):
        rivers.join_contaminants(river, path)
    assert river.contaminants is None


def test_basin_calculates_its_rivers(window):
    window.example(BASIN)
    basin = window.item
    assert isinstance(window._panel, BasinPanel)
    calculate(window)
    assert basin.result.status_ == "balanced"
    assert all(r.result for r in window.project.rivers().values())
    assert window.data_table.rowCount() == 4
    for kind in BUDGET_VIEWS:
        basin.shown = kind
        window.view.refresh()
        assert window.view.figure.axes
        assert "can not be drawn" not in str(texts(window.view))

    basin.substance = "lead"
    window._setting_changed("substance")
    assert basin.result is None
    calculate(window)
    assert basin.result.unit_ == "kg"
    # In the simulation, a town adds lead between the stations.
    assert basin.result.status_ == "other inputs"


def test_basin_follows_its_rivers(window):
    window.example(BASIN)
    calculate(window)
    basin, project = window.item, window.project
    alpine = project.rivers()["Alpine"]
    project.rename(alpine, "Isere")
    assert "Isere" in basin.members
    assert basin.result is None
    calculate(window)
    outlet = project.rivers()[basin.outlet]
    project.remove(outlet)
    assert basin.outlet == ""
    window.invert()
    sbc_app.wait(window)
    assert "downstream" in window.errors.pop()


def test_budget_from_the_menu(window):
    window.example(STATION)
    assert not window.do_basin.isEnabled()
    window.example(BASIN)
    station = window.project.of_kind("river")[0]
    window.project.remove(station)
    window.open_item(window.project.rivers()["Alpine"])
    assert isinstance(window._panel, RiverPanel)
    window.do_basin.trigger()
    assert window.item.outlet == "Outlet"
    assert len(window.item.members) == 3
    calculate(window)


def test_all_the_rivers(window):
    window.example(BASIN)
    window.invert_all()
    sbc_app.wait(window)
    assert not window.errors
    assert all(r.result for r in window.project.rivers().values())


def test_project_keeps_rivers(tmp_path):
    project = Project()
    for make in (rivers.example_sensor, rivers.example_basin):
        for item in make():
            project.add(item)
    project.save(tmp_path / "a.sbc")
    back = Project.load(tmp_path / "a.sbc")
    for old, new in zip(project, back, strict=True):
        assert old.to_dict() == new.to_dict()
    names = substances_of([*back.rivers().values()][1:])
    assert names == ["lead"]
    mara = back.rivers()["Mara River"]
    assert mara.data["date"].equals(
        project.rivers()["Mara River"].data["date"]
    )


def test_file_with_several_stations(window, tmp_path):
    parts = make_basin()
    parts.pop("lead.csv")
    table = pd.concat(
        [t.assign(station=n[:-4]) for n, t in parts.items()]
    )
    path = tmp_path / "all.csv"
    table.to_csv(path, index=False)
    window.open_path(path)
    assert not window.errors
    assert set(window.project.rivers()) == {
        *("alpine", "southern", "northern", "outlet"),
    }


def test_other_files_are_not_rivers(tmp_path):
    path = tmp_path / "ves.csv"
    pd.DataFrame(
        {"date": "2024-01-01", "ab2": [1, 2, 4], "rho": [9, 8, 7]}
    ).to_csv(path, index=False)
    (item,) = reading.open_file(path)
    assert item.kind == "sounding"


def test_flow_alone_is_not_read_as_a_contaminant(tmp_path):
    path = tmp_path / "flow.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2024", periods=5),
            "flow": [1.0, 2, 3, 2, 1],
        }
    ).to_csv(path, index=False)
    with pytest.raises(WatexError, match="river"):
        reading.open_file(path)


def test_names_in_french(tmp_path):
    path = tmp_path / "jons.csv"
    path.write_text(
        "Date;Débit (m3/s);MES (mg/L)\n"
        + "".join(
            f"{d:02d}/01/2024;{500 + d};{d},5\n" for d in range(1, 29)
        ),
        encoding="utf-8",
    )
    (river,) = reading.open_file(path)
    assert isinstance(river, River)
    assert river.data["concentration"].iloc[1] == 2.5
