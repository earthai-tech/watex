"""The finer settings of a line, its look and its errors."""

import numpy as np
import pandas as pd
import pytest
from sbc.inversion import ErrorsWindow, SettingsWindow
from sbc.project import Project

import watex as wx
from sbc import app as sbc_app
from sbc import reading

ERT = list(reading.EXAMPLES)[2]


class Place:
    """An event of matplotlib at a place of the axes."""

    def __init__(self, axes, x, y):
        self.inaxes, self.xdata, self.ydata = axes, x, y


@pytest.fixture
def line(window):
    window.example(ERT)
    window.item.speed = "fast"
    return window.item


def invert(window):
    window.invert()
    sbc_app.wait(window)
    assert not window.errors


def test_madf(window, line, tmp_path):
    window.item.views = ["madf"]
    assert not line.shows_madf
    invert(window)
    panel = window._panel
    assert panel._place.currentData() == "alone"

    def place(name):
        panel._place.setCurrentIndex(panel._place.findData(name))
        panel._place.activated.emit(panel._place.currentIndex())
        window.view.figure.clear()
        window.view.draw()
        return [
            ax.get_title(loc="left").split(": ")[1].split(",")[0]
            for ax in window.view.figure.axes
            if ax.get_title(loc="left")
        ]

    assert place("no") == ["Resistivity", "Chargeability"]
    assert "unusual" not in window.meaning.toPlainText()
    assert place("under") == ["Resistivity", "MADF"]
    assert place("alone") == ["MADF"]
    assert panel._ticks["madf"].isChecked()
    panel._ticks["coverage"].setChecked(True)
    assert panel._place.currentData() == "others"

    # The clay and the fracture, and the calculation is kept.
    found = line.find_unusual()
    assert found.n_zones_ == 2 and line.find_unusual() is found
    assert "2 unusual zones" in window.meaning.toPlainText()
    panel._set("madf_target", "high")
    assert line.find_unusual() is not found
    panel._set("madf_target", "low")
    panel._set("madf_over", 0.9)
    assert line.find_unusual().threshold_ == 0.9
    panel._set("madf_over", None)
    window.export_to(tmp_path / "line.xlsx")
    book = pd.read_excel(tmp_path / "line.xlsx", sheet_name=None)
    assert len(book["Unusual zones"]) == 2
    assert "MADF: look for" in set(book["Method"]["what"])

    window.project.save(tmp_path / "line.sbc")
    (back,) = Project.load(tmp_path / "line.sbc").items
    assert back.madf_target == "low" and back.shows_madf
    pd.testing.assert_frame_equal(
        back.find_unusual().zones_, line.find_unusual().zones_
    )


def test_madf_of_a_ground_without_change(window, line):
    invert(window)
    line.result.section_["resistivity"] = 100.0
    window._panel._set("views", ["madf"])
    text = window.view.figure.texts[0].get_text()
    assert "All the points have the same resistivity" in text
    assert "unusual" not in window.meaning.toPlainText()


def test_speeds(window, line):
    panel = window._panel
    assert line.speed == "fast"
    panel.show_settings()
    box = panel._speeds
    assert box.currentData() == "fast"
    box.setCurrentIndex(box.findData("fine"))
    assert line.settings.block_width == 0.25
    assert "changed" not in panel._more.text()
    line.settings = line.settings.change(block_width=0.7, smoothing=2)
    assert line.speed == "chosen"
    panel.show_settings()
    assert box.currentText() == "Chosen by you"
    assert "changed" in panel._more.text()
    box.setCurrentIndex(box.findData("usual"))
    assert line.settings == wx.SectionSettings(smoothing=2)


def test_window_of_the_settings(window, line, tmp_path):
    asked = window.edit_settings()
    boxes = asked.boxes
    assert boxes["block_width"].text() == "1"
    assert "blocks for" in asked.note.text()
    boxes["rows"].setText("1 2,5 6 12")
    boxes["bounds"].setText("10; 3000")
    boxes["smoothing"].setText("1.5")
    asked.add_zone(
        wx.KnownZone(50, x=(20, 30), depth=(1, 4), polarization=30)
    )
    asked.zones.add((9, 1, 2, 3, 4, 10, "", True))
    boxes["ip_bounds"].setText("0 100")
    asked.ip_style.setCurrentIndex(2)
    asked.borders.add((1, 40, 0))
    asked.borders.add((1, 45, 10))
    asked.show_blocks()
    assert asked._good.isEnabled(), asked.note.text()
    asked.save(tmp_path / "all.json")
    asked.accept()
    chosen = line.settings
    assert chosen.rows == (1, 2.5, 6, 12)
    assert chosen.bounds == (10, 3000)
    assert chosen.zones[0].resistivity == 50
    assert chosen.zones[0].polarization == 30
    assert chosen.zones[1].polarization is None
    assert chosen.ip_bounds == (0, 100)
    assert chosen.ip_style == "blocky"
    assert chosen.borders == (((40, 0), (45, 10)),)
    assert wx.SectionSettings.read(tmp_path / "all.json") == chosen

    again = SettingsWindow(line)
    assert again.read() == chosen
    again.fill(wx.SectionSettings())
    assert again.read() == wx.SectionSettings()
    again.load(tmp_path / "all.json")
    assert again.settings == chosen
    assert not window.errors


@pytest.mark.parametrize(
    ("name", "text", "said"),
    [
        ("smoothing", "much", "Smoothing: 'much' is not a number"),
        ("bounds", "100 5", "Limits of the resistivity"),
        ("rows", "5 2", "Depths of the rows"),
        ("cells", "2.5", "Cells between electrodes"),
    ],
)
def test_wrong_settings(window, line, name, text, said):
    asked = window.edit_settings()
    asked.boxes[name].setText(text)
    asked.accept()
    assert asked.isVisible()
    assert said in asked.note.text()
    assert not asked._good.isEnabled()
    asked.fill(wx.SectionSettings())
    assert asked._good.isEnabled()
    asked.reject()


def test_wrong_tables_and_files(window, line, tmp_path):
    asked = window.edit_settings()
    asked.zones.add((100, 10, "", 1, 2, 10, "", False))
    asked.show_blocks()
    assert "Row 1 of the table is not complete" in asked.note.text()
    asked.zones.selectRow(0)
    asked.zones.drop()
    asked.show_blocks()
    assert asked._good.isEnabled()
    wrong = tmp_path / "wrong.json"
    for content in ("nothing", '{"zones": [{"color": 1}]}'):
        wrong.write_text(content)
        asked.load(wrong)
    assert len(window.errors) == 2
    asked.reject()


def test_settings_for_all_the_lines(window, line):
    window.example(ERT)
    other = window.item
    zone = wx.KnownZone(50, x=(20, 30), depth=(1, 4))
    other.settings = other.settings.change(zones=[zone])
    window.open_item(line)
    asked = window.edit_settings()
    assert not asked.everywhere.isHidden()
    asked.boxes["smoothing"].setText("2")
    asked.everywhere.setChecked(True)
    asked.accept()
    assert other.settings.smoothing == line.settings.smoothing == 2
    assert other.settings.zones == (zone,)
    assert not line.settings.zones


def test_inversion_with_what_is_known(window, line, tmp_path):
    line.settings = line.settings.change(
        zones=[wx.KnownZone(77, x=(40, 50), depth=(2, 6), error=0.02)],
        borders=[[(60, 0), (60, 9)]],
        bounds=(5, 9000),
    )
    invert(window)
    table = line.result.section_
    inside = table[
        table["x"].between(40, 50) & table["depth"].between(2, 6)
    ]
    assert inside["resistivity"].median() == pytest.approx(77, rel=0.1)

    book = tmp_path / "line.xlsx"
    window.export_to(book)
    how = pd.read_excel(book, sheet_name="Method").set_index("what")
    how = how["value"]
    assert how["Known zones"] == "77 ohm.m, 40 to 50 m, 2 to 6 m deep"
    assert how["Borders"] == "(60, 0) (60, 9)"
    assert how["Limits of the resistivity"] == "5 9000"

    window.export_to(tmp_path / "line.dat")
    points = pd.read_csv(tmp_path / "line.dat", sep=" ")
    assert list(points)[:4] == [
        *("x", "z", "resistivity", "conductivity"),
    ]
    assert points["z"].max() < 0
    assert not window.errors


def test_look_of_the_sections(window, line, tmp_path):
    invert(window)
    panel = window._panel
    n = line.result.n_iter_
    for name, value in (
        ("fill", "blocks"),
        ("dots", True),
        ("whole", True),
        ("veil", True),
        ("top_only", True),
        ("small_ticks", True),
        ("step", 1),
    ):
        panel._set(name, value)
    titles = [
        ax.get_title(loc="left") for ax in window.view.figure.axes
    ]
    assert any("after iteration 1" in title for title in titles)
    # The look belongs to the line, not to all of watex.
    assert wx.get_options()["section_fill"] == "contours"

    path = tmp_path / "one.sbc"
    window._save_to(path)
    again = Project.load(path).items[0]
    assert (again.fill, again.dots, again.step) == ("blocks", True, 1)
    assert again.top_only and again.small_ticks
    assert again.settings == line.settings
    assert again.result.settings_ == line.settings
    assert len(again.result.steps_) == n
    np.testing.assert_allclose(
        again.result.blocks_.x, line.result.blocks_.x
    )
    again.result.plot_blocks()
    invert(window)
    assert line.step is None


def test_errors_of_the_measurements(window, line):
    assert not window.do_errors.isEnabled()
    # A bad contact.
    row = 40
    good = line.survey.to_frame()["resistivity"]
    for bad, factor in ((row, 1.9), (41, 0.5), (112, 1.7)):
        window._write_line(bad, "resistivity", factor * good[bad])
    window._data_changed()
    invert(window)
    assert window.do_errors.isEnabled()
    window.show_errors()
    checked = window.beside
    # The clay makes some neighbors too low together: they stay.
    assert checked.far().tolist() == [40, 41, 112]
    checked.alone.setChecked(False)
    assert len(checked.far()) > 3
    checked.alone.setChecked(True)
    checked.limit.setText("no")
    assert not checked.reject_rows.isEnabled()
    checked.limit.setText("50")
    checked.reject_rows.click()
    assert not line.use[row]
    assert line.result is None
    window.undo()
    assert line.use[row]
    assert not window.errors


def test_figures_of_the_calculation(window, line):
    invert(window)
    window.show_rms()
    assert window.beside.view.figure.axes
    limits = ErrorsWindow(line)
    assert limits.usual_limit() >= 10


def test_known_zone_from_the_section(window, line):
    invert(window)
    view = window.view
    axes = next(ax for ax, n in view._shown.items() if n == "section")
    offers = view.offers(Place(axes, 60.0, -5.0))
    assert offers[0][0].startswith("The ground is known at 60 m")
    offers[0][1]()
    asked = window.finer
    zone = asked.settings.zones[0]
    assert zone.x[0] < 60 < zone.x[1]
    assert zone.depth[0] <= 5 <= zone.depth[1]
    asked.reject()


def test_project_of_an_older_version(line, window):
    invert(window)
    saved = line.to_dict()
    names = "settings fill dots whole veil step top_only small_ticks"
    for name in names.split():
        del saved[name]
    old = saved["result"]["is"]
    for name in (
        *("settings", "settings_", "steps_", "history_"),
        "differences_",
    ):
        del old[name]
    # The blocks of an older version were always the usual ones.
    again = type(line).from_dict(saved)
    assert again.settings == wx.SectionSettings()
    assert again.result is not None
    window.add([again])
    assert not window.do_errors.isEnabled()
    assert not window.errors


def test_rock_found_in_boreholes(window):
    window.example(ERT)
    asked = window.edit_settings()
    rock = asked.ask_rock()
    rock.places.setRowCount(0)
    rock.places.add((100, "", ""))
    rock.accept()
    assert "not complete" in rock.note.text()
    rock.places.setRowCount(0)
    rock.places.add((9999, 12, ""))
    rock.accept()
    assert "along the line" in rock.note.text()
    rock.places.setRowCount(0)
    rock.places.add((60, 12, ""))
    rock.places.add((100, 14, 900))
    rock.reach.setText("far")
    rock.accept()
    assert "not a distance" in rock.note.text()
    rock.reach.setText("30")
    rock.accept()
    # Both are written in the tables, where they can change.
    known = asked.read()
    assert [z.resistivity for z in known.zones] == [900]
    assert known.borders == (
        ((30, 12), (60, 12), (100, 14), (130, 14)),
    )
    assert known.boreholes == ((60, 12), (100, 14))
    # A borehole goes with its point.
    asked.borders.item(1, 2).setText("11")
    assert asked.read().boreholes == ((100, 14),)
    asked.borders.item(1, 2).setText("12")
    asked.accept()
    assert window.item.settings.borders == known.borders
    window.item.views = ["section"]
    window.invert()
    sbc_app.wait(window)

    def drawn():
        lines = window.view.figure.axes[0].lines
        return sum(line.get_gid() == "borehole" for line in lines)

    assert drawn() == 4
    window.item.drilled = False
    window.view.refresh()
    assert drawn() == 0
