import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QToolButton
from sbc.help import SETTINGS
from sbc.inversion import SettingsWindow
from sbc.panels import HelpButton, ImportDialog
from sbc.progress import describe_step, write_time
from sbc.project import SUFFIX, Project
from sbc.topography import TopographyDialog, read_points
from sbc.views import SectionView

import watex as wx
from sbc import app as sbc_app
from sbc import reading
from watex import get_options

VES, ERP, ERT, SSIP, MAP, CROSS, FLAT = reading.EXAMPLES
BOX = Qt.ItemDataRole.CheckStateRole


class Mouse:
    """An event of matplotlib at a place of the axes."""

    def __init__(self, axes, x, y, button=1):
        self.inaxes, self.button = axes, button
        self.xdata, self.ydata = x, y
        self.x, self.y = axes.transData.transform((x, y))


def test_sounding_from_start_to_export(window, tmp_path):
    window.example(VES)
    assert not window.do_equivalent.isEnabled()
    window.invert()
    assert not window.do_invert.isEnabled()
    sbc_app.wait(window)
    assert not window.errors
    model = window.item.model
    assert model.n_layers == 3
    assert "3 layers" in window.layers.text()
    assert window.model_table.rowCount() == 3
    window.find_equivalents()
    assert window.view.equivalents

    path = tmp_path / "layers.csv"
    window.export_to(path)
    table = pd.read_csv(path)
    assert table["resistivity"].tolist() == pytest.approx(
        model.resistivity.tolist()
    )
    assert "thickness_low" in table


def test_excel_says_how_a_result_was_found(window, tmp_path):
    window.example(ERT)
    window.item.error = 0.04
    window.invert()
    sbc_app.wait(window)
    path = tmp_path / "line.xlsx"
    window.export_to(path)
    assert not window.errors
    book = pd.read_excel(path, sheet_name=None)
    how = book["Method"].set_index("what")["value"]
    assert how["Error of the data"] == "4%"
    assert how["Less weight to doubtful data"] == "yes"
    assert how["RMS (%)"] == round(window.item.result.misfit_, 2)
    # The corners under the ends of the line are not in the figure.
    table = book["Results"]
    deep = table[table["depth"] == table["depth"].max()]
    assert table["in_figure"].any()
    assert not deep["in_figure"].all()
    middle = table["x"].median()
    near = table[(table["x"] - middle).abs() < 3]
    assert near.loc[near["depth"].idxmin(), "in_figure"]


def test_drag_a_layer(window):
    window.example(VES)
    window.start_by_hand()
    sbc_app.settle(50)
    view, before = window.view, window.item.model
    axes = view._layer_ax
    side = before.resistivity[1]
    middle = before.depth.mean()
    view._press(Mouse(axes, side, middle))
    view._move(Mouse(axes, side * 1.5, middle))
    view._move(Mouse(axes, side * 2, middle))
    view._release(Mouse(axes, side * 2, middle))
    after = window.item.model
    assert after.resistivity[1] == pytest.approx(2 * side)
    assert after.depth == pytest.approx(before.depth)

    # A boundary can not go through the next one.
    axes = view._layer_ax
    between = (after.resistivity[0] * after.resistivity[1]) ** 0.5
    view._press(Mouse(axes, between, after.depth[0]))
    view._move(Mouse(axes, between, after.depth[1] * 1.1))
    view._release(Mouse(axes, between, after.depth[1] * 1.1))
    deep = window.item.model.depth
    assert after.depth[0] < deep[0] < deep[1]

    # Each movement is one step of Undo.
    window.undo()
    window.undo()
    assert window.item.model is before


def test_edit_the_tables(window):
    window.example(VES)
    window.start_by_hand()
    model = window.model_table
    assert model.setData(model.index(0, 0), "250,5")
    sbc_app.settle(50)
    assert window.item.model.resistivity[0] == 250.5
    assert model.setData(model.index(1, 2), "60")
    sbc_app.settle(50)
    assert window.item.model.depth[1] == pytest.approx(60)
    assert not model.setData(model.index(2, 1), "5")
    assert "without end" in window.errors.pop()
    assert not model.setData(model.index(0, 0), "abc")
    assert "not a number" in window.errors.pop()

    data = window.data_table
    points = len(window.item.used())
    unticked = Qt.CheckState.Unchecked.value
    assert data.setData(data.index(0, 0), unticked, BOX)
    sbc_app.settle(50)
    assert len(window.item.used()) == points - 1
    assert not data.setData(data.index(1, 3), "-4")
    assert "more than zero" in window.errors.pop()


def test_layers_from_the_menu(window):
    window.example(VES)
    window.start_by_hand()
    window.split_layer(1)
    assert window.item.model.n_layers == 4
    assert window._panel.layers.value() == 4
    window.join_layer(0)
    assert window.item.model.n_layers == 3
    window.undo()
    window.undo()
    window.undo()
    assert window.item.model is None
    assert not window.do_split.isEnabled()


def test_section_between_soundings(window):
    window.example(VES)
    window.tree.clearSelection()
    window.make_section()
    assert isinstance(window.view, SectionView)
    assert len(window.view.figure.axes) == 1
    window.invert_all()
    sbc_app.wait(window)
    soundings = window.project.of_kind("sounding")
    assert all(s.model is not None for s in soundings)
    for i, sounding in enumerate(soundings):
        sounding.position = 100.0 * i
    window._refresh_sections()
    assert len(window.view.figure.axes) == 2
    soundings[1].position = 0.0
    window._refresh_sections()
    assert "same position" in window.view.figure.texts[0].get_text()


def test_profile(window):
    window.example(ERP)
    window.open_item(window.project.of_kind("profile")[2])
    window.invert()
    sbc_app.wait(window)
    assert window.item.result.station_ == 360
    assert "360 m" in window._panel.results.text()
    window.item.constraints = "360 waste site"
    window.invert()
    sbc_app.wait(window)
    assert window.item.result.station_ == 320
    window.item.constraints = "the road"
    window.invert()
    sbc_app.wait(window)
    assert "position" in window.errors.pop()


def test_map(window, tmp_path):
    window.example(MAP)
    item = window.item
    assert item.kind == "map" and item.quantity == "resistivity"
    (ax, _) = window.view.figure.axes
    assert "Simulated map" in ax.get_title(loc="left")
    place = Mouse(window.view.figure.axes[0], 460000, 790000)
    assert window.view.describe(place).startswith("Line 0, ")
    window._panel._set("quantity", "chargeability")
    _, scale = window.view.figure.axes
    assert "Chargeability (mV/V)" in scale.get_ylabel()
    window.project.save(tmp_path / "map.sbc")
    again = Project.load(tmp_path / "map.sbc").items[0]
    assert again.quantity == "chargeability"
    assert again.data.equals(item.data)
    item.data.loc[0, "use"] = False
    window.invert()
    profiles = window.project.of_kind("profile")
    assert len(profiles) == 11
    assert profiles[0].name == "Simulated map line -500"
    assert len(profiles[0].data) == 49


def test_line(window):
    window.example(ERT)
    window.item.max_iter = 2
    window.invert()
    sbc_app.wait(window)
    assert not window.errors
    assert window.item.result.n_data_ == len(window.item.survey)
    # What watex notes is for the person to read.
    assert "RMS" in window.messages.toPlainText()
    window._panel._ticks["measured"].setChecked(True)
    assert window.item.views == ["section", "measured", "ip"]
    # Without a measurement, the old section is not right any more.
    data = window.data_table
    unticked = Qt.CheckState.Unchecked.value
    data.setData(data.index(0, 0), unticked, BOX)
    sbc_app.settle(50)
    assert window.item.result is None


def test_space_under_the_distances(window):
    before = get_options()["ruler_gap"]
    window.example(ERT)
    window.example(VES)
    for gap in (20, 0):
        window.looks["ruler_gap"][gap].trigger()
        assert get_options()["ruler_gap"] == gap
        shown = window.looks["ruler_gap"].items()
        checked = [k for k, x in shown if x.isChecked()]
        assert checked == [gap]
    window.set_look("ruler_gap", before)
    assert not window.errors


def test_grid_only_on_the_curve(window):
    window.example(VES)
    window.start_by_hand()
    view = window.view
    assert view._curve_ax.get_xscale() == "log"
    assert view._layer_ax.get_yscale() == "linear"
    usual = view._layers.get_color()
    window.looks["curve_grid"]["paper"].trigger()
    window.looks["axis_color"]["navy"].trigger()

    def line(axis, minor):
        ticks = axis.get_minor_ticks if minor else axis.get_major_ticks
        return ticks()[0].gridline

    try:
        view.figure.canvas.draw()
        assert line(view._curve_ax.xaxis, True).get_visible()
        assert not line(view._layer_ax.xaxis, True).get_visible()
        assert view._layers.get_color() != usual
        assert view._curves[0].get_color() == view._layers.get_color()
        assert view._curve_ax.xaxis.label.get_color() == "navy"
        window.example(ERP)
        window.view.figure.canvas.draw()
        grid = line(window.view.figure.axes[0].yaxis, False)
        assert grid.get_color() == "#cfcfcf"
    finally:
        window.set_look("curve_grid", "dotted")
        window.set_look("axis_color", "#222222")
    assert not window.errors


def test_shape_of_a_sounding(window):
    window.example(VES)
    window.start_by_hand()

    def ratio():
        window.view.figure.canvas.draw()
        return window.view._curve_ax.get_aspect()

    assert ratio() == 1.5
    layers = window.item.model.resistivity.copy()
    try:
        window.looks["curve_shape"]["paper"].trigger()
        assert ratio() == 1
        assert window.view._curve_ax.get_ylim()[0] == 1
        window.looks["curve_shape"]["fill"].trigger()
        assert ratio() == "auto"
        window.view.log_spacing = False
        window.view.refresh()
        assert window.view._curve_ax.get_xlim()[0] == 0
    finally:
        window.set_look("curve_shape", "tall")
    assert (window.item.model.resistivity == layers).all()
    assert not window.errors


def test_logarithmic_profile(window):
    def scale():
        return window.view.figure.axes[0].get_yscale()

    window.example(ERP)
    assert scale() == "linear"
    try:
        # With a result or not, the axis is the same.
        window.looks["profile_scale"]["log"].trigger()
        assert scale() == "log"
        window.invert()
        sbc_app.wait(window)
        assert scale() == "log"
        station = window.item.result.station_
    finally:
        window.set_look("profile_scale", "linear")
    assert scale() == "linear"
    assert window.item.result.station_ == station
    assert not window.errors


def test_smooth_profile(window, tmp_path):
    window.example(ERP)
    profile = window.item
    assert "smooth" not in profile.to_dict()
    window._panel._set("smooth", 1)
    window._panel._set("line_color", "darkgreen")
    window._panel._set("line_style", "dashed")

    def curve():
        lines = window.view.figure.axes[0].lines
        (one,) = [x for x in lines if "Smooth" in x.get_label()]
        return one

    assert curve().get_color() == "darkgreen"
    window.invert()
    sbc_app.wait(window)
    assert curve().get_linestyle() == "--"
    station = profile.result.station_
    window._panel._set("smooth", 5)
    assert curve().get_label() == "Smooth line, 5 stations"
    assert profile.result.station_ == station
    again = type(profile).from_dict(profile.to_dict())
    assert (again.smooth, again.line_color) == (5, "darkgreen")
    assert not window.errors


def test_follow_an_inversion(window):
    window.example(ERT)
    window.item.max_iter = 3
    page = window.progress
    window.invert()
    assert page.head.isVisibleTo(page)
    seen = []
    window.worker.progressed.connect(
        lambda step: seen.append(page.name.text())
    )
    page._tick()
    assert window.bottom.currentWidget() is page
    assert "0:00" in window.place.text()
    sbc_app.wait(window)
    assert "inversion 2/3, misfit" in " ".join(seen)
    text = page.log.toPlainText()
    assert "started" in text
    assert text.count("  inversion ") == 3
    assert "ended after 0:" in text
    assert not page.head.isVisibleTo(page)
    # The curve stays, to look at it after the end.
    (axes,) = page.figure.axes
    assert len(axes.lines[0].get_xdata()) >= 2


def test_lines_of_the_log():
    step = {"stage": "shots", "step": 3, "total": 60, "seconds": 0.1}
    assert describe_step(step) is None
    assert describe_step(step | {"step": 60}) == "  shots 60/60"
    step |= {"misfit": 1.234, "seconds": 61}
    assert describe_step(step) == "  shots 3/60   misfit 1.23   61.0 s"
    assert write_time(65) == "1:05"
    assert write_time(3725) == "1:02:05"


def test_fold_the_panels(window):
    window.resize(1300, 800)
    window.example(ERT)
    sbc_app.settle(50)
    docks = window.tree_dock, window.panel_dock, window.bottom_dock
    before = window.area.width()
    size = window.panel_dock.width()
    fold = window.folds[1]
    assert fold.text() == "Fold the settings"
    fold.trigger()
    sbc_app.settle(50)
    assert window.panel_dock.isHidden()
    assert window.area.width() >= before + 0.9 * size
    assert fold.text() == "Unfold the settings"
    fold.trigger()
    sbc_app.settle(50)
    assert abs(window.panel_dock.width() - size) < 5

    # Only what was open comes back.
    window.folds[0].trigger()
    window.do_whole.trigger()
    assert all(d.isHidden() for d in docks)
    window.do_whole.trigger()
    assert [d.isHidden() for d in docks] == [True, False, False]


def test_stop(window):
    window.example(ERT)
    window.invert()
    window.worker.progressed.connect(lambda step: window.stop())
    sbc_app.wait(window)
    assert window.item.result is None
    assert "Stopped" in window.messages.toPlainText()
    assert window.do_invert.isEnabled()
    assert not window.errors


def test_save_and_open(window, tmp_path):
    window.example(VES)
    window.start_by_hand()
    path = tmp_path / "field.sbc"
    assert window._save_to(path)
    assert not window.windowTitle().startswith("field*")
    window._set_project(Project())
    assert window.item is None
    window.open_path(path)
    assert window.item.model.n_layers == 3
    assert len(window.project) == 4
    window.open_path(tmp_path / "absent.sbc")
    assert window.errors


def test_remove_an_item(window):
    window.example(VES)
    name = window.item.name
    window.remove()
    assert name not in [i.name for i in window.project]
    assert not window.views()


def test_new_sounding_by_hand(window):
    window.new_sounding()
    window.invert()
    sbc_app.wait(window)
    assert "no measurement" in window.errors.pop()
    data = window.data_table
    for row, value in enumerate([90, 70, 50, 45, 50, 60, 75]):
        assert data.setData(data.index(row, 3), str(value))
        sbc_app.settle(10)
    window.invert()
    sbc_app.wait(window)
    assert not window.errors
    assert window.item.model.n_layers == 3


def test_import_dialog(app, tmp_path):
    table = pd.DataFrame({"AB": [2, 4], "x": [90, 80]})
    dialog = ImportDialog(tmp_path / "f.csv", table, "Why?")
    dialog._choices["ab2"].setCurrentText("AB")
    dialog._choices["resistivity"].setCurrentText("x")
    assert dialog.columns() == {"AB": "ab2", "x": "resistivity"}
    dialog.spacing.setCurrentText("AB and MN")
    assert dialog.columns() == {"AB": "ab", "x": "resistivity"}
    dialog.kind.setCurrentIndex(dialog.kind.findData("profile"))
    assert set(dialog._choices) >= {"station", "resistivity"}


def test_table_of_ipi2win(window, tmp_path, monkeypatch):
    path = tmp_path / "village.txt"
    path.write_text(
        "AB/2\tMN\tSP\tV\tI\tK\tRo_a\n"
        "1.5\t1\t0\t56\t1\t6.3\t350\n"
        "10\t1\t0\t0.4\t1\t313\t140\n"
        "20\t10\t0\t1.6\t1\t118\t190\n"
    )
    # The right choices are made before the dialog opens.
    answers = iter([True])
    monkeypatch.setattr(
        ImportDialog, "exec", lambda self: next(answers, False)
    )
    window.open_path(path)
    assert not window.errors
    assert window.item.kind == "sounding"
    assert window.item.data["mn2"].tolist() == [0.5, 0.5, 5]
    assert window.item.data["resistivity"].tolist() == [350, 140, 190]


def words(view):
    """Return the titles and the messages of a figure."""
    found = [t.get_text() for t in view.figure.texts]
    return found + [a.get_title(loc="left") for a in view.figure.axes]


def test_ssip_from_start_to_project(window, tmp_path):
    window.example(SSIP)
    item = window.item
    assert item.method == "SSIP"
    assert "Topography" in words(window.view)
    assert window._panel._phase_error.isEnabled()
    window.item.max_iter = 3
    window.invert()
    sbc_app.wait(window)
    assert not window.errors
    assert "mrad" in window.rms.text()
    found = window.item.result
    assert found.phases_.shape[1] == 4

    # The spectrum under the mouse, and the signal over it.
    view = window.view
    window._panel._ticks["measured"].setChecked(True)
    ground, measured = (
        next(a for a, n in view._shown.items() if n == name)
        for name in ("phase", "measured")
    )
    top = np.interp(230, found.mesh_.x, found.mesh_.elevation)
    _, (text, see) = view.offers(Mouse(ground, 230, top - 30))
    assert text == "Spectrum at 230 m, 30 m deep"
    see()
    assert "Spectrum" in " ".join(words(window.beside.view))
    ((text, see),) = view.offers(Mouse(measured, 200, 40))
    assert text.startswith("Signal")
    see()
    assert len(window.beside.view.figure.axes)

    # The kinds of ground, for ore.
    for name in ("ore", "metal_factor"):
        window._panel._ticks[name].setChecked(True)
        assert name in view._shown.values()

    window._panel._set("frequency", float(found.frequency_[0]))
    assert "0.156 Hz" in " ".join(words(view))
    window.export_to(tmp_path / "s.csv")
    assert "phase_0.1562_Hz" in pd.read_csv(tmp_path / "s.csv")

    # The project keeps the section, and what it needs to be drawn.
    window._save_to(tmp_path / "field.sbc")
    window.load(tmp_path / "field.sbc")
    assert window.item is not item
    again = window.item.result
    np.testing.assert_allclose(again.phases_, found.phases_)
    assert words(window.view) == words(view)
    window.show_signal(0, 60)
    assert len(window.beside.view.figure.axes)


def test_far_electrode(window):
    window.example(SSIP)
    before = window.item.survey.data["resistivity"]
    window._panel._b.setText("-4000")
    window._panel._b.editingFinished.emit()
    sbc_app.settle(50)
    assert window.item.b == -4000
    after = window.item.survey.data["resistivity"]
    assert not np.allclose(before, after, rtol=1e-4)
    # An electrode can not be at the place of another one.
    window._panel._b.setText("100")
    window._panel._b.editingFinished.emit()
    sbc_app.settle(50)
    assert "Nothing was changed" in window.errors.pop()
    assert window.item.b == -4000
    assert window._panel._b.text() == "-4000"


def test_topography(window, tmp_path):
    window.example(ERT)
    item = window.item
    item.max_iter = 2
    dialog = TopographyDialog(item)
    assert dialog.values == {"ground": None, "along_ground": False}
    path = tmp_path / "ground.csv"
    path.write_text("Point,Along,Level\n1,155,130\n2,0,100\n")
    dialog.read(path)
    assert "Choose" in dialog.note.text()
    dialog._chosen["x"].setCurrentText("Along")
    dialog._chosen["elevation"].setCurrentText("Level")
    assert "cover all" in dialog.note.text()
    window.set_ground(**dialog.values)
    assert item.has_hills
    assert "Topography" in words(window.view)
    assert item.survey.electrodes["elevation"].iloc[-1] == 130
    window.invert()
    sbc_app.wait(window)
    assert not window.errors
    assert item.result.mesh_.elevation.max() == 130

    # Another ground makes this section wrong.
    dialog = TopographyDialog(item)
    assert len(dialog.points) == 2
    dialog.slope.setChecked(True)
    window.set_ground(**dialog.values)
    assert item.result is None
    end = item.survey.electrodes["x"].iloc[-1]
    assert end == pytest.approx((155**2 - 30**2) ** 0.5)
    dialog = TopographyDialog(item)
    dialog.clear()
    window.set_ground(**dialog.values)
    assert not item.has_hills
    assert item.survey.electrodes["x"].iloc[-1] == 155


def test_write_the_topography(window):
    window.example(ERT)
    dialog = TopographyDialog(window.item)
    dialog.refused.connect(window.errors.append)
    QApplication.clipboard().setText("x\tz\n0\t10,5\n50\t12\n")
    dialog.paste()
    assert dialog.points["elevation"].tolist() == [10.5, 12]
    assert "taken as flat" in dialog.note.text()
    table = dialog.table
    assert table.setData(table.index(1, 1), "20")
    dialog.add_row()
    assert len(dialog.values["ground"]) == 2
    dialog.view.selectRow(0)
    dialog.delete_rows()
    dialog.accept()
    assert "two points" in window.errors.pop()
    assert not dialog.result()
    QApplication.clipboard().setText("hello")
    dialog.paste()
    assert "two columns" in window.errors.pop()


def test_points_that_are_pasted():
    assert read_points("0,100\n5,101").to_numpy().tolist() == [
        [0, 100],
        [5, 101],
    ]
    assert read_points("0 1,5\n5 2,5")["elevation"].tolist() == [
        1.5,
        2.5,
    ]
    assert read_points("1 2 3") is None
    assert read_points("") is None


def test_section_with_elevations(window):
    window.example(VES)
    for i, one in enumerate(window.project.of_kind("sounding")):
        window.open_item(one)
        window.start_by_hand()
        one.elevation = 200.0 + 10 * i
    window.tree.clearSelection()
    window.make_section()
    layers = window.view.figure.axes[1]
    assert layers.get_ylabel() == "Elevation (m)"
    tops = [p.get_y() + p.get_height() for p in layers.patches]
    assert max(tops) == pytest.approx(230)


def test_every_setting_has_its_help(window):
    seen = set()
    for name in (VES, ERP, MAP, SSIP):
        window.example(name)
        buttons = window.right.findChildren(HelpButton)
        assert buttons
        seen |= {b.topic for b in buttons}
        buttons[0].explain()
    line = window.item
    window.example(CROSS)
    window.open_item(window.project.of_kind("fence")[0])
    buttons = window.right.findChildren(HelpButton)
    seen |= {b.topic for b in buttons}
    window.open_item(line)
    seen |= {
        b.topic
        for dialog in (
            TopographyDialog(window.item),
            SettingsWindow(window.item),
        )
        for b in dialog.findChildren(HelpButton)
    }
    # These are offered after the inversion.
    later = {"frequency", "step", "errors"}
    assert seen == set(SETTINGS) - later - {"west"}


def test_help_is_at_the_right_end(window):
    (button,) = (
        b
        for b in window.findChildren(QToolButton)
        if b.defaultAction() is window.do_help
    )
    # Also in a window that is too narrow for all the buttons.
    for width in (800, 1100, 1500):
        window.resize(width, 700)
        sbc_app.settle(50)
        assert button.isVisible()
        right = button.mapTo(window, button.rect().topRight()).x()
        assert 0 <= window.width() - right < 20


def test_logo_is_left_of_the_menus(window):
    bar = window.menuBar()
    logo = bar.cornerWidget(Qt.Corner.TopLeftCorner)
    first = bar.actionGeometry(bar.actions()[0])
    assert logo.isVisible()
    assert logo.geometry().right() <= first.left()
    logo.click()
    assert "Sombo Boko" in window.help.text.toPlainText()


def test_help_window(window):
    window.show_help()
    assert "First steps" in window.help.text.toPlainText()
    window.example(SSIP)
    window.do_help.trigger()
    assert "relaxation time" in window.help.text.toPlainText()
    window.show_help("about")
    assert "30 days free" in window.help.text.toPlainText()
    assert "Sombo Boko" in window.help.text.toPlainText()
    window.show_help("methods")
    assert "10.1190/geo2016-0109.1" in window.help.text.toPlainText()
    window.help.copy_versions()
    assert "NumPy" in QApplication.clipboard().text()


def test_unexpected_problem(window, monkeypatch, tmp_path):
    told = []
    monkeypatch.setattr(
        "sbc.window.tell_problem", lambda *a: told.append(a)
    )
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    window.protect(tmp_path)
    try:
        raise RuntimeError("bad luck")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    ((_, text, details, log),) = told
    assert text == "RuntimeError: bad luck"
    assert "test_unexpected_problem" in details
    with open(log, encoding="utf-8") as file:
        assert "bad luck" in file.read()


def test_work_comes_back_after_an_accident(
    window, monkeypatch, tmp_path
):
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    window.protect(tmp_path)
    window.example(VES)
    window.start_by_hand()
    window.backup.save()
    copy = window.backup.path
    assert copy.exists()
    # The copy of a window that is open belongs to it.
    assert window.backup.lost() == []
    left = copy.with_name("0-0.sbc")
    shutil.copy(copy, left)
    window._save_to(tmp_path / "field.sbc")
    assert not copy.exists()
    window._set_project(Project())
    window.recover()
    assert len(window.project) == 4
    assert window.item.model.n_layers == 3
    assert window.project.changed
    assert window.project.path is None
    assert not left.exists()
    # A copy that is damaged is kept, and the next one is offered.
    left.write_text("{}")
    window.recover()
    assert "not an SBC project" in window.errors.pop()
    assert left.with_suffix(".damaged").exists()


@pytest.mark.parametrize(
    "name", ["a.dat", "a.srs", "a.wda", "a.csv", "a.xlsx", "a.sbc"]
)
@pytest.mark.parametrize(
    "content", [b"", b"\x00\xff\x07" * 99, b"1,2\n3"]
)
def test_files_that_are_wrong(window, tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    window._ask_columns = lambda p, k, s, error: window.complain(
        str(error)
    )
    window.open_paths([str(path)])
    assert len(window.errors) == 1
    assert len(window.project) == 0


def test_one_bad_file_of_a_group(window, tmp_path):
    good, bad = tmp_path / "good.dat", tmp_path / "bad.dat"
    rows = [f"{x} 5 100" for x in range(5)]
    good.write_text("\n".join(["L", "5", "1", "5", "0", "0", *rows]))
    bad.write_text("L\n5\n1\n5")
    window._ask_columns = lambda p, k, s, error: window.complain(
        str(error)
    )
    window.open_paths([str(good), str(bad)])
    assert [i.name for i in window.project] == ["good"]
    assert "bad.dat" in " ".join(window.errors)


def test_drawing_that_fails(window, caplog):
    window.example(ERT)
    window.item.result = "nonsense"
    window.view.refresh()
    assert "can not be drawn" in words(window.view)[0]
    window.item.result = None
    window.view.refresh()
    assert "measured resistivity" in " ".join(words(window.view))
    caplog.clear()


def test_messages_use_the_names_of_the_window(window):
    window.say("Look at them with plot('ip_misfit').")
    window.say("Increase `max_iter`. `unknown` stays.")
    log = window.messages.toPlainText()
    assert "the section 'Misfit of the polarization'" in log
    assert "Increase 'Iterations'. `unknown` stays." in log


def test_lines_in_3d(window, tmp_path):
    window.example(CROSS)
    fence = window.project.of_kind("fence")[0]
    window.open_item(fence)
    # Nothing is drawn before the inversions.
    assert not window.view.figure.axes or window.view.made is None
    window.invert_all()
    sbc_app.wait(window)
    assert all(s.result for s in window.project.lines_of(fence))
    view = window.view
    view.draw()
    assert list(view.made.lines) == fence.names
    ax = view.figure.axes[0]
    drawing = ax._watex_view
    x, y = np.mean([ax.get_xlim(), ax.get_ylim()], axis=1)
    assert "ohm.m" in " ".join(
        drawing.read(x, v) for v in np.linspace(*ax.get_ylim(), 30)
    )
    # A turn stays when a setting changes.
    drawing.turned, drawing.view = True, (35, -20)
    view._keep_turn()
    fence.shown, fence.depths = "slices", "3; 6,5"
    view.refresh()
    view.draw()
    assert view.figure.axes[0]._watex_view.view == [35, -20]
    fence.shown, fence.turn = "fence", None
    fence.hidden = ["South", "North"]
    fence.apart, fence.spacing = "chosen", 300.0
    fence.frame, fence.hills = "box", False
    view.refresh()
    view.draw()
    scene = view.figure.axes[0]._watex_view.scene
    assert scene.bar and "drawn 300 m apart" in scene.note
    # Lines that cross can not be moved apart.
    fence.hidden = []
    view.refresh()
    view.draw()
    assert "parallel" in view.figure.texts[0].get_text()
    fence.apart, fence.frame, fence.turn = "true", "ruler", [35, -20]
    fence.shown = "site"
    view.refresh()
    view.draw()
    scene = view.figure.axes[0]._watex_view.scene
    assert {"Ground surface", "Volume"} <= {
        p.group for p in scene.panels
    }
    window.save_figure_to(tmp_path / "all.html")
    assert "Four lines in 3D" in (tmp_path / "all.html").read_text(
        encoding="utf-8"
    )
    window.save_figure_to(tmp_path / "all.png")
    # Places from the points of a GPS.
    points = pd.DataFrame(
        {
            "name": ["West 1", "west-2", "East 1", "East 2", "Car"],
            "easting": [500.0, 500, 560, 560, 0],
            "northing": [100.0, 215, 100, 215, 0],
        }
    )
    points.to_csv(tmp_path / "gps.csv", index=False)
    window.set_places(tmp_path / "gps.csv")
    west = fence.data[fence.data["line"] == "West"]
    assert west["easting"].tolist() == [500, 500]
    assert fence.guessed and len(fence.data) == 8
    holes = pd.DataFrame(
        {
            "name": ["B1"],
            "easting": [500],
            "northing": [150],
            "top": [0],
            "bottom": [12],
            "rock": ["Sand"],
        }
    )
    holes.to_csv(tmp_path / "holes.csv", index=False)
    window.set_boreholes(tmp_path / "holes.csv")
    path = tmp_path / f"all{SUFFIX}"
    window.project.save(path)
    again = Project.load(path).of_kind("fence")[0]
    pd.testing.assert_frame_equal(
        again.data, fence.data, check_like=True, check_dtype=False
    )
    pd.testing.assert_frame_equal(
        again.boreholes,
        fence.boreholes,
        check_like=True,
        check_dtype=False,
    )
    assert again.turn == [35, -20]
    # The names follow the lines.
    west = window.project.of_kind("line")[0]
    window.project.rename(west, "Old west")
    assert fence.names[0] == "Old west"
    window.project.remove(west)
    assert len(fence.names) == 3
    assert not window.errors


def test_polarization_in_3d(window, tmp_path):
    plan = wx.make_survey("dipole_dipole", n_electrodes=14, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    ore = mesh.box(x=(25, 40), depth=(3, 9))
    polarized = mesh.fill(4)
    polarized[ore] = 60
    ground = wx.Ground2D(mesh, mesh.fill(300), chargeability=polarized)
    places = []
    for i in range(3):
        name = f"P{i + 1}"
        line = ground.simulate(plan, random_state=i)
        line.to_frame().to_csv(tmp_path / f"{name}.csv")
        for x in (0, 65):
            places.append((name, x, x, 10 * i))
    names = ["line", "x", "easting", "northing"]
    table = pd.DataFrame(places, columns=names)
    table.to_csv(tmp_path / "electrodes.csv", index=False)
    window.open_paths(
        [str(p) for p in sorted(tmp_path.glob("P*.csv"))]
    )
    window.tree.clearSelection()
    window.make_fence()
    window.set_places(tmp_path / "electrodes.csv")
    window.invert()
    sbc_app.wait(window)
    assert not window.errors
    fence = window.item
    assert type(fence.result).__name__ == "IP3D"
    block = fence.result.block_
    inside = block.at(32, 10).set_index("depth")["chargeability"]
    beside = block.at(10, 10).set_index("depth")["chargeability"]
    assert inside[4:8].max() > 3 * beside[4:8].max()
    # A body needs a limit.
    window.find_bodies()
    sbc_app.wait(window)
    assert "at least one limit" in window.errors.pop()
    fence.least_ip, fence.density = 20.0, 2.7
    window.find_bodies()
    sbc_app.wait(window)
    assert not window.errors
    assert fence.shown == "bodies" and fence.bodies.n_bodies_
    page = window.meaning.toPlainText()
    assert "Tonnes of rock" in page and "Azimuth" in page
    window.view.draw()
    assert window.view.figure.axes
    for name in ("holes.csv", "bodies.xlsx"):
        window.export_to(tmp_path / name)
    holes = pd.read_csv(tmp_path / "holes.csv")
    assert 20 < holes.loc[0, "Easting (m)"] < 45
    book = pd.read_excel(tmp_path / "bodies.xlsx", sheet_name=None)
    assert {"Bodies", "Boreholes", "Notes", "Method"} <= set(book)
    # Another limit asks for another search.
    fence.least_ip = 30.0
    window.view.refresh()
    window.view.draw()
    texts = [t.get_text() for t in window.view.figure.texts]
    assert any("limits changed" in t for t in texts)
    path = tmp_path / f"ip{SUFFIX}"
    window.project.save(path)
    again = Project.load(path).of_kind("fence")[0]
    assert "chargeability" in again.result.block_.values
    assert again.least_ip == 30 and again.bodies is None


def test_limits_of_the_kinds_of_ground(window):
    window.example(SSIP)
    line = window.item
    window.invert()
    sbc_app.wait(window)
    assert not window.errors
    line.views = ["ore"]
    line.polarized_over, line.conductive_under = 7.0, 33.0
    window.view.refresh()
    window.view.draw()
    title = window.view.figure.axes[0].get_title(loc="left")
    assert "over 7" in title and "under 33" in title


def test_inversion_in_3d(window, tmp_path):
    window.example(FLAT)
    fence = window.project.of_kind("fence")[0]
    window.open_item(fence)
    assert fence.shown == "block" and fence.result is None
    assert window.do_invert.isEnabled()
    window.invert()
    sbc_app.wait(window)
    assert not window.errors
    block = fence.result.block_
    # The gravel is thicker under the old river than beside it.
    under = block.at(20, 46).set_index("depth")["resistivity"]
    beside = block.at(20, 90).set_index("depth")["resistivity"]
    assert under[8:11].mean() > 1.5 * beside[8:11].mean()
    view = window.view
    view.draw()
    ax = view.figure.axes[0]
    ax.view_init(20, 40)
    view._keep_turn()
    assert fence.block_turn == [20, 40]
    for name in ("block.vtk", "block.csv", "block.xlsx"):
        window.export_to(tmp_path / name)
        assert (tmp_path / name).stat().st_size > 1000
    window.save_figure_to(tmp_path / "block.png")
    path = tmp_path / f"all{SUFFIX}"
    window.project.save(path)
    again = Project.load(path).of_kind("fence")[0]
    pd.testing.assert_frame_equal(
        again.result.block_.to_frame(), block.to_frame()
    )
    assert again.inverted == again.places()
    again.result.block_.plot()
    # Another place asks for another inversion.
    fence.data.loc[0, "easting"] = -3
    view.refresh()
    assert any(
        "places changed" in t.get_text() for t in view.figure.texts
    )
    assert not window.errors
    window.save_figure_to(tmp_path / "block.html")
    assert "sections at their places" in window.errors[-1]


def test_lines_without_a_place(window):
    window.example(CROSS)
    window.tree.clearSelection()
    window.make_fence()
    fence = window.item
    assert fence.guessed and len(fence.names) == 4
    window.data_view.setCurrentIndex(window.data_table.index(0, 0))
    window._add_row()
    assert fence.data["line"].tolist().count("West") == 3
    assert len(fence.used()) == 8


def test_sections_on_one_page(window, tmp_path):
    window.example(CROSS)
    window.tree.clearSelection()
    window.make_stack()
    page, view = window.item, window.view
    view.refresh()
    assert "Invert the lines first" in words(view)[0]
    window.invert_all()
    sbc_app.wait(window)
    page.columns = 2
    view.refresh()

    first = page.names
    assert list(view._places.values()) == first
    tops = {round(ax.get_position().y1, 6) for ax in view._places}
    assert len(tops) == 2

    def legends():
        return sum(len(ax.child_axes) for ax in view._places)

    assert legends() == len(first)
    page.legend = "one"
    view.refresh()
    assert legends() == 1
    # Another order, and one line less.
    panel = window._panel
    assert panel._groups["Sections side by side"].parentWidget()
    panel.lines.setCurrentRow(3)
    panel.move_line(-1)
    panel.move_line(5)
    assert page.order == [first[0], first[1], first[3], first[2]]
    panel.lines.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert page.hidden == [first[0]]
    assert list(view._places.values()) == page.order[1:]
    page.quantity = "phase"
    view.refresh()
    assert "do not have the phase" in words(view)[0]
    page.quantity, page.own_colors, page.columns = "resistivity", 1, 0
    view.refresh()
    assert len(view._places) == 3
    # A double click opens the line.
    view.asked_line.emit(first[1])
    QApplication.processEvents()
    assert window.item.name == first[1]
    window.open_item(page)
    window.save_figure_to(tmp_path / "page.png")
    path = tmp_path / "page.sbc"
    window.project.save(path)
    again = Project.load(path).of_kind("fence")[-1]
    assert again.ordered() == page.ordered()
    assert again.legend == "one"
    assert again.shown == "stack" and not window.errors
