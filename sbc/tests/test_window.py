import pandas as pd
import pytest
from PySide6.QtCore import Qt
from sbc.panels import ImportDialog
from sbc.project import Project
from sbc.views import SectionView

from sbc import app as sbc_app
from sbc import reading

VES, ERP, ERT = reading.EXAMPLES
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
    dialog.full.setChecked(True)
    assert dialog.columns() == {"AB": "ab", "x": "resistivity"}
    dialog.kind.setCurrentIndex(dialog.kind.findData("profile"))
    assert set(dialog._choices) >= {"station", "resistivity"}
