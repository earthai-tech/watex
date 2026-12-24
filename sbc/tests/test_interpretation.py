"""What SBC says about the layers and the lows."""

import numpy as np
import pandas as pd
import pytest
from sbc.interpretation import describe, read_item, sheets
from sbc.project import Project

import watex as wx
from sbc import app as sbc_app
from sbc import reading

VES, ERP, *_ = reading.EXAMPLES


def example(window, name):
    window.example(name)
    window.open_item(window.project.items[-1])
    window.invert()
    sbc_app.wait(window)
    assert not window.errors
    return window.item


def test_sounding_as_in_watex(window):
    item = example(window, VES)
    found = read_item(item)
    ves = wx.VerticalSounding(n_layers=item.n_layers, error=item.error)
    same = ves.fit(item.used()).interpret()
    pd.testing.assert_frame_equal(found.layers, same.layers)
    assert found.notes == same.notes
    page = window.meaning.toPlainText()
    assert found.layers["ground"].iloc[-1] in page
    assert "south-western Nigeria" in page


def test_layers_by_hand_have_no_interval(window):
    item = example(window, VES)
    window.split_layer(1)
    found = read_item(item)
    assert np.isnan(found.rock_interval).all()
    page = describe(found)
    assert "nan" not in page
    assert page == window._meant
    window.undo()
    assert window._meant != page


def test_column_of_the_ground(window, tmp_path):
    item = example(window, VES)
    assert "show_ground" not in item.to_dict()
    assert len(window.view.figure.axes) == 2
    window._panel._set("show_ground", True)
    window.view.figure.canvas.draw()
    layers, ground = window.view.figure.axes[1:]
    assert ground.get_ylim() == layers.get_ylim()
    window.split_layer(1)
    window.view.figure.canvas.draw()
    path = tmp_path / "village.sbc"
    assert window._save_to(path)
    again = Project.load(path).items[-1]
    assert again.show_ground
    assert not window.errors


def test_profile(window, tmp_path):
    item = example(window, ERP)
    found = read_item(item)
    assert found.anomalies["station"].tolist() == [360, 320, 420]
    assert read_item(item) is found
    assert "3 anomalies" in window.meaning.toPlainText()
    assert not window.view.figure.axes[0].texts
    window._panel._set("show_all", True)
    texts = [t.get_text() for t in window.view.figure.axes[0].texts]
    assert texts == ["1", "2", "3"]
    window._panel._set("min_drop", 0.5)
    assert len(window.view.figure.axes[0].texts) == 1
    assert "1 anomaly" in window.meaning.toPlainText()
    assert not window.errors


@pytest.mark.parametrize(
    ("name", "names"),
    [
        (VES, ["Results", "Ground", "Notes", "Method"]),
        (ERP, ["Results", "Anomalies", "Zones", "Notes", "Method"]),
    ],
)
def test_export(window, tmp_path, name, names):
    item = example(window, name)
    path = tmp_path / "out.xlsx"
    window.export_to(path)
    book = pd.read_excel(path, sheet_name=None)
    assert list(book) == names
    assert len(book[names[1]]) == len(sheets(item)[names[1]])


def test_nothing_to_say(window):
    assert "Invert a sounding" in describe(read_item(None))
    window.example(VES)
    assert sheets(window.item) == {}
    assert "Invert a sounding" in window.meaning.toPlainText()
