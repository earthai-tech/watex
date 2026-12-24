"""The window that corrects the data, and its undo."""

import json

import numpy as np
import pytest
from sbc.forms import OptionForm, WrongValueError
from sbc.project import Project, ProjectError
from test_window import ERP, ERT, SSIP, VES, Mouse

import watex as wx
from sbc import app as sbc_app
from watex.processing._work import STEPS, Option
from watex.statistics._registry import VIEWS


def open_window(window, name, tab="processing"):
    window.example(name)
    window.process(tab)
    window.processing.refused.connect(window.errors.append)
    return window.processing


def test_steps_of_a_line(window):
    page = open_window(window, ERT)
    item = window.item
    count = len(item.use)
    page.steps.choose("geometry")
    page.form.fill({"most": 2000})
    page.preview()
    # The preview changes nothing.
    assert item.use.all() and page.effect.text()
    assert not page.view.after.use.all()
    page.do_apply.click()
    lost = count - item.use.sum()
    assert lost > 0 and page.history.rowCount() == 1
    assert len(item.used()) == count - lost
    assert window.points.text() == f"{count - lost} measurements"
    page.do_undo.click()
    assert item.use.all() and page.do_redo.isEnabled()
    page.do_redo.click()
    assert item.use.sum() == count - lost
    page.accept()
    window.undo()
    assert item.use.all()
    window.redo()
    assert item.use.sum() == count - lost
    assert not window.errors


def test_choose_points_with_the_mouse(window):
    page = open_window(window, ERT)
    item, view = window.item, page.view
    reject, restore = page.by_hand.buttons()
    axes = view._axes[1]
    x, y = view.places()[0]
    view._press(Mouse(axes, x, y))
    view._release(Mouse(axes, x, y))
    assert item.use.all()
    reject.setChecked(True)
    view._press(Mouse(axes, x, y))
    view._release(Mouse(axes, x, y))
    assert item.use.sum() == len(item.use) - 1 and not item.use[0]
    axes = view._axes[1]
    ends = (0, 0), (61, -30)
    view._press(Mouse(axes, *ends[0]))
    view._move(Mouse(axes, 30, -10))
    view._release(Mouse(axes, *ends[1]))
    left = view.places()[:, 0] < 61
    np.testing.assert_array_equal(~item.use, left)
    restore.setChecked(True)
    assert not reject.isChecked()
    axes = view._axes[1]
    view._press(Mouse(axes, *ends[0]))
    view._release(Mouse(axes, *ends[1]))
    assert item.use.all()
    assert page.history.rowCount() == 3


def test_wrong_options_are_explained(window):
    page = open_window(window, VES)
    page.steps.choose("limits")
    assert "at least one limit" in page.effect.text()
    page.do_apply.click()
    assert "at least one limit" in window.errors[-1]
    assert not page.item.steps
    page.form.boxes["high"].setText("ten")
    page.preview()
    assert "'ten' is not a number" in page.effect.text()
    page.form.boxes["high"].setText("50,5")
    page.preview()
    assert "Would do" in page.effect.text()
    # The values that a sounding does not have are not offered.
    assert page.form.boxes["column"].count() == 1


def test_same_steps_on_the_others(window, tmp_path):
    page = open_window(window, VES)
    soundings = window.project.of_kind("sounding")
    page.steps.choose("limits")
    page.form.fill({"high": 60})
    page.do_apply.click()
    page.by_hand.buttons()[0].setChecked(True)
    page.pick(np.array([9]))
    assert page.item.steps[-1] == ("reject", {"rows": [9]})
    page.do_all.click()
    for sounding in soundings:
        assert sounding.used()["resistivity"].max() <= 60
    path = tmp_path / "steps.json"
    page.save_steps(str(path))
    assert json.loads(path.read_text())[0]["step"] == "limits"
    page.do_reset.click()
    assert soundings[0].data["use"].all()
    page.load_steps(str(path))
    assert not soundings[0].data["use"].all()
    path.write_text("[1, 2]")
    page.load_steps(str(path))
    assert "does not hold steps" in window.errors[-1]


def test_table_edits_can_be_undone(window):
    window.example(VES)
    item = window.item
    window.start_by_hand()
    layers = item.model
    first = item.data["resistivity"][2]
    window._write_value(2, "resistivity", 33.0)
    window._write_value(0, "use", False)
    window.data_view.selectRow(4)
    window._use_rows(False)
    assert item.data["use"].sum() == len(item.data) - 2
    assert item.model is layers
    window.split_layer(0)
    window.undo()
    assert item.model is layers
    assert item.data["resistivity"][2] == 33
    for _ in range(3):
        window.undo()
    assert item.data["use"].all()
    assert item.data["resistivity"][2] == first
    window.undo()
    assert item.model is None and not window.do_undo.isEnabled()


def test_a_row_that_is_not_complete(window):
    window.example(ERP)
    item = window.item
    count = len(item.data)
    window._write_value(0, "use", False)
    window._add_row()
    assert not item.steps and not window.do_process.isEnabled()
    window._write_value(count, "station", 500.0)
    window._write_value(count, "resistivity", 90.0)
    sbc_app.settle(20)
    assert window.do_process.isEnabled()
    window._write_value(count, "resistivity", 91.0)
    window.data_view.selectRow(count)
    window._remove_rows()
    assert len(item.data) == count
    window.undo()
    assert item.data["resistivity"][count] == 91


@pytest.mark.parametrize("name", [VES, ERP, ERT, SSIP])
def test_steps_are_in_the_project(window, tmp_path, name):
    window.example(name)
    item = window.item
    item.process("reject", rows=[1, 2])
    if name != SSIP:
        item.process("write", rows=[0], value=55.0)
    path = tmp_path / "work.sbc"
    window.project.save(path)
    again = Project.load(path).items[0]
    assert again.steps == item.steps
    count = again.work.n_data_
    assert again.work.n_rejected_ == 2
    again.reset_steps()
    assert again.work.n_data_ == count + 2
    newer = json.loads(path.read_text()) | {"format": 99}
    path.write_text(json.dumps(newer))
    with pytest.raises(ProjectError, match="newer"):
        Project.load(path)


def test_the_far_electrode_after_a_step(window):
    window.example(SSIP)
    item = window.item
    item.process("reject", rows=[3])
    item.change(b=-900.0)
    assert not item.use[3] and item.use.sum() == len(item.use) - 1
    assert item.data.shots[0].b == -900 or item.b == -900
    item.undo_step()
    item.change(b=None)
    assert np.isinf(item.data.shots[0].b)


def test_every_step_and_figure_opens(window):
    """New ones come from watex: their options must have a box."""
    for name in (VES, ERP, ERT, SSIP):
        page = open_window(window, name)
        work = page.item.work.work_
        for step in STEPS.values():
            if step.fits(work) and not step.hidden:
                page.steps.choose(step.name)
                assert page.steps.current() is step
                step.check(page.form.values())
        page.open_tab("statistics")
        for view in VIEWS.values():
            if view.fits(work, page.item.work.first_):
                page.figures.choose(view.name)
                assert page.figures.current() is view
                shown = page.shown.currentIndex()
                assert shown == (view.makes == "table"), (
                    page.problem.text()
                )
        page.accept()


def test_statistics_before_and_after(window, tmp_path):
    page = open_window(window, ERT, "statistics")
    assert page.stat_view.figure.axes
    page.item.process("limits", high=300)
    page.figures.choose("summary")
    after = page.table["count"].max()
    assert "of 100" in page.score.text()
    page.figures.choose("before_after")
    assert len(page.stat_view.figure.axes) == 2
    page.figures.choose("summary")
    page.which.setCurrentIndex(1)
    assert page.table["count"].max() > after
    path = tmp_path / "summary.csv"
    page.save_table(str(path))
    assert "resistivity" in path.read_text()


def test_boxes_for_all_the_options(app):
    form = OptionForm(
        [
            Option("n", "Number", 3, "whole", low=1),
            Option("x", "Value", None, empty="auto"),
            Option("t", "List", "10, 45", "text"),
            Option("y", "Yes", True, "yes"),
        ]
    )
    good = {"n": 3, "x": None, "t": "10, 45", "y": True}
    assert form.values() == good
    form.fill({"n": 5, "x": 1.5, "y": False})
    assert form.values() == good | {"n": 5, "x": 1.5, "y": False}
    form.boxes["n"].setText("2.5")
    with pytest.raises(WrongValueError, match="whole number"):
        form.values()


def test_decay_curves_of_a_file(window, tmp_path):
    """They are read, cleaned, and stay in the project."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=16)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = wx.Ground2D(
        mesh, mesh.fill(300), chargeability=mesh.fill(9)
    )
    table = ground.simulate(plan, random_state=0).to_frame()
    ends = range(60, 460, 40)
    for end in ends:
        decay = table["chargeability"] * (end / 200) ** -0.4
        table[f"decay_{end - 40}_{end}"] = decay
    table.loc[7, "decay_140_180"] = -90
    table.to_csv(tmp_path / "ip.csv", index=False)
    window.open_path(str(tmp_path / "ip.csv"), "line")
    assert not window.errors
    window.process("processing")
    page, item = window.processing, window.item
    for name, options in (
        ("decay_shape", {}),
        ("decay_window", {"start": 100}),
    ):
        page.steps.choose(name)
        page.form.fill(options)
        page.do_apply.click()
    assert np.flatnonzero(~item.use).tolist() == [7]
    late = item.survey.data["chargeability"]
    assert (late[item.use] < table["chargeability"][item.use]).all()
    page.accept()
    path = tmp_path / "ip.sbc"
    window.project.save(path)
    again = Project.load(path).items[0]
    names = [f"decay_{end - 40}_{end}" for end in ends]
    assert np.allclose(again.survey.data[names], table[names])
