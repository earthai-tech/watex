"""Sections of several lines in 3D."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent

import watex as wx
from watex.exceptions import SurveyError, ValidationError


@pytest.fixture(scope="module")
def model():
    """A line over rock at 8 m, with a polarized zone."""
    plan = wx.make_survey(n_electrodes=16, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = np.where(mesh.box(depth=(8, np.inf)), 900, 90)
    line = wx.Ground2D(mesh, rho, chargeability=20).simulate(
        plan, random_state=0
    )
    return wx.IP().fit(line)


PLACES = {
    "L1": [(0, 0), (75, 0)],
    "L2": [(0, 40), (75, 40)],
    "C1": [(30, -20), (30, 55)],
}


@pytest.fixture(scope="module")
def lines(model):
    return {name: (model, path) for name, path in PLACES.items()}


@pytest.fixture(scope="module")
def holes():
    return pd.DataFrame(
        {
            "name": ["B1", "B1", "B2"],
            "easting": [30, 30, 60],
            "northing": [0, 0, 40],
            "top": [0, 8, 0],
            "bottom": [8, 14, 10],
            "rock": ["Clay", "Granite", "Clay"],
        }
    )


@pytest.fixture(autouse=True)
def close():
    yield
    plt.close("all")


def texts(ax):
    return [t.get_text() for t in ax.texts]


def test_crossings_give_the_distance_on_each_line(lines):
    found = wx.View3D(lines).crossings.set_index("line")
    assert sorted(found.index) == ["L1", "L2"]
    assert set(found["other"]) == {"C1"}
    np.testing.assert_allclose(found["x"], 30)
    np.testing.assert_allclose(
        found.loc[["L1", "L2"], "other_x"], [20, 60]
    )


def test_fence_has_the_names_and_the_legend(lines, holes):
    view = wx.View3D(
        lines,
        boreholes=holes,
        marks={"Top of the rock": {"L1": [(10, 8), (60, 8)]}},
        plan={"Road": [(0, 20), (75, 20)]},
    )
    ax = view.plot()
    assert {*PLACES, "B1", "Road"} <= set(texts(ax))
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert {
        *("Lines cross", "Clay", "Granite", "Top of the rock"),
    } <= set(legend)
    assert "3 lines, 2 crossings, 2 boreholes" in repr(view)


def test_front_section_hides_the_others(lines):
    """From the south, L1 stands in front of L2."""
    view = wx.View3D(lines, height=1)
    ax = view.plot(lines=["L1", "L2"], view=(5, -90))
    drawing = ax._watex_view
    x, y = np.mean([ax.get_xlim(), ax.get_ylim()], axis=1)
    seen = {
        drawing.read(x, v)[:2] for v in np.linspace(y - 9, y + 9, 40)
    }
    assert "L1" in seen
    alone = view.plot(lines=["L2"], view=(5, -90))._watex_view
    assert alone.read(x, y).startswith("L2")


def test_value_under_the_mouse_is_the_one_of_the_model(lines):
    ax = wx.View3D(lines).plot(lines=["L1"], view=(0, -90))
    drawing = ax._watex_view
    found = {}
    for y in np.linspace(*ax.get_ylim(), 120):
        text = drawing.read(np.mean(ax.get_xlim()), y)
        got = re.match(
            r"L1, (\d+) m, depth ([\d.]+) m: resistivity ([\d.]+)",
            text,
        )
        if got:
            x, depth, rho = map(float, got.groups())
            assert 30 < x < 45
            found[depth] = rho
    shallow = [v for d, v in found.items() if 1 < d < 4]
    deep = [v for d, v in found.items() if d > 11]
    assert np.median(shallow) < 150 < 300 < np.median(deep)
    assert drawing.read(1e6, 1e6) == ""


def test_maps_at_some_depths(lines):
    view = wx.View3D(lines)
    ax = view.plot("slices", depths=[3, 9])
    assert {"Depth 3 m", "Depth 9 m"} <= set(texts(ax))
    assert len(wx.View3D(view.block).lines) == 3
    with pytest.raises(ValidationError, match="between 0 and"):
        view.plot("slices", depths=[500])


def test_mouse_turns_and_enlarges(lines):
    ax = wx.View3D(lines).plot(view=(28, -60))
    canvas, drawing = ax.figure.canvas, ax._watex_view
    x, y = ax.transAxes.transform((0.5, 0.5))

    def send(name, x, y, **more):
        event = MouseEvent(name, canvas, x, y, **more)
        canvas.callbacks.process(name, event)

    send("button_press_event", x, y, button=MouseButton.LEFT)
    send("motion_notify_event", x + 60, y, button=MouseButton.LEFT)
    send("button_release_event", x + 60, y, button=MouseButton.LEFT)
    assert drawing.turned
    assert drawing.view[1] != -60
    wide = np.ptp(ax.get_xlim())
    send("scroll_event", x, y, step=1)
    assert np.ptp(ax.get_xlim()) < wide


@pytest.mark.parametrize("name", ["chargeability", "phase"])
def test_polarization(name):
    plan = wx.make_survey(n_electrodes=16, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = {name: 12 if name == "chargeability" else -12}
    line = wx.Ground2D(mesh, 100, **ground).simulate(
        plan, random_state=0
    )
    ip = wx.IP().fit(line)
    view = wx.View3D({"L1": (ip, [(0, 0), (75, 0)])}, name=name)
    ax = view.plot()
    text = ax._watex_view.read(
        np.mean(ax.get_xlim()), np.mean(ax.get_ylim())
    )
    value = float(re.search(r"([-\d.]+) \S+$", text).group(1))
    assert 6 < value < 18


def test_parallel_lines_are_seen_from_the_side(lines):
    ax = wx.View3D(lines).plot(lines=["L1", "L2"])
    assert abs(ax._watex_view.view[1]) % 180 != 90


def test_web_page_needs_nothing_else(lines, holes, tmp_path):
    view = wx.View3D(lines, boreholes=holes)
    path = view.save(tmp_path / "all.html", title="A <b> & c")
    page = path.read_text(encoding="utf-8")
    assert "A &lt;b&gt; &amp; c" in page
    assert "<title>A <b>" not in page
    # No library, font or picture comes from another site.
    assert not re.findall(r"(?:src|href)=[\"']?https?:", page)
    assert "L2" in page and "B1" in page
    with pytest.raises(ValidationError, match="no option"):
        view.save(tmp_path / "all.html", cut=True)


def test_pictures(lines, tmp_path):
    view = wx.View3D(lines)
    for end in ("png", "svg"):
        path = view.save(tmp_path / f"all.{end}", "slices", dpi=60)
        assert path.stat().st_size > 5000


def test_wrong_inputs(lines, holes, tmp_path):
    view = wx.View3D(lines)
    with pytest.raises(ValidationError, match="L9"):
        view.plot(lines=["L9"])
    with pytest.raises(ValidationError, match="two angles"):
        view.plot(view=(1, 2, 3))
    with pytest.raises(ValidationError):
        view.plot("cube")
    with pytest.raises(ValidationError, match="height"):
        wx.View3D(lines, height=-1)
    with pytest.raises(ValidationError, match="over its start"):
        wx.View3D(lines, boreholes=holes.assign(bottom=0))
    with pytest.raises(SurveyError, match="column 'bottom'"):
        wx.View3D(lines, boreholes=holes.drop(columns="bottom"))
    with pytest.raises(ValidationError, match="L9"):
        wx.View3D(lines, marks={"Fault": {"L9": [(1, 2)]}})
