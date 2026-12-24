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


@pytest.fixture(scope="module")
def hills():
    x, y = np.meshgrid(np.arange(-20, 101, 10), np.arange(-40, 71, 10))
    x, y = x.ravel(), y.ravel()
    return pd.DataFrame(
        {
            "easting": x,
            "northing": y,
            "elevation": 100 + 12 * np.sin(x / 30) + 0.1 * y,
        }
    )


def groups(ax):
    scene = ax._watex_view.scene
    return {p.group for p in scene.panels}


def test_site_has_the_surface_the_sections_and_the_volume(
    lines, hills
):
    view = wx.View3D(lines, topography=hills)
    ax = view.plot("site")
    names = {"Ground surface", "Sections", "Volume"}
    assert {*names, "110 m"} <= set(texts(ax))
    assert {*PLACES, "Ground surface", "Volume"} == groups(ax)
    # The storeys are one over the other.
    scene = ax._watex_view.scene
    level = {}
    for panel in scene.panels:
        level.setdefault(panel.group, []).append(panel.corner[:, 2])
    level = {n: np.concatenate(z) for n, z in level.items()}
    assert level["Ground surface"].min() > level["L1"].max()
    assert level["L1"].min() > level["Volume"].max()


def test_parts_of_the_site(lines, hills):
    view = wx.View3D(lines, topography=hills)
    ax = view.plot("site", parts=["volume"])
    assert groups(ax) == {"Volume"}
    assert "Lines cross" not in str(ax._watex_view.scene.legend)
    ax = view.plot("site", parts=["surface", "sections"])
    assert "Volume" not in groups(ax)
    with pytest.raises(ValidationError, match="surface, sections"):
        view.plot("site", parts=["roof"])


def test_volume_of_the_site_has_the_values_of_the_block(lines):
    """Rock at 8 m: the sides are clay, then rock."""
    view = wx.View3D(lines)
    scene = view.plot("site", parts="volume")._watex_view.scene
    side = next(p for p in scene.panels if p.kind == "wall")
    clay, rock = view._picture(np.array([[90.0, 900.0]]))[0]
    # The open corner is not drawn.
    image = side.image[:, side.image[20, :, 3] > 0]
    assert (image[20] == clay).all(axis=-1).mean() > 0.6
    warm = image[-20, :, 0].astype(float).mean()
    assert abs(warm - rock[0]) < abs(warm - clay[0])


def test_open_corner_is_in_front(lines):
    view = wx.View3D(lines)
    for around in (-135, -45, 45, 135):
        ax = view.plot("site", parts="volume", view=(24, around))
        scene = ax._watex_view.scene
        floor = scene.panels[1]
        middle = np.mean(scene.corners, axis=0)[:2]
        angle = np.radians(around)
        away = floor.corner[:, :2].mean(axis=0) - middle
        assert away @ [np.cos(angle), np.sin(angle)] > 0


def test_lines_on_one_line_have_no_volume(model):
    lines = {
        "A": (model, [(0, 0), (75, 0)]),
        "B": (model, [(90, 0), (165, 0)]),
    }
    view = wx.View3D(lines)
    assert "Volume" not in groups(view.plot("site"))
    with pytest.raises(SurveyError, match="one straight"):
        view.plot("site", parts=["volume"])
    one = wx.View3D({"A": lines["A"]})
    assert groups(one.plot("site")) == {"A", "Ground surface"}


@pytest.fixture(scope="module")
def parallel(model):
    return {
        f"P{y}": (model, [(5 * i, y), (75 + 5 * i, y)])
        for i, y in enumerate((0, 6, 12))
    }


def tops(ax, names):
    """Return the first and the last place of each section."""
    panels = ax._watex_view.scene.panels
    out = {}
    for p in panels:
        if p.group in names:
            out[p.group] = p.corner[0], p.corner[-1] + p.across[-1]
    return np.array([out[n] for n in names])


def test_parallel_lines_are_moved_apart(parallel):
    view, names = wx.View3D(parallel), list(parallel)
    ax = view.plot(spacing=50)
    places = tops(ax, names)
    np.testing.assert_allclose(places[:, 0, 1], [0, 50, 100])
    np.testing.assert_allclose(places[:, 0, 0], [0, 5, 10])
    assert "6.0 m apart, drawn 50 m" in ax._watex_view.scene.note
    # The true distance changes nothing.
    ax = view.plot(spacing=6)
    np.testing.assert_allclose(tops(ax, names)[:, 0, 1], [0, 6, 12])
    assert "apart" not in ax._watex_view.scene.note


def test_automatic_distance_hides_no_section(parallel):
    ax = wx.View3D(parallel).plot(spacing="auto")
    drawing = ax._watex_view
    scene = drawing.scene
    gap = np.diff(tops(ax, list(parallel))[:, 0, 1])
    deep = max(-p.down[:, 2].min() for p in scene.panels)
    assert gap == pytest.approx(gap[0])
    # What is hidden behind a wall, seen from this angle.
    behind = deep * scene.height / np.tan(np.radians(drawing.view[0]))
    assert gap[0] > 0.9 * behind


@pytest.mark.parametrize(
    ("align", "end"), [("start", 0), ("middle", None), ("end", 1)]
)
def test_lines_are_aligned(parallel, align, end):
    ax = wx.View3D(parallel).plot(align=align)
    x = tops(ax, list(parallel))[..., 0]
    same = x.mean(axis=1) if end is None else x[:, end]
    np.testing.assert_allclose(same, same[0])


def test_line_measured_backwards_keeps_its_side(model):
    lines = {
        "A": (model, [(0, 0), (75, 0)]),
        "B": (model, [(80, 6), (5, 6)]),
    }
    ax = wx.View3D(lines).plot(align="start", spacing=20)
    x = tops(ax, ["A", "B"])[..., 0]
    np.testing.assert_allclose(x.min(axis=1), 0, atol=1e-9)
    assert x[1, 0] > x[1, 1]


def test_box_has_the_coordinates(parallel, hills):
    view = wx.View3D(parallel, topography=hills)
    ax = view.plot(frame="box")
    found = texts(ax)
    assert {"Easting (m)", "Northing (m)", "20", "40"} <= set(found)
    # The page that turns has the same axes.
    scene = ax._watex_view.scene
    assert scene.bar and any(t.endswith(" m") for t in found)
    ax = view.plot(frame="box", spacing=40, flat=True, depth=6)
    assert "Distance between lines (m)" in texts(ax)
    scene = ax._watex_view.scene
    assert max(p.corner[:, 2].max() for p in scene.panels) == 0
    assert min(p.down[:, 2].min() for p in scene.panels) == -6
    bare = texts(view.plot(frame="none", distances=False))
    assert not {"Easting (m)", "0 m", "20", "40"} & set(bare)
    assert set(parallel) <= set(bare)


def test_depth_keeps_the_values_of_the_top(parallel):
    view = wx.View3D(parallel)
    whole = view.plot()._watex_view.scene.panels[0]
    part = view.plot(depth=6)._watex_view.scene.panels[0]
    count = round(6 / -whole.down[0, 2] * len(whole.image))
    same = part.image[-1] == whole.image[count - 1]
    assert same.all(axis=-1).mean() > 0.9


def test_fractures_join_the_lines(parallel):
    view = wx.View3D(
        parallel,
        fractures={"F1": {"P0": 30, "P12": [(40, 0), (45, 9)]}},
    )
    ax = view.plot(spacing=30)
    scene = ax._watex_view.scene
    strokes = [s for s in scene.strokes if s.group == "Fractures"]
    # One on each section, and one between them.
    assert len(strokes) == 3 and all(s.dashed for s in strokes)
    joined = strokes[-1].points
    np.testing.assert_allclose(joined[:, 0], [30, 50], atol=0.2)
    np.testing.assert_allclose(joined[:, 1], [0, 60], atol=0.2)
    assert "F1" in texts(ax)
    with pytest.raises(ValidationError, match="from 0 to 75 m"):
        wx.View3D(parallel, fractures={"F1": {"P0": 200}})


def test_layout_is_only_for_parallel_lines_of_a_fence(lines):
    view = wx.View3D(lines)
    with pytest.raises(ValidationError, match="parallel lines"):
        view.plot(spacing=50)
    assert view.plot(lines=["L1", "L2"], spacing=50)
    with pytest.raises(ValidationError, match="for the fence"):
        view.plot("slices", flat=True)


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
