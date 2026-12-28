"""Finer settings of ERT: blocks, hills, known zones, borders."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import ValidationError


@pytest.fixture(scope="module")
def ground():
    """A clay cover on rock, with a step of the rock at 60 m."""
    plan = wx.make_survey(
        "wenner", n_electrodes=24, separations=range(1, 8)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(1000)
    rho[mesh.box(x=(-np.inf, 60), depth=(0, 5))] = 50
    rho[mesh.box(x=(60, np.inf), depth=(0, 12))] = 50
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


@pytest.fixture(scope="module")
def usual(ground):
    return wx.ERT().fit(ground)


@pytest.fixture
def hill():
    x = np.arange(0, 120, 5.0)
    height = 100 + 12 * np.exp(-(((x - 60) / 15) ** 2))
    return pd.DataFrame({"x": x, "elevation": height})


def fit(line, **settings):
    return wx.ERT(settings=settings).fit(line)


def test_usual_settings_change_nothing(ground, usual):
    same = fit(ground)
    np.testing.assert_allclose(
        same.section_["resistivity"], usual.section_["resistivity"]
    )


def test_width_and_rows(ground, usual):
    wide = fit(ground, block_width=1)
    assert np.diff(wide.blocks_.x).min() == pytest.approx(5)
    assert len(wide.section_) < 0.6 * len(usual.section_)
    asked = [1.0, 2.5, 5.0, 12.0, 21.0]
    chosen = fit(ground, rows=asked)
    np.testing.assert_allclose(chosen.blocks_.depth, [0, *asked])


def test_narrow_blocks_get_more_cells(ground):
    mesh, blocks = wx.ERT()._cut(
        ground, wx.SectionSettings(block_width=0.125)
    )
    assert np.diff(blocks.x).min() == pytest.approx(0.625)
    assert mesh.n_cells > wx.Mesh2D.from_survey(ground).n_cells


def test_smoothing(ground, usual):
    def rough(ert):
        rho = np.log(ert.section_["resistivity"].to_numpy())
        return np.linalg.norm(usual.blocks_.links @ rho)

    assert rough(fit(ground, smoothing=10)) < rough(usual)
    assert rough(fit(ground, smoothing=0.1)) > rough(usual)


def test_bounds_and_enough(ground, usual):
    rho = fit(ground, bounds=(40, 600)).section_["resistivity"]
    assert rho.min() >= 40 * (1 - 1e-9)
    assert rho.max() <= 600 * (1 + 1e-9)
    early = fit(ground, enough=15)
    assert early.misfit_ <= 15
    assert early.n_iter_ < usual.n_iter_


def test_known_zone_guides_the_section(ground, usual):
    place = {"x": (20, 40), "depth": (6, 11)}
    zone = wx.KnownZone(1000, **place, error=0.05)
    ert = fit(ground, zones=[zone])

    def value(found):
        table = found.section_
        inside = zone.contains(table["x"], table["depth"])
        return np.exp(np.log(table["resistivity"][inside]).mean())

    assert value(ert) == pytest.approx(1000, rel=0.1)
    assert abs(np.log(value(usual) / 1000)) > 0.1
    # The known values are not counted as measurements.
    assert ert.n_data_ == len(ert.weight_) == len(ground)
    assert {6.0, 11.0} <= set(ert.blocks_.depth.round(9))
    assert "known zones" in " ".join(ert.fit_log_)
    ert.explore(20, random_state=0)
    assert value(ert) == pytest.approx(1000, rel=0.1)


def test_border_keeps_a_sharp_limit(ground, usual):
    line = [(-10, 5), (60, 5), (60, 12), (130, 12)]
    ert = fit(ground, rows=[1, 2, 3.5, 5, 8, 12, 20], borders=[line])

    def step(found):
        table = found.section_[found.section_["x"].between(20, 50)]
        log = np.log(table["resistivity"])
        near = table["depth"].between(5, 9)
        over = table["depth"].between(2, 5)
        return log[near].mean() - log[over].mean()

    assert step(ert) > step(usual) + 0.3


@pytest.mark.parametrize("terrain", ["flatten", "slope"])
def test_rows_leave_the_hill(terrain, hill):
    hill["elevation"] += 0.1 * hill["x"]
    plan = wx.make_survey("wenner", n_electrodes=24)
    plan = plan.with_topography(hill)
    follow = wx.Mesh2D.from_survey(plan)
    mesh = wx.Mesh2D.from_survey(plan, terrain=terrain)
    x = np.linspace(0, 115, 50)
    np.testing.assert_allclose(mesh.height(x, 0), follow.height(x, 0))
    wanted = 0.1 * x if terrain == "slope" else 0 * x
    deep = mesh.height(x, 500.0) - wanted
    assert np.ptp(deep) < 1.5
    # The same ground gives nearly the same measurements.
    values = [
        wx.Ground2D(
            m, np.where(m.centers["elevation"] > 95, 100.0, 300.0)
        ).response(plan)
        for m in (follow, mesh)
    ]
    assert np.abs(np.log(values[0] / values[1])).mean() < 0.05
    line = wx.Ground2D(follow, 100.0).simulate(plan, random_state=0)
    ert = fit(line, terrain=terrain)
    assert ert.section_["resistivity"].between(80, 125).all()
    table = ert.section_
    ground = np.interp(
        table["x"], plan.electrodes["x"], hill["elevation"]
    )
    np.testing.assert_allclose(
        table["elevation"] + table["depth"], ground, atol=1e-6
    )


def test_ip_uses_the_same_blocks():
    plan = wx.make_survey("wenner", n_electrodes=16)
    mesh = wx.Mesh2D.from_survey(plan)
    part = mesh.fill(5)
    part[mesh.box(x=(30, 50), depth=(3, 12))] = 80
    line = wx.Ground2D(mesh, 100, chargeability=part).simulate(
        plan, random_state=0
    )
    zone = wx.KnownZone(100, x=(10, 20), depth=(1, 5))
    ip = wx.IP(settings={"block_width": 1, "zones": [zone]}).fit(line)
    best = ip.section_["chargeability"].idxmax()
    assert 30 < ip.section_["x"][best] < 50


def test_save_and_read(tmp_path):
    settings = wx.SectionSettings(
        block_width=1,
        bounds=(10, 1000),
        zones=[
            wx.KnownZone(50, corners=[(0, 0), (10, 0), (5, 8)]),
            wx.KnownZone(500, x=(0, 5), depth=(8, 9), sharp=True),
        ],
        borders=[[(0, 0), (10, 10)]],
    )
    file = tmp_path / "line.json"
    settings.save(file)
    assert wx.SectionSettings.read(file) == settings
    assert wx.SectionSettings.make(str(file)) == settings
    assert wx.SectionSettings().to_dict() == {}
    file.write_text("nothing")
    with pytest.raises(ValidationError, match="not a file"):
        wx.SectionSettings.read(file)


@pytest.mark.parametrize(
    ("wrong", "text"),
    [
        ({"width": 1}, "Unknown setting"),
        ({"block_width": 0}, "block_width"),
        ({"row_growth": 0.9}, "row_growth"),
        ({"rows": [3, 2]}, "in order"),
        ({"bounds": (100, 10)}, "lowest first"),
        ({"bounds": (0, 10)}, "more than 0"),
        ({"terrain": "flat"}, "terrain"),
        ({"borders": [[(0, 0)]]}, "2 or more points"),
        ({"zones": [3]}, "KnownZone"),
        ({"zones": [{"resistivity": 5}]}, "needs `x` and `depth`"),
    ],
)
def test_wrong_settings(ground, wrong, text):
    with pytest.raises(ValidationError, match=text):
        wx.ERT(settings=wrong).fit(ground)


def test_zone_outside(ground):
    zone = wx.KnownZone(10, x=(500, 600), depth=(1, 5))
    with pytest.raises(ValidationError, match="outside"):
        fit(ground, zones=[zone])


def test_figures(ground, usual):
    wx.ERT().plot_blocks(ground)
    usual.plot_blocks()
    usual.plot_errors(5)
    usual.plot_progress()
    assert len(usual.steps_) == len(usual.history_) == usual.n_iter_
    # The weights of the last iteration are nearly those of the end.
    assert usual.history_[-1] == pytest.approx(usual.misfit_)
    usual.plot("step_1")
    with pytest.raises(ValidationError, match="no iteration 99"):
        usual.plot("step_99")
    with wx.option_context(
        section_fill="blocks",
        section_dots=True,
        section_whole=True,
        section_veil=True,
    ):
        usual.plot("all")
    plt.close("all")


def test_veil_is_over_the_colors(usual):
    def picture(**options):
        with wx.option_context(section_whole=True, **options):
            figure = usual.plot("section").figure
        figure.canvas.draw()
        out = np.asarray(figure.canvas.buffer_rgba())[..., :3]
        plt.close(figure)
        return out.astype(float).mean()

    assert picture(section_veil=True) > picture() + 0.1


@pytest.fixture(scope="module")
def hilly(usual):
    x = usual.survey_.electrodes["x"]
    ground = {"x": x, "elevation": 100 + 4 * np.sin(x / 20)}
    line = wx.ElectricalSurvey(
        usual.survey_.to_frame(), topography=pd.DataFrame(ground)
    )
    return wx.ERT().fit(line)


def test_distances_at_the_top_only(hilly, usual):
    def draw(model, **options):
        with wx.option_context(**options):
            return model.plot("section")

    ax = draw(hilly, section_distance="both")
    low = ax.child_axes[0].get_window_extent().y1
    assert ax.xaxis.get_visible()
    # This is the usual choice: the same numbers twice say nothing.
    ax = draw(hilly)
    assert not ax.xaxis.get_visible()
    words = [text.get_text() for text in ax.texts]
    assert any("Distances in metres" in text for text in words)
    # The colors take the place of the axis.
    assert ax.child_axes[0].get_window_extent().y1 > low + 10
    # Names are at the top: the distances stay below.
    assert hilly.plot("section", stations=True).xaxis.get_visible()
    # A flat ground has only one axis, already at the top.
    assert draw(usual).xaxis.get_visible()
    plt.close("all")


def test_small_ticks(hilly):
    ax = hilly.plot("section")
    assert len(ax.yaxis.get_minorticklocs()) == 0
    with wx.option_context(section_ticks=True):
        ax = hilly.plot("section")
    apart = np.diff(ax.yaxis.get_majorticklocs())[0]
    small = np.diff(ax.yaxis.get_minorticklocs()).min()
    assert round(apart / small) in (4, 5)
    with pytest.raises(ValidationError, match="'both' or 'top'"):
        wx.set_options(section_distance="bottom")
    plt.close("all")


def _dots(ert, view="section", **options):
    """Return the places of the small points of a section."""
    with wx.option_context(**options):
        ax = ert.plot(view)
    ax = np.ravel(ax)[0]
    found = [c for c in ax.collections if c.get_zorder() == 3]
    plt.close(ax.figure)
    return found[0] if found else None


def test_dots_of_a_section(usual, hilly):
    assert _dots(usual) is None
    every = _dots(usual, section_dots=True)
    assert np.allclose(every.get_facecolor(), 1)
    same = _dots(usual, section_dots="blocks")
    assert np.allclose(every.get_offsets(), same.get_offsets())
    place = usual.survey_.electrodes["x"].to_numpy()
    middle = (place[:-1] + place[1:]) / 2
    few = _dots(usual, section_dots="res2dinv").get_offsets()
    assert np.allclose(np.unique(few[:, 0]), middle)
    assert len(few) < len(every.get_offsets())
    at = _dots(usual, section_dots="measured").get_offsets()
    depth = usual.survey_.pseudo_position()["depth"]
    assert np.allclose(-at[:, 1], depth)


def test_deep_rows_of_res2dinv_are_straight(hilly):
    x, level = _dots(hilly, section_dots="res2dinv").get_offsets().T
    rows = level.reshape(-1, len(np.unique(x)))
    x = x[: rows.shape[1]]

    def bumps(row):
        return np.std(row - np.polyval(np.polyfit(x, row, 1), x))

    assert bumps(rows[-1]) < 1e-6 < 1 < bumps(rows[0])


def test_rows_of_elevation_and_depth(hilly, usual):
    own = {"style": "elevation", "step": 5}
    x, level = _dots(hilly, section_dots=own).get_offsets().T
    assert np.allclose(level % 5, 0)
    assert np.isin(x, hilly.survey_.electrodes["x"]).all()
    own["style"] = "depth"
    x, level = _dots(hilly, section_dots=own).get_offsets().T
    mesh = hilly.mesh_
    depth = np.interp(x, mesh.x, mesh.elevation) - level
    assert np.allclose(depth, 5 * np.round(depth / 5))
    with wx.option_context(section_dots=own):
        ax = hilly.plot("section")
    names = [text.get_text() for text in ax.texts]
    assert "5 m" in names
    # Without hills, both are the depths of the axis.
    for style in "elevation", "depth":
        dots = _dots(usual, section_dots=style)
        rows = np.unique(dots.get_offsets()[:, 1])
        assert np.isin(rows, dots.axes.get_yticks()).all()


def test_dots_of_the_data_are_the_measurements(usual):
    for style in "blocks", "res2dinv", "measured":
        at = _dots(usual, "measured", section_dots=style)
        assert len(at.get_offsets()) == usual.n_data_


def test_own_dots(usual):
    own = {"style": "res2dinv", "color": "black", "size": 3}
    dots = _dots(usual, section_dots=own)
    assert np.allclose(dots.get_facecolor()[0], [0, 0, 0, 1])
    assert dots.get_sizes()[0] == 9


@pytest.mark.parametrize(
    "wrong",
    [
        "res2",
        1,
        None,
        {"size": 0},
        {"colour": "red"},
        {"style": "depth", "step": 0},
        {"style": "measured", "step": 5},
    ],
)
def test_wrong_dots(wrong):
    with pytest.raises(ValidationError, match="section_dots"):
        wx.set_options(section_dots=wrong)
