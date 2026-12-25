"""The look of all the figures, their points and fitted lines."""

import numpy as np
import pytest
from matplotlib import colors as mcolors

import watex as wx
from watex.api._look import LINE_COLOR
from watex.exceptions import ValidationError
from watex.plotting import draw_fit

plt = pytest.importorskip("matplotlib.pyplot")
plt.switch_backend("agg")
BLUE = "#1c2fa8"
INK = "#222222"


@pytest.fixture(autouse=True)
def close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def study():
    return wx.GroundwaterExploration(
        features=["power", "magnitude"], random_state=0
    ).fit(wx.datasets.load_bagoue().head(80))


def draw_profile():
    data = wx.datasets.load_gbalo(line=3)
    return wx.ResistivityProfiling().fit(data).plot()


def draw_sounding():
    data = wx.datasets.load_boundiali()
    return wx.VerticalSounding().fit(data).plot()


def draw_map():
    return wx.plot_map(wx.datasets.load_gbalo())


def draw_river():
    samples = wx.datasets.load_mara_samples()
    return wx.TurbidityCurve().fit(samples).plot()


def has_top_ticks(ax):
    # Old versions of Matplotlib do not name them in the parameters.
    return ax.xaxis.get_major_ticks()[0].tick2line.get_visible()


FIGURES = [draw_profile, draw_sounding, draw_map, draw_river]


@pytest.mark.parametrize("draw", FIGURES)
def test_closed_axes(draw):
    with wx.option_context(look="x1d"):
        ax = draw()
    ax.figure.canvas.draw()
    assert ax.xaxis.label.get_color() == BLUE
    assert ax.spines["top"].get_visible()
    assert ax.spines["left"].get_edgecolor() == mcolors.to_rgba(BLUE)
    assert ax.xaxis.get_tick_params()["direction"] == "in"
    assert has_top_ticks(ax)
    label = ax.get_yticklabels()[0]
    for text in (label, ax.xaxis.label, ax.yaxis.label):
        assert text.get_fontname() == "WATex Sans"


@pytest.mark.parametrize("draw", FIGURES)
def test_change_a_part(draw):
    look = {"frame": "open", "ticks": "out", "font": "DejaVu Sans"}
    with wx.option_context(look=look, axis_color="green"):
        ax = draw()
    assert not ax.spines["top"].get_visible()
    assert ax.xaxis.get_tick_params()["direction"] == "out"
    assert ax.yaxis.label.get_color() == "green"
    assert ax.yaxis.label.get_fontname() == "DejaVu Sans"


@pytest.mark.parametrize("draw", [draw_profile, draw_map])
def test_the_usual_axes_are_open(draw):
    ax = draw()
    ax.figure.canvas.draw()
    assert ax.xaxis.label.get_color() == INK
    assert ax.xaxis.get_tick_params()["labelcolor"] == INK
    assert ax.yaxis.label.get_fontname() == "WATex Sans"
    assert ax.xaxis.get_tick_params()["direction"] == "in"
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert not has_top_ticks(ax)
    assert len(ax.artists[0]._shapes()) == 2


@pytest.mark.parametrize("draw", [draw_sounding, draw_river])
def test_logarithmic_paper_is_black_and_closed(draw):
    ax = draw()
    assert ax.spines["top"].get_visible()
    assert ax.xaxis.label.get_color() == INK
    for which in ("major", "minor"):
        for axis in (ax.xaxis, ax.yaxis):
            ticks = axis.get_tick_params(which=which)
            assert ticks["direction"] == "in"
    assert has_top_ticks(ax)
    assert not ax.artists


def test_a_linear_sounding_is_closed_too():
    data = wx.datasets.load_boundiali()
    ax = wx.VerticalSounding().fit(data).plot(xscale="linear")
    assert ax.spines["top"].get_visible()
    assert ax.spines["left"].get_position() == ("outward", 0.0)
    assert not ax.artists


def test_plain_axes():
    with wx.option_context(look="plain"):
        ax = draw_map()
        assert ax.xaxis.label.get_color() == "black"
        assert not ax.artists
        assert draw_sounding().xaxis.label.get_color() == "#222222"


def test_axes_cross_at_zero():
    _, ax = plt.subplots()
    ax.plot([0, 5, 10], [0, 3, 8])
    wx.apply_look(wx.apply_look(ax))
    assert ax.spines["left"].get_position() == ("data", 0)
    assert ax.spines["bottom"].get_position() == ("data", 0)
    assert -0.6 < ax.get_xlim()[0] < 0
    # Later points still change the limits.
    ax.plot([20], [30])
    assert ax.get_xlim()[1] > 20


def test_the_legend_stays_inside_the_crossing_axes():
    _, ax = plt.subplots()
    ax.plot([0, 5, 10], [0, 3, 8], label="Flow")
    legend = ax.legend(loc="lower left")
    wx.apply_look(wx.apply_look(ax))
    ax.figure.canvas.draw()
    corner = ax.transData.transform((0, 0))
    box = legend.get_window_extent()
    assert (box.p0 > corner).all()
    assert (box.p0 < corner + 25).all()


def test_a_legend_outside_does_not_move():
    _, ax = plt.subplots()
    ax.plot([0, 5, 10], [0, 3, 8], label="Flow")
    legend = ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2))
    space = legend.borderaxespad
    wx.apply_look(ax)
    assert legend.borderaxespad == space


def test_the_color_of_the_lines():
    assert draw_profile().lines[0].get_color() == LINE_COLOR
    with wx.option_context(line_color="crimson"):
        assert draw_profile().lines[0].get_color() == "crimson"
        dots = draw_sounding().lines[0]
        assert dots.get_markerfacecolor() == "crimson"
        data = wx.datasets.load_gbalo(line=3)
        erp = wx.ResistivityProfiling().fit(data)
        ax = erp.plot(line_color="navy")
        assert ax.lines[0].get_color() == "navy"
    with pytest.raises(ValidationError, match="'navy'"):
        wx.set_options(line_color="gren")


@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([0, 5, 10], [3, 5, 9]),
        ([0, 5, 10], [0, -5, 9]),
        ([-3, 5, 10], [0, 5, 9]),
        (["a", "b", "c"], [0, 5, 9]),
    ],
)
def test_axes_do_not_cross_elsewhere(x, y):
    _, ax = plt.subplots()
    ax.plot(x, y)
    wx.apply_look(ax)
    assert ax.spines["left"].get_position() != ("data", 0)


def test_arrows_follow_the_axes():
    _, ax = plt.subplots()
    ax.plot([1, 2], [1, 2])
    wx.apply_look(ax)
    (arrows,) = ax.artists
    assert len(arrows._shapes()) == 2
    # An arrow at the top of a depth axis would show the wrong way.
    ax.invert_yaxis()
    assert len(arrows._shapes()) == 1
    ax.spines["right"].set_visible(True)
    assert not arrows._shapes()
    ax.spines["right"].set_visible(False)
    ax.set_xticks([])
    assert not arrows._shapes()
    ax.figure.canvas.draw()
    with wx.option_context(look={"arrows": False}):
        wx.apply_look(ax)
    assert not ax.artists


def test_the_grid_of_a_sounding_stays():
    grid = {"style": "dotted", "frame": "open"}
    data = wx.datasets.load_boundiali()
    ves = wx.VerticalSounding().fit(data)
    for look in ("watex", "x1d"):
        with wx.option_context(look=look):
            ax = ves.plot(grid=grid)
        line = ax.xaxis.get_minor_ticks()[0].gridline
        assert line.get_visible()
        assert not ax.spines["top"].get_visible()


def test_no_ticks_over_a_second_axis():
    _, ax = plt.subplots()
    ax.plot([1, 2], [1, 2])
    other = ax.twiny()
    other.set_xlabel("Other")
    with wx.option_context(look="x1d"):
        wx.apply_look(ax)
    assert not has_top_ticks(ax)
    assert other.xaxis.label.get_color() == BLUE


def test_apply_look_reaches_colors_and_legend():
    _, ax = plt.subplots()
    dots = ax.scatter([1, 2], [1, 2], c=[1, 2], label="dots")
    bar = ax.figure.colorbar(dots)
    ax.legend(title="Names")
    ax.set_yticks([1, 2], ["a", "b"])
    with wx.option_context(look={"grid": "none", "font_size": 13}):
        wx.apply_look(ax)
    assert bar.ax.yaxis.label.get_color() == INK
    assert ax.get_legend().get_title().get_fontname() == "WATex Sans"
    assert ax.xaxis.label.get_fontsize() == 13
    # Names have no use for smaller ticks.
    assert not len(ax.yaxis.get_minor_locator()())


def test_fitted_line():
    x = np.arange(10.0)
    _, ax = plt.subplots()
    a, b = draw_fit(ax, x, 2 * x - 3)
    assert (a, b) == pytest.approx((2, -3))
    assert ax.texts[0].get_text() == "y = 2 x - 3\nR² = 1.00"
    count = len(ax.lines)
    assert draw_fit(ax, x, x, False) is None
    assert draw_fit(ax, np.ones(5), np.arange(5)) is None
    assert len(ax.lines) == count


def test_points_and_line_of_the_flows(study):
    ax = study.plot()
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Fitted line" in names
    text = ax.texts[0].get_text()
    assert f"predictions = {study.score_:.2f}" in text
    assert "R² of the fitted line" in text

    ax = study.plot(
        fit={"r2": False, "color": "purple"},
        points={"marker": "x", "color": "teal", "size": 9},
    )
    assert "R²" not in ax.texts[0].get_text()
    dots = next(n for n in ax.lines if n.get_marker() == "x")
    assert dots.get_markeredgecolor() == "teal"
    assert dots.get_markersize() == 9

    assert not study.plot(fit=False).texts
    with wx.option_context(fit_line=False):
        assert not study.plot().texts


def test_points_of_the_session():
    with wx.option_context(points={"marker": "s", "color": "teal"}):
        ax = draw_profile()
        here = draw_map()
    dots = next(n for n in ax.lines if n.get_marker() == "s")
    assert dots.get_markerfacecolor() == "teal"
    color = here.collections[-1].get_facecolor()[0]
    assert tuple(color) == mcolors.to_rgba("teal")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("look", "watx"),
        ("look", {"tick": "in"}),
        ("look", {"ticks": "inside"}),
        ("look", {"font": "No Such Font"}),
        ("look", {"font_size": 0}),
        ("look", {"grid_color": "bleu"}),
        ("look", {"minor_ticks": 1}),
        ("look", None),
        ("points", {"marker": "square"}),
        ("points", {"alpha": 2}),
        ("points", "red"),
        ("fit_line", {"place": "top"}),
        ("fit_line", {"r2": "no"}),
        ("fit_line", 3),
    ],
)
def test_wrong_options_explain(name, value):
    with pytest.raises(ValidationError, match=f"'{name}' must be"):
        wx.set_options(**{name: value})


def test_wrong_arguments_explain(study):
    with pytest.raises(ValidationError, match="Did you mean 'size'"):
        study.plot(points={"sise": 3})
    with pytest.raises(ValidationError, match="no key 'colour'"):
        study.plot(fit={"colour": "red"})
