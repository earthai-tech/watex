"""Grids and colors of the axes of soundings and profiles."""

import math

import pytest
from matplotlib import colors as mcolors

import watex as wx
from watex.exceptions import ValidationError
from watex.plotting import shape_curve, style_axes

plt = pytest.importorskip("matplotlib.pyplot")
plt.switch_backend("agg")


@pytest.fixture
def ax():
    _, ax = plt.subplots()
    ax.set(xscale="log", yscale="log", xlim=(1, 100), ylim=(1, 100))
    yield ax
    plt.close("all")


def look(ax):
    ax.figure.canvas.draw()
    major = ax.xaxis.get_major_ticks()[0].gridline
    minor = ax.xaxis.get_minor_ticks()[0].gridline
    return major, minor


def test_the_usual_grid_has_dots(ax):
    major, minor = look(style_axes(ax))
    assert major.get_visible() and minor.get_visible()
    assert major.get_linestyle() == "-"
    assert minor.get_linestyle() != "-"
    assert ax.spines["top"].get_visible()


@pytest.mark.parametrize("grid", ["dotted", "paper", "gray", "light"])
def test_each_grid_has_minor_lines(ax, grid):
    major, minor = look(style_axes(ax, grid))
    assert major.get_visible() and minor.get_visible()
    assert minor.get_linewidth() <= major.get_linewidth()


def test_no_grid(ax):
    major, minor = look(style_axes(ax, "none"))
    assert not major.get_visible() and not minor.get_visible()


def test_change_a_grid(ax):
    grid = {"style": "paper", "minor": "tan", "frame": "open"}
    _, minor = look(style_axes(ax, grid))
    assert minor.get_color() == "tan"
    assert not ax.spines["top"].get_visible()


def test_colors_of_the_axes(ax):
    style_axes(ax, axis_color={"x": "navy", "y": "red"})
    assert ax.xaxis.label.get_color() == "navy"
    assert ax.yaxis.label.get_color() == "red"
    style_axes(ax, axis_color="blue")
    assert ax.spines["left"].get_edgecolor() == mcolors.to_rgba("blue")
    assert ax.yaxis.label.get_color() == "blue"


def test_options_of_the_session(ax):
    with wx.option_context(curve_grid="none", axis_color="green"):
        major, _ = look(style_axes(ax))
        assert not major.get_visible()
        assert ax.xaxis.label.get_color() == "green"
        # The option of one figure wins.
        major, _ = look(style_axes(ax, "gray"))
        assert major.get_visible()


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ("doted", "Did you mean 'dotted'"),
        (3, "or a dict"),
        ({"colour": "red"}, "no key 'colour'"),
        ({"major": "rouge"}, "must be a color"),
        ({"minor_width": 0}, "above 0"),
        ({"frame": "round"}, "'frame' must be"),
        ({"style": "none", "major": "red"}, "no lines"),
    ],
)
def test_wrong_grids_explain(ax, grid, message):
    with pytest.raises(ValidationError, match=message):
        style_axes(ax, grid)
    with pytest.raises(ValidationError, match="'curve_grid'"):
        wx.set_options(curve_grid=grid)


@pytest.mark.parametrize(
    "color", ["bleu", {"z": "red"}, {"x": "rouge"}]
)
def test_wrong_colors_explain(ax, color):
    with pytest.raises(ValidationError, match="axis_color"):
        style_axes(ax, axis_color=color)
    with pytest.raises(ValidationError, match="'axis_color'"):
        wx.set_options(axis_color=color)


def decades(ax):
    """Return the length of a decade of y over one of x."""
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    across, up = (
        math.log10(high / low)
        for low, high in (ax.get_xlim(), ax.get_ylim())
    )
    return (box.height / up) / (box.width / across)


@pytest.fixture(scope="module")
def ves():
    data = wx.datasets.load_boundiali(sounding="SE4")
    return wx.VerticalSounding(n_layers=3).fit(data)


@pytest.mark.parametrize(
    ("shape", "ratio", "corner"),
    [
        (None, 1.5, (0.1, 10)),
        ("tall", 1.5, (0.1, 10)),
        ("equal", 1, (0.4, 10)),
        ("paper", 1, (0.1, 1)),
        (2, 2, (0.1, 10)),
    ],
)
@pytest.mark.parametrize("size", [(12, 4), (4, 7)])
def test_shape_of_a_sounding(ves, shape, ratio, corner, size):
    _, ax = plt.subplots(figsize=size)
    ves.plot(ax=ax, shape=shape)
    assert decades(ax) == pytest.approx(ratio)
    found = (ax.get_xlim()[0], ax.get_ylim()[0])
    assert found == pytest.approx(corner)


def test_the_paper_has_whole_decades(ves):
    ax = ves.plot(shape="paper")
    for end in (*ax.get_xlim(), *ax.get_ylim()):
        assert math.log10(end) == pytest.approx(round(math.log10(end)))


def test_fill_takes_all_the_room(ves):
    _, ax = plt.subplots(figsize=(12, 4))
    assert decades(ves.plot(ax=ax, shape="fill")) < 0.8


def test_the_shape_is_an_option(ves):
    with wx.option_context(curve_shape="equal"):
        assert decades(ves.plot()) == pytest.approx(1)
        several = wx.plot_soundings({"SE4": ves})
        assert decades(several) == pytest.approx(1)


@pytest.mark.parametrize("xscale", ["log", "linear"])
@pytest.mark.parametrize("shape", ["tall", "equal", "paper", "fill"])
def test_the_ohmic_area_does_not_follow_the_figure(ves, xscale, shape):
    before = ves.ohmic_area_, ves.ohmic_ratio_
    ax = ves.plot(xscale=xscale, shape=shape)
    # The basement line that is drawn is rho = S x AB/2 everywhere.
    (line,) = (
        one
        for one in ax.get_lines()
        if one.get_label() == "Resistive basement"
    )
    slope = line.get_ydata() / line.get_xdata()
    assert slope == pytest.approx(slope[0])
    assert (ves.ohmic_area_, ves.ohmic_ratio_) == before


@pytest.mark.parametrize("shape", ["tal", 0, True, None, [1]])
def test_a_wrong_shape(shape):
    with pytest.raises(ValidationError, match="tall"):
        wx.set_options(curve_shape=shape)


@pytest.mark.parametrize("rho", [(3000, 9000), (0.4, 7), (10, 100)])
@pytest.mark.parametrize("shape", ["tall", "equal", "paper"])
def test_the_axes_hold_all_the_values(ax, rho, shape):
    shape_curve(ax, [0.05, 900], rho, shape)
    (left, right), (low, high) = ax.get_xlim(), ax.get_ylim()
    assert left <= 0.05 and right >= 900
    assert low <= rho[0] and high >= rho[1]
