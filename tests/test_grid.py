"""Grids and colors of the axes of soundings and profiles."""

import pytest
from matplotlib import colors as mcolors

import watex as wx
from watex.exceptions import ValidationError
from watex.plotting import style_axes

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
