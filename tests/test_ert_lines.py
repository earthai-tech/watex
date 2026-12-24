"""Several inverted lines in one figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import NotFittedError, ValidationError


def measure(count=16, *, hill=False, ip=False, rock=600):
    plan = wx.make_survey(
        "wenner", n_electrodes=count, separations=range(1, 5)
    )
    if hill:
        x = plan.electrodes["x"]
        ground = 200 + 6 * np.sin(x / 20)
        plan = plan.with_topography(
            pd.DataFrame({"x": x, "elevation": ground})
        )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(rock)
    rho[mesh.box(depth=(0, 4))] = 60
    more = {"chargeability": mesh.fill(20)} if ip else {}
    return wx.Ground2D(mesh, rho, **more).simulate(
        plan, random_state=0
    )


@pytest.fixture(scope="module")
def lines():
    long = wx.ERT().fit(measure(20))
    short = wx.ERT().fit(measure(14, rock=2000))
    return {"North": long, "South": short, "Again": long}


@pytest.fixture(scope="module")
def hills():
    ert = wx.ERT().fit(measure(hill=True))
    return {f"L{i}": ert for i in range(6)}


def titles(figure):
    texts = [ax.get_title(loc="left") for ax in figure.axes]
    return [text for text in texts if text]


def scales(figure):
    """Count the scales of colors, which are axes inside others."""
    return sum(len(ax.child_axes) for ax in figure.axes)


def test_same_colors_and_same_distances(lines):
    figure = wx.plot_lines(lines)
    assert [t.split(":")[0] for t in titles(figure)] == [*lines]
    assert scales(figure) == 1
    first, second, _ = figure.axes
    assert first.get_xlim() == second.get_xlim()
    assert first.get_ylim() == second.get_ylim()
    assert first.get_position().height == pytest.approx(
        second.get_position().height
    )


def test_each_line_alone(lines):
    figure = wx.plot_lines(lines, same_colors=False, same_scale=False)
    assert scales(figure) == 3
    first, second, _ = figure.axes
    assert first.get_xlim() != second.get_xlim()
    shared = wx.plot_lines(lines, levels=[50, 100, 500, 1000])
    assert scales(shared) == 1


@pytest.mark.parametrize(
    ("columns", "rows"), [(1, 6), (2, 3), (3, 2), (4, 2), ("auto", 3)]
)
def test_columns(hills, columns, rows):
    figure = wx.plot_lines(hills, columns=columns)
    assert len(figure.axes) == 6 and scales(figure) == 1
    tops = {round(ax.get_position().y1, 6) for ax in figure.axes}
    assert len(tops) == rows
    # The axis of distances is only under the last row.
    lowest = min(tops)
    for ax in figure.axes:
        last = round(ax.get_position().y1, 6) == lowest
        assert ax.xaxis.get_visible() == last


def test_heights_have_the_same_scale(hills):
    low = wx.ERT().fit(measure(10, hill=True))
    figure = wx.plot_lines([hills["L0"], low])
    sizes = [np.ptp(ax.get_ylim()) for ax in figure.axes]
    assert sizes[0] == pytest.approx(sizes[1], rel=0.05)
    assert titles(figure)[1].startswith("Line 2")


def test_chosen_axes(lines):
    _, axes = plt.subplots(3)
    assert wx.plot_lines(lines, "misfit", axes) is axes[0].figure
    with pytest.raises(ValidationError, match="3 lines need 3 axes"):
        wx.plot_lines(lines, ax=axes[:2])


def test_polarization_and_wrong_lines(lines):
    ip = wx.IP().fit(measure(ip=True))
    figure = wx.plot_lines({"A": ip, "B": ip}, "ip", columns=2)
    assert scales(figure) == 1
    mixed = {"A": ip, "B": lines["North"]}
    assert wx.plot_lines(mixed).axes
    with pytest.raises(ValidationError, match="'B' is a ERT"):
        wx.plot_lines(mixed, "ip")
    with pytest.raises(ValidationError, match="kind"):
        wx.plot_lines(lines, "nothing")
    with pytest.raises(ValidationError, match="no line"):
        wx.plot_lines({})
    with pytest.raises(ValidationError, match="DataFrame"):
        wx.plot_lines([pd.DataFrame()])
    with pytest.raises(ValidationError, match="columns"):
        wx.plot_lines(lines, columns=0)
    with pytest.raises(NotFittedError):
        wx.plot_lines([wx.ERT()])
