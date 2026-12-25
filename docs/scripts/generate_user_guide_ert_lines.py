"""Draw the figure of the page about several lines on one page."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def measure(number):
    """A clay that moves from line to line, under low hills."""
    plan = wx.make_survey(
        "wenner", n_electrodes=36, separations=range(1, 11)
    )
    x = plan.electrodes["x"]
    ground = 240 + 5 * np.sin(x / 25 + number / 2) + x / 30
    plan = plan.with_topography(
        pd.DataFrame({"x": x, "elevation": ground})
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(900)
    rho[mesh.box(depth=(0, 5 + number))] = 250
    left = 30 + 10 * number
    rho[mesh.box(x=(left, left + 45), depth=(3, 14))] = 30
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=number)


if __name__ == "__main__":
    lines = {
        f"L{100 * number}": wx.ERT().fit(measure(number))
        for number in range(6)
    }
    with wx.option_context(section_distance="top", section_ticks=True):
        figure = wx.plot_lines(lines, columns=2, legend="one")
    file = IMAGES / "user_guide" / "ert_lines.png"
    dress(figure)
    figure.savefig(file, dpi=130, bbox_inches="tight")
    plt.close(figure)
