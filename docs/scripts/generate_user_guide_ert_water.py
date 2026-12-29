"""Draw the figures of the page about electrodes under water."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [10, 16, 25, 40, 60, 100, 160, 250, 400, 600, 1000]


def make_line():
    """Mud over a rock, with a zone that conducts under a river."""
    bottom = pd.DataFrame(
        {
            "x": [0, 16, 30, 50, 64, 94],
            "elevation": [13, 13, 7, 7, 13, 13],
        }
    )
    plan = wx.make_survey(
        "schlumberger", n_electrodes=48, spacing=2
    ).with_topography(bottom)
    river = plan.with_water(15, level=11)
    mesh = wx.Mesh2D.from_survey(river)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 4))] = 80
    rho[mesh.box(x=(34, 46), depth=(4, 30))] = 60
    ground = wx.Ground2D(mesh, rho)
    return ground.simulate(river, noise=0.02, random_state=0)


def draw_river():
    """The section with the water, and without it."""
    line = make_line()
    figure, axes = plt.subplots(
        2, 1, figsize=(11, 8), layout="constrained"
    )
    wx.ERT(error="auto").fit(line).plot(
        ax=axes[0], levels=LEVELS, title="With the water"
    )
    line.known = {}
    wx.ERT(error="auto").fit(line).plot(
        ax=axes[1], levels=LEVELS, title="Taken as dry ground"
    )
    file = IMAGES / "user_guide" / "ert_river.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    draw_river()
