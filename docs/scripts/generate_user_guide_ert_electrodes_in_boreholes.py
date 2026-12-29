"""Draw the figure of the page about electrodes in boreholes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [90, 120, 160, 200, 250, 310, 380, 470, 580, 720]
BODY = {"x": (22, 28), "depth": (12, 16)}


def invert(plan):
    """Simulate a wet zone in a rock, and invert the line."""
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(600)
    rho[mesh.box(depth=(0, 4))] = 120
    rho[mesh.box(**BODY)] = 40
    line = wx.Ground2D(mesh, rho).simulate(
        plan, noise=0.02, random_state=0
    )
    return wx.ERT(error="auto").fit(line)


def draw_zone():
    """The section of the ground alone, and with two boreholes."""
    depths = range(1, 21)
    plans = {
        "From the ground: 51 electrodes": wx.make_survey(
            "schlumberger", n_electrodes=51, spacing=1
        ),
        "With 40 electrodes in two boreholes": wx.make_borehole_survey(
            {20: depths, 30: depths}, stations=range(0, 51, 2)
        ),
    }
    figure, axes = plt.subplots(
        2, 1, figsize=(11, 9), layout="constrained"
    )
    (x0, x1), (top, bottom) = BODY["x"], BODY["depth"]
    for ax, (title, plan) in zip(axes, plans.items(), strict=True):
        ert = invert(plan)
        ert.plot(ax=ax, levels=LEVELS, title=title)
        ax.plot(
            [x0, x1, x1, x0, x0],
            -np.array([top, top, bottom, bottom, top]),
            color="black",
            linewidth=1.5,
            linestyle="--",
        )
        ax.set_ylim(-20, 0)
        table = ert.section_
        inside = table["x"].between(23, 27)
        inside &= table["depth"].between(13, 15)
        print(
            f"{title}: {len(plan)} measurements, misfit "
            f"{ert.misfit_:.1f} %, zone "
            f"{table[inside]['resistivity'].median():.0f} ohm.m"
        )
    file = IMAGES / "user_guide" / "ert_electrodes_in_boreholes.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    draw_zone()
