"""Draw the figure of the page about depths known from boreholes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
PLACES = np.array([120.0, 360, 600])


def rock_depth(x):
    """The true top of the granite, between 31 and 56 m."""
    x = np.asarray(x, dtype=float)
    return 42 + 9 * np.sin(x / 90 + 4) + 5 * np.sin(x / 45 + 1.7)


def measure():
    """Crust, clayey alterite and granite, as in many villages."""
    plan = wx.make_survey(
        "schlumberger",
        n_electrodes=72,
        spacing=10,
        dipoles=(1, 2, 3),
        separations=range(1, 6),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    cells = mesh.centers
    depth = cells["depth"].to_numpy()
    rho = np.where(depth < rock_depth(cells["x"]), 80.0, 4000)
    rho[depth < 10] = 1500
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


if __name__ == "__main__":
    line = measure()
    usual = wx.ERT().fit(line)
    found = dict(zip(PLACES, rock_depth(PLACES), strict=True))
    wrong = {x: depth + 15 for x, depth in found.items()}
    models = {
        "Measurements alone": usual,
        "With the depth of the rock in 3 boreholes": usual.refine(
            found, rock=3000, reach=150
        ),
        "With depths that are 15 m too large": usual.refine(
            wrong, rock=3000, reach=150
        ),
    }
    for name, model in models.items():
        print(name, round(model.misfit_, 2))
        if model is not usual:
            print(model.guides_.round(0))
    levels = [50, 70, 100, 140, 200, 300, 450, 700, 1000, 1500, 2200]
    figure = wx.plot_lines(models, levels=levels)
    x = np.linspace(0, 710, 300)
    for ax, known in zip(figure.axes, ({}, found, wrong), strict=True):
        ax.plot(x, -rock_depth(x), "k--", lw=1.8)
        for place, depth in known.items():
            ax.plot([place, place], [0, -depth], color="white", lw=5)
            ax.plot([place, place], [0, -depth], color="black", lw=2.5)
    file = IMAGES / "user_guide" / "ert_rock_depth.png"
    figure.savefig(file, dpi=130, bbox_inches="tight")
    plt.close(figure)
