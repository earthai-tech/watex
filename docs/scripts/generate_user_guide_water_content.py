"""Draw the figures of the page about WaterContent."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
HEAT = pd.DataFrame({"depth": [0, 5, 20], "temperature": [15, 30, 45]})
SAMPLES = pd.DataFrame(
    [
        (site, x, depth, value)
        for site, x, values in (
            ("B1", 40, (0.20, 0.25, 0.23, 0.46, 0.50)),
            ("B2", 65, (0.24, 0.37, 0.27, 0.44, 0.49)),
        )
        for depth, value in zip(
            (2, 6, 10, 14, 17), values, strict=True
        )
    ],
    columns=["site", "x", "depth", "water_content"],
)


def waste():
    """Waste with a wet base, a wet place, and more heat below."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=36, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    content = mesh.fill(0.22)
    content[mesh.box(depth=(12, 100))] = 0.48
    content[mesh.box(x=(50, 80), depth=(4, 9))] = 0.40
    depth = (mesh.depth[1:] + mesh.depth[:-1]) / 2
    heat = np.interp(depth, HEAT["depth"], HEAT["temperature"])
    warm = np.repeat(1 + 0.02 * (heat - 25), len(mesh.x) - 1)
    rho = 1.5 * 0.5 / warm * content**-2.1
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


def save(figure, name):
    figure.savefig(
        IMAGES / "user_guide" / name, dpi=110, bbox_inches="tight"
    )
    plt.close(figure)


if __name__ == "__main__":
    ert = wx.ERT().fit(waste()).explore(40, random_state=0)
    settings = {"temperature": HEAT, "random_state": 0}
    alone = wx.WaterContent((0.4, 0.7), **settings).fit(ert)
    print(alone.zone().round(2))
    save(alone.plot("all"), "water_content_range.png")
    drilled = wx.WaterContent((0.4, 0.7), **settings)
    drilled.fit(ert, samples=SAMPLES)
    print(drilled.zone().round(2), drilled.law_.round(2))
    print(drilled.check_samples().round(2))
    save(drilled.plot(["low", "high"]), "water_content_samples.png")
