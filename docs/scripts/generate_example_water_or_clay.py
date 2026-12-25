"""Draw the figure of the example "Water or clay under a hill"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_hill():
    """A fracture zone under a hill, and clay under a valley."""
    x = np.linspace(0, 235, 60)
    hill = 8 * np.exp(-(((x - 70) / 55) ** 2))
    valley = 3 * np.exp(-(((x - 190) / 40) ** 2))
    surface = pd.DataFrame({"x": x, "elevation": hill - valley})
    flat = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
    plan = wx.ElectricalSurvey(flat.to_frame(), topography=surface)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, m = mesh.fill(700), mesh.fill(4)
    rho[mesh.box(depth=(0, 5))] = 180
    rho[mesh.box(x=(62, 76), depth=(5, 45))] = 45
    clay = mesh.box(x=(155, 185), depth=(4, 15))
    rho[clay], m[clay] = 40, 70
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    return ground.simulate(plan, noise=0.02, random_state=0)


def make_hill():
    """The resistivity over the chargeability."""
    ip = wx.IP().fit(simulate_hill())
    figure, axes = plt.subplots(
        2, 1, figsize=(10, 7.6), layout="constrained"
    )
    ip.plot(["section", "ip"], axes)
    save(figure, "examples/hill_water_or_clay.png")


if __name__ == "__main__":
    make_hill()
