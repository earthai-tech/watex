"""Draw the figure of the page about the permeability of a section."""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def simulate():
    """A sand layer cut by clay, its line and its tests."""
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=25, spacing=2.5
    )
    mesh = wx.Mesh2D.from_survey(plan)
    k = mesh.fill(3e-5)
    k[mesh.box(depth=(3, 9))] = 3e-4
    k[mesh.box(x=(30, 60), depth=(3, 9))] = 5e-5
    k[mesh.box(depth=(9, np.inf))] = 1e-5
    resistivity = 100 * (k / 1e-4) ** 0.4
    line = wx.Ground2D(mesh, resistivity).simulate(
        plan, random_state=0
    )
    places = [
        (x, depth)
        for x in (17.5, 30, 42.5)
        for depth in (2.5, 5, 7.5, 10, 12.5)
    ]
    tests = wx.simulate_flow_tests(mesh, k, places, random_state=0)
    return mesh, k, line, tests


def make_section():
    """The ground that was simulated, and the one that is found."""
    mesh, k, line, tests = simulate()
    ert = wx.ERT().fit(line)
    water = wx.HydraulicSection().fit(tests, guide=ert)
    levels = np.geomspace(1e-5, 4e-4, 12)
    figure, axes = plt.subplots(2, 1, figsize=(8, 7.5))
    figure.subplots_adjust(hspace=0.75)
    # The same drawing for both, so that they can be compared.
    truth = copy.copy(water)
    truth.section_ = place = water.section_.copy()
    row = np.searchsorted(mesh.depth[1:-1], place["depth"])
    column = np.searchsorted(mesh.x[1:-1], place["x"])
    place["conductivity"] = k[row * mesh.shape[1] + column]
    truth.plot(axes[0], levels=levels, title="Simulated ground")
    water.plot(axes[1], levels=levels, title="Found by WATex")
    file = IMAGES / "user_guide" / "hydraulic_section.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    make_section()
