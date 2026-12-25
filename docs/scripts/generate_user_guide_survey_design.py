"""Draw the figure of the page about survey design."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def make_comparison():
    """The same fracture zone seen with two arrays."""
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 10), layout="constrained"
    )
    arrays = {"wenner": range(1, 10), "dipole_dipole": (1, 2, 3)}
    for ax, (array, dipoles) in zip(
        axes[1:], arrays.items(), strict=True
    ):
        plan = wx.make_survey(
            array, n_electrodes=32, spacing=5, dipoles=dipoles
        )
        mesh = wx.Mesh2D.from_survey(plan)
        rho = mesh.fill(800)
        rho[mesh.box(x=(75, 85), depth=(3, 40))] = 60
        ground = wx.Ground2D(mesh, rho)
        ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
        ert.plot("section", ax, title=array.replace("_", "-"))
        ax.set_xlim(0, 155)
    ground.plot(axes[0])
    axes[0].set_title("The simulated ground")
    axes[0].set_xlim(0, 155)
    axes[0].set_ylim(-14, 1)
    save(figure, "user_guide/survey_design_two_arrays.png")


def study(array, noise):
    """The value found in the zone, and the weakest voltage."""
    lengths = range(1, 10) if array == "wenner" else (1, 2, 3)
    plan = wx.make_survey(array, n_electrodes=32, dipoles=lengths)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(800)
    rho[mesh.box(x=(75, 85), depth=(3, 40))] = 60
    line = wx.Ground2D(mesh, rho).simulate(
        plan, noise=noise, random_state=0
    )
    section = wx.ERT().fit(line).section_
    zone = section["x"].between(75, 85)
    zone &= section["depth"].between(5, 12)
    weakest = 100 * line.to_frame()["resistance"].abs().min()
    return section[zone]["resistivity"].median(), weakest


def make_arrays():
    """Five arrays, with a small and a large error."""
    arrays = [
        "wenner",
        "schlumberger",
        "dipole_dipole",
        "pole_dipole",
        "pole_pole",
    ]
    quiet = np.array([study(array, 0.03) for array in arrays])
    noisy = np.array([study(array, 0.1) for array in arrays])
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.4), layout="constrained", sharey=True
    )
    place = np.arange(len(arrays))
    left.barh(place - 0.2, quiet[:, 0], 0.38, color="#15458f")
    left.barh(place + 0.2, noisy[:, 0], 0.38, color="#f7931e")
    left.legend(["Error of 3 %", "Error of 10 %"])
    left.axvline(60, color="black", linestyle="--")
    left.set_yticks(place, [a.replace("_", "-") for a in arrays])
    left.invert_yaxis()
    left.set_xlabel("Resistivity found in the zone (ohm.m)")
    right.barh(place, quiet[:, 1], 0.5, color="#15458f")
    right.set(xscale="log", xlabel="Weakest voltage (mV)")
    save(figure, "user_guide/survey_design_arrays.png")


def make_slope():
    """A rock that goes down, with a cavity."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    place = mesh.centers
    rock = place["depth"] > 5 + 0.06 * place["x"]
    away = np.hypot(place["x"] - 50, place["depth"] - 6)
    rho = np.select([away < 2.5, rock], [20, 1500], default=100)
    ground = wx.Ground2D(mesh, rho)
    ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 7), layout="constrained"
    )
    levels = [30, 60, 150, 250, 400, 600, 1000]
    mesh.plot(rho, axes[0], levels=levels)
    ert.plot("section", axes[1], levels=levels)
    for ax in axes:
        ax.set_xlim(0, 155)
    axes[0].set_ylim(-20, 1)
    save(figure, "user_guide/survey_design_slope.png")


if __name__ == "__main__":
    make_comparison()
    make_arrays()
    make_slope()
