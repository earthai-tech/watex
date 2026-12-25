"""Draw the figures of the example "Water or clay under a hill"."""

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


PLACES = {
    "Fracture, 62 to 76 m": ((62, 76), "#0b6f94"),
    "Clay, 155 to 185 m": ((155, 185), "#b85505"),
}


def make_hill(ip):
    """The resistivity over the chargeability."""
    figure, axes = plt.subplots(
        2, 1, figsize=(10, 7.6), layout="constrained"
    )
    ip.plot(["section", "ip"], axes)
    save(figure, "examples/hill_water_or_clay.png")


def make_places(ip):
    """Each block of the ground, with its two properties."""
    section = ip.section_
    deep = section[section["depth"].between(5, 14)]
    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.scatter(
        deep["resistivity"],
        deep["chargeability"],
        s=16,
        color="#b9c4ca",
        label="Rest of the line",
    )
    for name, (ends, color) in PLACES.items():
        part = deep[deep["x"].between(*ends)]
        ax.scatter(
            part["resistivity"],
            part["chargeability"],
            s=42,
            color=color,
            label=name,
        )
    ax.axhline(10, color="#4d6775", linewidth=1, linestyle="--")
    ax.set(
        xscale="log",
        xlabel="Resistivity (ohm.m)",
        ylabel="Chargeability (mV/V)",
        title="Blocks between 5 and 14 m deep",
    )
    ax.set_xticks([50, 100, 200, 500], [50, 100, 200, 500])
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    save(figure, "examples/hill_two_places.png")


def make_depths(ip):
    """The two properties with depth, at both places."""
    figure, axes = plt.subplots(
        1, 2, figsize=(8, 5), sharey=True, layout="constrained"
    )
    for name, (ends, color) in PLACES.items():
        part = ip.section_[ip.section_["x"].between(*ends)]
        middle = part.groupby("depth").median(numeric_only=True)
        for ax, column in zip(
            axes, ("resistivity", "chargeability"), strict=True
        ):
            ax.plot(
                middle[column],
                middle.index,
                marker="o",
                markersize=4,
                color=color,
                label=name,
            )
            ax.grid(alpha=0.3, which="both")
    axes[0].set(
        xscale="log", xlabel="Resistivity (ohm.m)", ylabel="Depth (m)"
    )
    axes[0].set_xticks([50, 100, 200, 400], [50, 100, 200, 400])
    axes[0].minorticks_off()
    axes[1].set(xlabel="Chargeability (mV/V)")
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    save(figure, "examples/hill_with_depth.png")


if __name__ == "__main__":
    fitted = wx.IP().fit(simulate_hill())
    make_hill(fitted)
    make_places(fitted)
    make_depths(fitted)
