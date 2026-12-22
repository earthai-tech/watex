"""Draw the figure of the page "Volume of water in a valley"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import watex as wx
from watex.petrophysics import archie

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_valley():
    """The section of the valley and the volumes that follow."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=40)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(1500)
    rho[mesh.box(x=(60, 140), depth=(0, 4))] = 700
    wet = float(archie(0.25, 20, cementation=1.5))
    rho[mesh.box(x=(60, 140), depth=(4, 16))] = wet
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    ert = wx.ERT(style="blocky").fit(line)
    section = ert.section_
    depths = section["depth"].unique()
    edges = [0.0]
    for middle in depths:
        edges.append(2 * middle - edges[-1])
    height = dict(zip(depths, np.diff(edges), strict=True))
    area = 2.5 * section["depth"].map(height)

    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(13, 4.4),
        layout="constrained",
        width_ratios=[1.9, 1],
    )
    ert.plot(ax=left)
    box = Rectangle(
        (60, -16), 80, 12, fill=False, ls="--", lw=1.8, ec="black"
    )
    left.add_patch(box)
    limits = np.array([300, 400, 500, 600])
    colors = ("#9ecbe0", "#3d94ba", "#0b4f6c")
    for part, color in zip((0.10, 0.17, 0.25), colors, strict=True):
        volumes = []
        for limit in limits:
            inside = section["resistivity"] < limit
            inside &= section["depth"] > 4
            volumes.append(800 * area[inside].sum() * part / 1000)
        right.plot(
            limits,
            volumes,
            "o-",
            color=color,
            label=f"{part:.0%} drainable",
        )
    right.set(
        xlabel="Limit of the wet sand (ohm.m)",
        ylabel="Water that can be pumped (1000 m³)",
        ylim=(0, None),
        xticks=limits,
    )
    right.legend(frameon=False)
    right.grid(alpha=0.3)
    save(figure, "examples/valley_volume.png")


if __name__ == "__main__":
    make_valley()
