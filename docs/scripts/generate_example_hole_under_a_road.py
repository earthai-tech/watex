"""Draw the figures of the page "Hole under a road"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from matplotlib.patches import Rectangle

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def measure(width, seed=0):
    """A line over a road, with a hole of this width at 42 m."""
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=48, spacing=1.5
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(120)
    rho[mesh.box(depth=(0, 0.8))] = 400
    rho[mesh.box(depth=(7, np.inf))] = 600
    rho[mesh.box(x=(15, 24), depth=(0.8, 2.2))] = 700
    if width:
        ends = (42 - width / 2, 42 + width / 2)
        rho[mesh.box(x=ends, depth=(2, 4.5))] = 20_000
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=seed)


def make_section(ert):
    """The section, with the simulated trench and hole."""
    figure, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    ert.plot(ax=ax)
    for left, bottom, width, height in (
        (15, -2.2, 9, 1.4),
        (40.5, -4.5, 3, 2.5),
    ):
        ax.add_patch(
            Rectangle(
                (left, bottom),
                width,
                height,
                fill=False,
                ls="--",
                lw=1.8,
                ec="black",
            )
        )
    save(figure, "examples/road_hole.png")


def make_depths(ert):
    """The resistivity with depth at three places."""
    section = ert.section_
    figure, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for name, x, color in (
        ("Trench, 16 to 23 m", (16, 23), "#d9730d"),
        ("Hole, 41 to 43 m", (41, 43), "#b3261e"),
        ("Beside, 50 to 60 m", (50, 60), "#0b6e99"),
    ):
        part = section[section["x"].between(*x)]
        middle = part.groupby("depth")["resistivity"].median()
        ax.plot(middle, middle.index, "o-", color=color, label=name)
    ax.axhspan(2, 4.5, color="0.92")
    ax.text(700, 3.4, "depth of the hole", ha="right")
    ax.set(
        xscale="log",
        xlim=(70, 800),
        ylim=(10.5, 0),
        xlabel="Resistivity (ohm.m)",
        ylabel="Depth (m)",
    )
    ax.set_xticks([100, 200, 400, 800], [100, 200, 400, 800])
    ax.minorticks_off()
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    save(figure, "examples/road_depths.png")


def make_smallest():
    """The rise of the resistivity over holes of five widths."""
    widths = (0, 0.75, 1.5, 3, 4.5)
    rises = []
    for width in widths:
        table = wx.ERT().fit(measure(width)).section_
        table = table[table["depth"].between(2, 4.5)]
        along = table.groupby("x")["resistivity"].median()
        normal = along[along.index > 50].median()
        over = along[(along.index > 41) & (along.index < 43)].max()
        rises.append(over / normal)
    figure, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    colors = ["#0b6e99" if rise > 2 else "#c3ced4" for rise in rises]
    ax.bar(range(5), rises, color=colors)
    for i, rise in enumerate(rises):
        height = rise + (0.1 if rise > 2 else -0.3)  # off the line
        ax.text(i, height, f"{rise:.1f}", ha="center")
    ax.axhline(2, color="#d9730d", ls="--")
    ax.set_xticks(
        range(5), ["no hole", *(f"{w} m" for w in widths[1:])]
    )
    ax.set(
        xlabel="Width of the hole",
        ylabel="Resistivity / normal value",
        ylim=(0, 6.8),
    )
    save(figure, "examples/road_smallest.png")


if __name__ == "__main__":
    fitted = wx.ERT().fit(measure(3))
    make_section(fitted)
    make_depths(fitted)
    make_smallest()
