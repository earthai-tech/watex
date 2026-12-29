"""Draw the figures of the page "Fracture under the hills"."""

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


HILLS = pd.DataFrame(
    {
        "x": [0, 60, 110, 150, 210, 260, 300, 350, 395],
        "elevation": [312, 318, 304, 300, 322, 328, 309, 304, 316],
    }
)


def measure():
    """Three parts of a line over hills, with clay and a fracture."""
    part = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    line = wx.join_surveys([part] * 3, starts=[0, 120, 240])
    line = line.with_topography(HILLS)
    mesh = wx.Mesh2D.from_survey(line)
    rho = mesh.fill(1500)
    rho[mesh.box(depth=(0, 8))] = 150
    rho[mesh.box(x=(125, 175), depth=(0, 16))] = 60
    rho[mesh.box(x=(300, 325), depth=(8, np.inf))] = 120
    return wx.Ground2D(mesh, rho).simulate(line, random_state=0)


def make_section(ert):
    """The section of the whole line, with the two choices."""
    figure, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ert.plot(ax=ax)
    for x, name, bottom in (
        (150, "lowest point", 285),
        (312, "chosen place", 283),
    ):
        ground = np.interp(x, HILLS["x"], HILLS["elevation"])
        ax.plot([x, x], [ground, bottom], color="white", lw=5)
        ax.plot([x, x], [ground, bottom], color="black", lw=2)
        ax.annotate(
            name,
            (x, ground + 3),
            (x, 334),
            ha="center",
            weight="bold",
            arrowprops={"arrowstyle": "->"},
        )
    ax.set_ylim(top=340)
    save(figure, "examples/hills_section.png")


def make_depths(ert):
    """The resistivity with depth at three places."""
    section = ert.section_
    figure, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for name, x, color in (
        ("Lowest point, 150 m", 150, "#d9730d"),
        ("Hill, 230 m", 230, "#7a7a7a"),
        ("Low at 312 m", 312, "#0b6e99"),
    ):
        part = section[section["x"].between(x - 8, x + 8)]
        middle = part.groupby("depth")["resistivity"].median()
        ax.plot(middle, middle.index, "o-", color=color, label=name)
    ax.set(
        xscale="log",
        xlim=(40, 2500),
        ylim=(27, 0),
        xlabel="Resistivity (ohm.m)",
        ylabel="Depth (m)",
    )
    ax.set_xticks([50, 100, 200, 500, 1000, 2000])
    ax.set_xticklabels([50, 100, 200, 500, 1000, 2000])
    ax.minorticks_off()
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower center")
    save(figure, "examples/hills_depths.png")


def make_deep(ert):
    """The deep resistivity along the line."""
    section = ert.section_
    figure, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    for name, depth, color in (
        ("3 to 7 m deep", (3, 7), "#d9730d"),
        ("18 to 26 m deep", (18, 26), "#0b6e99"),
    ):
        part = section[section["depth"].between(*depth)]
        along = part.groupby("x")["resistivity"].median()
        ax.plot(along.index, along, color=color, lw=2, label=name)
    ax.axvspan(300, 325, color="0.9")
    ax.set(
        yscale="log",
        xlim=(0, 395),
        ylim=(40, 3000),
        xlabel="Distance (m)",
        ylabel="Resistivity (ohm.m)",
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    save(figure, "examples/hills_deep.png")


if __name__ == "__main__":
    fitted = wx.ERT(style="sharp", error="auto").fit(measure())
    make_section(fitted)
    make_depths(fitted)
    make_deep(fitted)
