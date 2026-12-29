"""Draw the figures of the page "Cavity between two boreholes"."""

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


DEPTHS = np.arange(1, 25, 1.5)


def plan_boreholes():
    """Electrodes in two boreholes and between them."""
    return wx.make_borehole_survey(
        {41: DEPTHS, 53: DEPTHS}, stations=range(31, 64, 2)
    )


def fit(plan, width=4.5):
    """The section over limestone, with a cavity of this width."""
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(800)
    rho[mesh.box(depth=(0, 4))] = 100
    if width:
        ends = (47.25 - width / 2, 47.25 + width / 2)
        rho[mesh.box(x=ends, depth=(11, 16))] = 30
    ground = wx.Ground2D(mesh, rho)
    line = ground.simulate(plan, noise=0.02, random_state=0)
    return wx.ERT(style="sharp", error="auto").fit(line)


def make_sections(surface, between):
    """The two sections, with the simulated cavity."""
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(9, 11),
        layout="constrained",
        height_ratios=(1, 2),
    )
    surface.plot(ax=axes[0], title="48 electrodes on the ground")
    between.plot(ax=axes[1], title="Electrodes in two boreholes")
    for ax in axes:
        ax.add_patch(
            Rectangle(
                (45, -16),
                4.5,
                5,
                fill=False,
                ls="--",
                lw=2,
                ec="black",
            )
        )
    save(figure, "examples/cavity_sections.png")


def middle(ert):
    """The resistivity with depth between the two boreholes."""
    table = ert.section_
    part = table[table["x"].between(46, 48)]
    return part.groupby("depth")["resistivity"].median()


def make_depths(between, sound):
    """The rock at the middle, with and without the cavity."""
    figure, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for name, ert, color in (
        ("Measured", between, "#b3261e"),
        ("Same rock without a cavity", sound, "#0b6e99"),
    ):
        values = middle(ert)
        ax.plot(values, values.index, "o-", color=color, label=name)
    ax.axhspan(11, 16, color="0.92")
    ax.text(110, 13.7, "depth of the cavity")
    ax.set(
        xscale="log",
        xlim=(80, 1000),
        ylim=(24, 0),
        xlabel="Resistivity at 47 m (ohm.m)",
        ylabel="Depth (m)",
    )
    ax.set_xticks([100, 200, 400, 800], [100, 200, 400, 800])
    ax.minorticks_off()
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    save(figure, "examples/cavity_depths.png")


def make_smallest(between, sound):
    """The fall of the resistivity for five widths of the cavity."""
    widths = (0, 0.75, 1.5, 3, 4.5)
    normal = middle(sound)
    normal = normal[(normal.index > 11) & (normal.index < 16)].median()
    falls = []
    for width in widths:
        ert = {0: sound, 4.5: between}.get(width)
        values = middle(ert or fit(plan_boreholes(), width))
        inside = values[(values.index > 11) & (values.index < 16)]
        falls.append(100 * (1 - inside.min() / normal))
    print("falls", np.round(falls, 1))
    figure, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    colors = ["#0b6e99" if fall > 20 else "#c3ced4" for fall in falls]
    ax.bar(range(5), falls, color=colors)
    for i, fall in enumerate(falls):
        ax.text(i, fall + 1, f"{fall:.0f} %", ha="center")
    ax.set_xticks(
        range(5), ["no cavity", *(f"{w} m" for w in widths[1:])]
    )
    ax.set(
        xlabel="Width of the cavity",
        ylabel="Fall of the resistivity (%)",
        ylim=(0, 65),
    )
    save(figure, "examples/cavity_smallest.png")


if __name__ == "__main__":
    line = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=2)
    found = fit(plan_boreholes())
    rock = fit(plan_boreholes(), 0)
    make_sections(fit(line), found)
    make_depths(found, rock)
    make_smallest(found, rock)
