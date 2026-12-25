"""Draw the figures of the page about the other solvers.

It needs ``pip install "watex[pygimli,simpeg]"``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
NAMES = {"watex": "WATex", "pygimli": "pyGIMLi", "simpeg": "SimPEG"}
COLORS = {"pygimli": "#f7931e", "simpeg": "#b0308a"}
LEVELS = [40, 60, 90, 135, 200, 300, 450, 700, 1000]


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_ground():
    """A fracture zone under a weathered layer, on a hill."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    x = plan.electrodes["x"]
    hill = pd.DataFrame({"x": x, "elevation": 10 * np.sin(x / 50)})
    plan = wx.ElectricalSurvey(plan.to_frame(), topography=hill)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(800.0)
    rho[mesh.box(x=(70, 85))] = 100
    rho[mesh.box(depth=(0, 6))] = 60
    return plan, wx.Ground2D(mesh, rho)


def draw_ground(ground, line):
    """The true ground, and what the electrodes measure over it."""
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 8.4), layout="constrained"
    )
    ground.mesh.plot(ground.resistivity, axes[0], levels=LEVELS)
    axes[0].set_title("The simulated ground", loc="left")
    axes[0].set_xlim(0, 155)
    axes[0].set_ylim(-17, 12)
    line.plot(ax=axes[1])
    save(figure, "solvers_ground_and_data.png")


def draw_voltages(plan, ground):
    """The difference of each measurement between the programs."""
    usual = ground.response(plan)
    apart = {
        name: 100 * (ground.response(plan, solver=name) / usual - 1)
        for name in COLORS
    }
    place = plan.pseudo_position()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(12, 3.7),
        layout="constrained",
        width_ratios=[1, 1, 0.8],
    )
    for ax, (name, values) in zip(axes, apart.items(), strict=False):
        dots = ax.scatter(
            place["x"],
            place["depth"],
            c=values,
            s=16,
            cmap="RdBu_r",
            vmin=-0.8,
            vmax=0.8,
            edgecolor="0.6",
            linewidth=0.3,
        )
        ax.invert_yaxis()
        ax.set_title(f"{NAMES[name]} against WATex", loc="left")
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Pseudo-depth (m)")
        size = np.sqrt(np.mean(values**2))
        print(name, f"{size:.2f}% {np.abs(values).max():.2f}%")
        axes[2].hist(
            values,
            np.arange(-0.85, 0.9, 0.1),
            histtype="step",
            linewidth=2,
            color=COLORS[name],
            label=NAMES[name],
        )
    figure.colorbar(dots, ax=axes[:2], label="Difference (%)")
    axes[2].axvline(0, color="0.4", linewidth=0.8)
    axes[2].set_title("All the measurements", loc="left")
    axes[2].set_xlabel("Difference (%)")
    axes[2].set_ylabel("Measurements")
    axes[2].legend(frameon=False)
    save(figure, "solvers_voltages.png")


def draw_sections(found):
    """The same line, inverted with the three solvers."""
    figure, axes = plt.subplots(
        3, 1, figsize=(8, 8.4), layout="constrained"
    )
    for ax, (name, ert) in zip(axes, found.items(), strict=True):
        ert.plot(ax=ax, levels=LEVELS, title=NAMES[name])
    save(figure, "solvers_same_line.png")


def draw_blocks(ax, section, values, **look):
    """Color the blocks of a section, which follow the ground."""
    shape = section["depth"].nunique(), section["x"].nunique()
    x, height, values = (
        np.asarray(part).reshape(shape)
        for part in (section["x"], section["elevation"], values)
    )
    ax.set_ylabel("Elevation (m)")
    return ax.pcolormesh(x, height, values, shading="nearest", **look)


def draw_differences(found):
    """Where the sections differ, beside where the data say little."""
    usual = found["watex"].section_
    figure, axes = plt.subplots(
        3, 1, figsize=(8.5, 8), layout="constrained", sharex=True
    )
    for ax, name in zip(axes, COLORS, strict=False):
        section = found[name].section_
        ratio = section["resistivity"] / usual["resistivity"]
        apart = 100 * (ratio - 1)
        colors = draw_blocks(
            ax, usual, apart, cmap="RdBu_r", vmin=-10, vmax=10
        )
        # Below this line, the data say little.
        ax.tricontour(
            usual["x"],
            usual["elevation"],
            usual["coverage"],
            [0.05],
            colors="black",
            linewidths=1,
        )
        ax.set_title(f"{NAMES[name]} against WATex", loc="left")
        for limit in (0.05, 0):
            seen = usual["coverage"] > limit
            print(
                name,
                f"coverage > {limit}: median "
                f"{apart[seen].abs().median():.1f}%, 9 of 10 below "
                f"{apart[seen].abs().quantile(0.9):.1f}%, "
                f"max {apart[seen].abs().max():.1f}%",
            )
    figure.colorbar(
        colors, ax=axes[:2], label="Difference of the resistivity (%)"
    )
    colors = draw_blocks(
        axes[2],
        usual,
        usual["coverage"],
        cmap="viridis",
        vmin=0,
        vmax=0.5,
    )
    axes[2].set_title("Coverage, with WATex", loc="left")
    axes[2].set_xlabel("Distance (m)")
    figure.colorbar(colors, ax=axes[2], label="Coverage", extend="max")
    save(figure, "solvers_section_differences.png")


def main():
    """Simulate a line, then draw all the figures."""
    plan, ground = make_ground()
    line = ground.simulate(plan, noise=0.03, random_state=0)
    draw_ground(ground, line)
    draw_voltages(plan, ground)
    found = {name: wx.ERT(solver=name).fit(line) for name in NAMES}
    for name, ert in found.items():
        print(name, ert.n_iter_, round(ert.misfit_, 2))
    draw_sections(found)
    draw_differences(found)


if __name__ == "__main__":
    main()
