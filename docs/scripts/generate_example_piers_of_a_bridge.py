"""Draw the figures of the page "Piers of a bridge"."""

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


BOTTOM = pd.DataFrame(
    {
        "x": [0, 58, 68, 92, 102, 141],
        "elevation": [104, 103, 98, 97.5, 103, 104],
    }
)
MUD = pd.DataFrame(
    {
        "x": [0, 60, 72, 80, 86, 92, 141],
        "depth": [5, 4, 3, 3, 8, 8, 6],
    }
)
PIERS = [66, 72, 78, 84, 90, 96]


def ground_at(x):
    """Elevation of the bottom or of the bank."""
    return np.interp(x, BOTTOM["x"], BOTTOM["elevation"])


def measure():
    """A line across the river, with the electrodes on the bottom."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=3)
    plan = plan.with_topography(BOTTOM).with_water(30, level=101)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(1200)
    for x in range(0, 141, 3):
        mud = float(np.interp(x + 1.5, MUD["x"], MUD["depth"]))
        rho[mesh.box(x=(x, x + 3), depth=(0, mud))] = 70
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


def make_section(ert):
    """The section, with the top of the rock."""
    rock = ert.find_rock()
    figure, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ert.plot(ax=ax)
    ax.plot(rock["x"], rock["elevation"], color="black", lw=2.5)
    x = np.arange(1.5, 141, 3)
    truth = ground_at(x) - np.interp(x, MUD["x"], MUD["depth"])
    ax.plot(x, truth, color="white", ls="--", lw=2)
    save(figure, "examples/bridge_section.png")


def make_waters(line, ert):
    """The top of the rock for three values of the water."""
    figure, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    x = np.linspace(50, 112, 200)
    ax.fill_between(
        x, ground_at(x), 101, color="#cfe3f1", where=ground_at(x) < 101
    )
    ax.plot(x, ground_at(x), color="#6b4f3a", lw=2, label="Bottom")
    truth = ground_at(x) - np.interp(x, MUD["x"], MUD["depth"])
    ax.plot(x, truth, "--", color="black", label="Simulated rock")
    far = wx.ERT(style="sharp", error="auto")
    far = far.fit(line.with_water(60, level=101))
    for name, model, color in (
        ("Rock, water of 30 ohm.m, measured", ert, "#0b6e99"),
        ("Rock, water of 60 ohm.m, guessed", far, "#d9730d"),
    ):
        rock = model.find_rock()
        ax.plot(
            rock["x"],
            rock["elevation"],
            color=color,
            lw=2.2,
            label=name,
        )
        print(
            name, np.interp(PIERS, rock["x"], rock["depth"]).round(1)
        )
    ax.set(
        xlim=(50, 112),
        ylim=(84, 105),
        xlabel="Distance (m)",
        ylabel="Elevation (m)",
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower left", ncols=2)
    save(figure, "examples/bridge_waters.png")


def make_piers(ert):
    """What a pier needs at six places of the river."""
    rock = ert.find_rock()
    mud = np.interp(PIERS, rock["x"], rock["depth"])
    truth = np.interp(PIERS, MUD["x"], MUD["depth"])
    water = 101 - ground_at(PIERS)
    figure, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    places = np.arange(len(PIERS))
    ax.bar(places, water, color="#cfe3f1", label="Water")
    ax.bar(places, mud, bottom=water, color="#b08d6e", label="Mud")
    ax.plot(
        places,
        water + truth,
        "_",
        color="black",
        ms=38,
        mew=2.5,
        label="Simulated rock",
    )
    ax.set_xticks(places, [f"{x} m" for x in PIERS])
    ax.set(
        xlabel="Place of the pier",
        ylabel="Depth under the river level (m)",
        ylim=(18, 0),
    )
    ax.legend(frameon=False, loc="lower left", markerscale=0.5)
    save(figure, "examples/bridge_piers.png")


if __name__ == "__main__":
    measured = measure()
    fitted = wx.ERT(style="sharp", error="auto").fit(measured)
    make_section(fitted)
    make_waters(measured, fitted)
    make_piers(fitted)
