"""Draw the figures of the page "Leak of a small dam"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from matplotlib.patches import Rectangle

import watex as wx
from watex.forward import source_response

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_dam():
    """The voltage of the dam, its section, and where water leaves."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=40, spacing=3)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(500)
    rho[mesh.box(depth=(0, 9))] = 60
    repair = mesh.box(x=(20, 30), depth=(1, 5))
    leak = mesh.box(x=(75, 82), depth=(5, 9))
    rho[repair | leak] = 25
    line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    ert = wx.ERT().fit(line)
    x = np.arange(0, 118, 3.0)
    response = source_response(mesh, rho, x)[:, leak]
    noise = np.random.default_rng(0).normal(0, 1, x.size)
    voltage = -0.3 * response.mean(axis=1) + noise
    voltage -= voltage[0]
    profile = pd.DataFrame(
        {
            "station": x,
            "potential": voltage,
        }
    )
    flow = wx.SPSection().fit(profile, resistivity=ert)
    return profile, ert, float(flow.zones_["x"].iloc[0])


def make_dam():
    """The self-potential over the resistivity of the dam."""
    profile, ert, best = simulate_dam()
    x = profile["station"]

    figure, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(10, 6.4),
        layout="constrained",
        height_ratios=[1, 1.5],
    )
    top.plot(x, profile["potential"], "o-", color="#15458f")
    top.axvline(best, color="#d9730d", ls="--")
    top.annotate(
        f"water leaves at {best:.0f} m",
        (best, 0.88),
        xycoords=("data", "axes fraction"),
        xytext=(8, 0),
        textcoords="offset points",
        color="#a85508",
    )
    top.set_ylabel("Self-potential (mV)")
    top.grid(alpha=0.3)
    ert.plot(ax=bottom)
    top.set_xlim(bottom.get_xlim())
    for left, high, width, height, name in (
        (20, 1, 10, 4, "repair"),
        (75, 5, 7, 4, "leak"),
    ):
        box = Rectangle(
            (left, -high - height),
            width,
            height,
            fill=False,
            ls="--",
            lw=1.6,
            ec="black",
        )
        bottom.add_patch(box)
        bottom.annotate(
            name,
            (left + width / 2, -high - height),
            xytext=(0, -4),
            textcoords="offset points",
            ha="center",
            va="top",
            fontweight="bold",
        )
    save(figure, "examples/dam_leak.png")


def make_wet_places():
    """The resistivity of three places, true and found."""
    _, ert, _ = simulate_dam()
    section = ert.section_
    places = {
        "Old repair": ((20, 30), (1, 5), 25),
        "Leak": ((75, 82), (5, 9), 25),
        "Rest of the dam": ((40, 65), (1, 9), 60),
    }
    figure, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for i, (x, depth, true) in enumerate(places.values()):
        part = section["x"].between(*x)
        part &= section["depth"].between(*depth)
        found = section["resistivity"][part].median()
        ax.bar(i - 0.2, true, 0.38, color="#c3ced4")
        ax.bar(i + 0.2, found, 0.38, color="#0b6e99")
        ax.text(i - 0.2, true + 1, f"{true}", ha="center")
        ax.text(i + 0.2, found + 1, f"{found:.0f}", ha="center")
    ax.set_xticks(range(3), places)
    ax.set_ylabel("Resistivity (ohm.m)")
    ax.legend(["Simulated", "Found by ERT"], frameon=False)
    ax.set_ylim(0, 72)
    save(figure, "examples/dam_wet_places.png")


def make_flow():
    """The place where the current of the water is."""
    profile, ert, _ = simulate_dam()
    flow = wx.SPSection().fit(profile, resistivity=ert)
    save(flow.plot(), "examples/dam_flow.png")


if __name__ == "__main__":
    make_dam()
    make_wet_places()
    make_flow()
