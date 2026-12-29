"""Draw the figures of the page "Leachate to pump from a landfill"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


SAMPLES = pd.DataFrame(
    {
        "site": ["W1"] * 4 + ["W2"] * 4,
        "x": [80] * 4 + [30] * 4,
        "depth": [3, 9, 11, 13, 3, 6, 9, 12],
        "water_content": [
            0.24,
            0.47,
            0.52,
            0.50,
            0.26,
            0.23,
            0.27,
            0.25,
        ],
    }
)


def measure():
    """A line of IP on a landfill with leachate and clay."""
    plan = wx.make_survey(
        "dipole_dipole", n_electrodes=30, spacing=6, dipoles=(1, 2)
    )
    mesh = wx.Mesh2D.from_survey(plan)
    water, polarized = mesh.fill(0.25), mesh.fill(10)
    leachate = mesh.box(x=(60, 100), depth=(7, 15))
    water[leachate], polarized[leachate] = 0.50, 40
    rho = 1.5 * 0.5 * water**-2.1 * (1 - polarized / 100)
    clay = mesh.box(x=(130, 155), depth=(5, 12))
    rho[clay], polarized[clay] = 4, 4
    soil = mesh.box(depth=(15, 200))
    rho[soil], polarized[soil] = 200, 3
    ground = wx.Ground2D(mesh, rho, chargeability=polarized)
    return ground.simulate(plan, random_state=0)


def make_place(found):
    """The leachate and its chance, with the two wells."""
    figure = found.plot("all")
    for ax in figure.axes:
        if ax.get_ylabel().startswith(("Depth", "Elevation")):
            for x in (80, 30):
                ax.plot([x, x], [0, -15], color="white", lw=5)
                ax.plot([x, x], [0, -15], color="black", lw=2)
            ax.add_patch(
                Rectangle(
                    (60, -15), 40, 8, fill=False, ls="--", lw=1.6
                )
            )
    save(figure, "examples/leachate_place.png")


def make_water(contents):
    """The mean water content, before and after the samples."""
    figure, ax = plt.subplots(figsize=(7.5, 3.2), layout="constrained")
    for i, (name, mean) in enumerate(contents.items()):
        ax.plot(
            [mean["low"], mean["high"]],
            [i, i],
            color="#0b6e99",
            lw=9,
            alpha=0.45,
            solid_capstyle="round",
        )
        ax.plot(mean["median"], i, "o", color="#0b6e99", ms=10)
    ax.axvline(0.5, color="black", ls="--")
    ax.text(0.505, 1.42, "simulated")
    ax.axvline(0.25, color="#b08d6e", ls="--")
    ax.text(0.255, 1.42, "kept by the waste")
    ax.set_yticks(range(len(contents)), list(contents))
    ax.set(
        xlim=(0.15, 0.65),
        ylim=(-0.5, 1.7),
        xlabel="Water content of the leachate zone (part of the volume)",
    )
    save(figure, "examples/leachate_water.png")


def make_days(mean):
    """The days of pumping for three flows."""
    volume = (mean - 0.25) * 42 * 8 * 50
    flows = np.linspace(0.5, 4, 100)
    figure, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    low, middle, high = (
        volume[name] / (24 * flows)
        for name in ("low", "median", "high")
    )
    ax.fill_between(flows, low, high, color="#0b6e99", alpha=0.2)
    ax.plot(flows, middle, color="#0b6e99", lw=2.2)
    ax.axvline(1.5, color="#d9730d", ls="--")
    ax.text(1.55, 270, "flow of the pumping test")
    ax.set(
        xlim=(0.5, 4),
        ylim=(0, 300),
        xlabel="Flow of the well (m3/h)",
        ylabel="Days of pumping",
    )
    ax.grid(alpha=0.3)
    print(volume.round(-2), (volume / 36).round())
    save(figure, "examples/leachate_days.png")


if __name__ == "__main__":
    ip = wx.IP().fit(measure()).explore(20, random_state=0)
    make_place(wx.TargetSection().fit(ip))
    zone = {"x": (58, 100), "depth": (7, 15)}
    first = wx.WaterContent((0.4, 0.7), random_state=0).fit(ip)
    second = wx.WaterContent((0.4, 0.7), random_state=0)
    second = second.fit(ip, samples=SAMPLES)
    drilled = second.zone(**zone).loc["mean"]
    make_water(
        {
            "With samples\nof two wells": drilled,
            "From the\nground": first.zone(**zone).loc["mean"],
        }
    )
    make_days(drilled)
