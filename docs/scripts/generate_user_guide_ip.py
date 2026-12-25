"""Draw the figures of the page about induced polarization."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from matplotlib.patches import Rectangle

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_line():
    """Clay on the left and salt water on the right."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    clay = mesh.box(x=(35, 60), depth=(3, 14))
    salt = mesh.box(x=(95, 120), depth=(3, 14))
    rho = mesh.fill(200)
    rho[clay | salt] = 30
    m = mesh.fill(5)
    m[clay] = 60
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    return ground.simulate(plan, random_state=0)


def make_section(ip):
    """Resistivity, chargeability and normalized chargeability."""
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 9), layout="constrained"
    )
    ip.plot(["section", "ip", "normalized"], axes)
    save(figure, "ip_clay_salt_water.png")


def draw_views(ip):
    """Every view of the chargeability."""
    figure = ip.plot(
        ["measured", "calculated", "ip", "ip_misfit", "coverage"]
    )
    save(figure, "ip_all_views.png")


def draw_groups(ip):
    """Name each block with two limits."""
    table = ip.section_[ip.section_["coverage"] > 0.02]
    low = table["resistivity"] < 80
    polarized = table["chargeability"] > 20
    name = np.select(
        [low & polarized, low], ["Clay", "Salt water"], "Rock"
    )
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(13, 4.6),
        width_ratios=[1, 1.6],
        layout="constrained",
    )
    colors = {
        "Rock": "#9aa0a8",
        "Clay": "#d55e00",
        "Salt water": "#0072b2",
    }
    for one, color in colors.items():
        part = table[name == one]
        left.loglog(
            part["resistivity"],
            part["chargeability"],
            "o",
            color=color,
            markersize=5,
            label=one,
        )
        right.scatter(
            part["x"], part["depth"], marker="s", s=32, color=color
        )
    left.axvline(80, color="0.4", linestyle="--")
    left.axhline(20, color="0.4", linestyle="--")
    left.set(
        xlabel="Resistivity (ohm.m)", ylabel="Chargeability (mV/V)"
    )
    left.legend()
    for x in (35, 95):
        right.add_patch(
            Rectangle((x, 3), 25, 11, fill=False, linewidth=2)
        )
    right.invert_yaxis()
    right.set(xlabel="Distance (m)", ylabel="Depth (m)")
    save(figure, "ip_crossplot.png")


def draw_intervals(ip):
    """Both ends of the likely chargeabilities."""
    ip.explore(30, random_state=0)
    save(ip.plot(["ip_low", "ip_high"]), "ip_intervals.png")


if __name__ == "__main__":
    ip = wx.IP().fit(simulate_line())
    make_section(ip)
    draw_views(ip)
    draw_groups(ip)
    draw_intervals(ip)
